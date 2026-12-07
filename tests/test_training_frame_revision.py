"""Unit tests for backfill adjudication and timing-gated training-frame revision."""

from __future__ import annotations

from pathlib import Path
import tempfile
import unittest

from port_tug_feats.berth_batch_pack import (
    BerthBatchPackService,
    BerthingBatchRequest,
    BerthingRequestSlot,
)
from port_tug_feats.core import InvalidPayloadError, TugWalStore
from port_tug_feats.tide_welford_stat import TideWelfordService
from port_tug_feats.training_frame_revision import (
    BackfillSample,
    BackfillSubmission,
    TrainingFrameRevisionService,
)
from port_tug_feats.tug_feat_ledger import LedgerQueryFilter, TugFeatLedgerService
from port_tug_feats.tug_schema_adapt import TugSchemaAdaptService


REQ_ID = "TRAIN-REQ-1"
REQ_TS = "2026-12-06T06:00:00Z"
SECTOR = "BEILUN_ORE_TERMINAL"


class TestTrainingFrameRevision(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.db_path = Path(self._tmp.name) / "training_revision.sqlite3"
        self.store = TugWalStore(db_path=self.db_path, require_writable=True)
        self.packer = BerthBatchPackService(store=self.store)
        self.ledger = TugFeatLedgerService(store=self.store)
        self.schema = TugSchemaAdaptService(store=self.store)
        self.welford = TideWelfordService(reference_moments=self.store.baselines.get("reference_moments"))
        self.service = TrainingFrameRevisionService(
            store=self.store,
            schema_service=self.schema,
            welford_service=self.welford,
        )
        self._archive_base_frame()

    def tearDown(self) -> None:
        self.store.close()
        self._tmp.cleanup()

    def _archive_base_frame(self, request_id: str = REQ_ID) -> None:
        slot = BerthingRequestSlot(request_id, "IMO9451023", SECTOR, REQ_TS, "v1", "v2", True)
        packed = self.packer.pack_batch(BerthingBatchRequest(slots=(slot,), telemetry_frames=[]))
        self.ledger.archive_batch(packed)

    def _submit(self, batch_id: str, sample_ts: str, **hydro: float) -> object:
        sample = BackfillSample(
            sample_ts=sample_ts,
            vessel_draft_m=hydro.get("vessel_draft_m", 16.80),
            tidal_velocity_kn=hydro.get("tidal_velocity_kn", 2.60),
            draft_clearance_m=hydro.get("draft_clearance_m", 2.30),
            wind_drift_kn=hydro.get("wind_drift_kn", 0.90),
        )
        return self.service.submit_backfill(
            BackfillSubmission(request_id=REQ_ID, backfill_batch_id=batch_id, samples=(sample,))
        )

    def test_timely_backfill_revises_training_frame_only(self) -> None:
        result = self._submit("BF-TIMELY", "2026-12-06T05:58:00Z")
        self.assertEqual(result.status, "adopted")  # type: ignore[attr-defined]
        self.assertIsNotNone(result.revision_id)  # type: ignore[attr-defined]

        artifact = self.service.training_frame(REQ_ID)
        self.assertEqual(artifact.revision_status, "active")
        self.assertEqual(artifact.adopted_backfill_ids, ("BF-TIMELY",))
        self.assertNotEqual(
            artifact.training_frame["feature_vector"],
            artifact.original_frame["feature_vector"],
        )

        # Online replay still returns the archived original frame untouched.
        ledger_report = self.ledger.query(LedgerQueryFilter(config_hash=artifact.original_frame["config_hash"]))
        self.assertEqual(ledger_report.records[0].frame_payload["feature_vector"], artifact.original_frame["feature_vector"])

    def test_stale_pre_berth_backfill_is_not_adopted(self) -> None:
        stale = self._submit("BF-STALE", "2026-12-06T02:00:00Z")
        self.assertEqual(stale.status, "skipped")  # type: ignore[attr-defined]
        self.assertEqual(stale.reason, "NO_TIMELY_LATE_SAMPLE")  # type: ignore[attr-defined]
        verdict = stale.adjudication.details["sample_verdicts"][0]  # type: ignore[attr-defined]
        self.assertEqual(verdict["reason"], "SAMPLE_TOO_STALE_BEFORE_BERTH")

        artifact = self.service.training_frame(REQ_ID)
        self.assertEqual(artifact.revision_status, "original")
        self.assertEqual(artifact.training_frame, artifact.original_frame)
        self.assertEqual(artifact.adopted_backfill_ids, ())

    def test_sample_after_request_ts_is_rejected(self) -> None:
        result = self._submit("BF-FUTURE", "2026-12-06T06:05:00Z")
        self.assertEqual(result.status, "skipped")  # type: ignore[attr-defined]
        verdict = result.adjudication.details["sample_verdicts"][0]  # type: ignore[attr-defined]
        self.assertEqual(verdict["reason"], "SAMPLE_AFTER_REQUEST_TS")

    def test_retried_batch_takes_effect_once(self) -> None:
        first = self._submit("BF-IDEM", "2026-12-06T05:58:00Z")
        duplicate = self._submit("BF-IDEM", "2026-12-06T05:58:00Z")
        retried_other_id = self._submit("BF-IDEM-RETRY", "2026-12-06T05:58:00Z")

        self.assertFalse(first.duplicate)  # type: ignore[attr-defined]
        self.assertTrue(duplicate.duplicate)  # type: ignore[attr-defined]
        self.assertTrue(retried_other_id.duplicate)  # type: ignore[attr-defined]
        self.assertEqual(len(self.service.revision_history(REQ_ID)), 1)
        self.assertEqual(self.service.training_frame(REQ_ID).adopted_backfill_ids, ("BF-IDEM",))

    def test_same_batch_id_with_changed_payload_rejected(self) -> None:
        self._submit("BF-CONFLICT", "2026-12-06T05:58:00Z")
        with self.assertRaises(InvalidPayloadError):
            self._submit("BF-CONFLICT", "2026-12-06T05:59:00Z", vessel_draft_m=17.00)

    def test_new_timely_batch_supersedes_but_keeps_history(self) -> None:
        self._submit("BF-1", "2026-12-06T05:58:00Z")
        second = self._submit("BF-2", "2026-12-06T05:59:30Z")
        self.assertEqual(second.adopted_backfill_ids, ("BF-1", "BF-2"))  # type: ignore[attr-defined]

        history = self.service.revision_history(REQ_ID)
        self.assertEqual(len(history), 2)
        oldest = [r for r in history if r.revision_id == 1][0]
        self.assertEqual(oldest.status, "superseded")
        self.assertEqual(oldest.superseded_by, second.revision_id)  # type: ignore[attr-defined]
        self.assertTrue(oldest.base_frame)
        self.assertEqual(self.service.training_frame(REQ_ID).revision_id, second.revision_id)  # type: ignore[attr-defined]

    def test_retraction_purges_dependent_revision_and_rebuilds(self) -> None:
        self._submit("BF-1", "2026-12-06T05:58:00Z")
        self._submit("BF-2", "2026-12-06T05:59:30Z")

        outcome = self.service.retract_backfill(REQ_ID, "BF-2", reason="bad_report")
        # Only the revision that actually depended on BF-2 is revoked; the older
        # BF-1-only revision never cited it, so it is untouched history.
        self.assertEqual(outcome["revoked_revision_ids"], [2])
        self.assertEqual(outcome["remaining_adopted_backfill_ids"], ["BF-1"])

        artifact = self.service.training_frame(REQ_ID)
        self.assertEqual(artifact.revision_status, "active")
        self.assertEqual(artifact.adopted_backfill_ids, ("BF-1",))
        self.assertNotIn("BF-2", artifact.adopted_backfill_ids)

        revoked = [r for r in self.service.revision_history(REQ_ID) if r.revision_id == 2][0]
        self.assertEqual(revoked.status, "retracted")
        self.assertIsNone(revoked.superseded_by)

    def test_retract_last_backfill_restores_original_training_frame(self) -> None:
        self._submit("BF-ONLY", "2026-12-06T05:58:00Z")
        outcome = self.service.retract_backfill(REQ_ID, "BF-ONLY", reason="withdrawn")
        self.assertIsNone(outcome["recomputed_revision_id"])

        artifact = self.service.training_frame(REQ_ID)
        self.assertEqual(artifact.revision_status, "original")
        self.assertIsNone(artifact.revision_id)
        self.assertEqual(artifact.training_frame, artifact.original_frame)
        self.assertEqual(artifact.adopted_backfill_ids, ())

    def test_retracted_batch_does_not_revise_if_resubmitted(self) -> None:
        self._submit("BF-REVOKE", "2026-12-06T05:58:00Z")
        self.service.retract_backfill(REQ_ID, "BF-REVOKE", reason="invalid")
        retried = self._submit("BF-REVOKE", "2026-12-06T05:58:00Z")
        self.assertTrue(retried.duplicate)  # type: ignore[attr-defined]
        self.assertEqual(retried.status, "retracted")  # type: ignore[attr-defined]
        self.assertEqual(self.service.training_frame(REQ_ID).adopted_backfill_ids, ())

    def test_audit_records_adopted_backfill_ids_and_verdicts(self) -> None:
        self._submit("BF-AUDIT", "2026-12-06T05:58:00Z")
        audit = self.service.backfill_audit(request_id=REQ_ID)
        self.assertEqual(len(audit), 1)
        entry = audit[0]
        self.assertEqual(entry["backfill_batch_id"], "BF-AUDIT")
        self.assertEqual(entry["status"], "adopted")
        self.assertEqual(entry["adopted_sample_count"], 1)
        self.assertIsNotNone(entry["revision_id"])
        self.assertEqual(entry["sample_verdicts"][0]["reason"], "SAMPLE_WITHIN_TIMELINESS_HORIZON")

    def test_unknown_request_backfill_rejected(self) -> None:
        with self.assertRaises(InvalidPayloadError):
            self.service.submit_backfill(
                BackfillSubmission(
                    request_id="MISSING-REQ",
                    backfill_batch_id="BF-MISSING",
                    samples=(BackfillSample("2026-12-06T05:58:00Z", 16.8, 2.6, 2.3, 0.9),),
                )
            )

    def test_empty_or_non_finite_sample_rejected(self) -> None:
        with self.assertRaises(InvalidPayloadError):
            self.service.submit_backfill(
                BackfillSubmission(request_id=REQ_ID, backfill_batch_id="BF-EMPTY", samples=())
            )
        with self.assertRaises(InvalidPayloadError):
            self.service.submit_backfill(
                BackfillSubmission(
                    request_id=REQ_ID,
                    backfill_batch_id="BF-NAN",
                    samples=(BackfillSample("2026-12-06T05:58:00Z", float("nan"), 2.6, 2.3, 0.9),),
                )
            )


if __name__ == "__main__":
    unittest.main()

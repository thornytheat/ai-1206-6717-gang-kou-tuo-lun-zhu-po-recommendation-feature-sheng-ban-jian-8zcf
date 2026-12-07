"""Backfill adjudication and immutable training-frame revision engine."""

from __future__ import annotations

import json
import math
import sqlite3
from typing import Any

from port_tug_feats.ais_stream_guard.leakage_guard import parse_utc_epoch
from port_tug_feats.core.tug_wal_store import (
    InvalidPayloadError,
    PortTugError,
    TugWalStore,
    compute_config_hash,
    utc_now_iso,
)
from port_tug_feats.tide_welford_stat.contracts import HydroSample
from port_tug_feats.tide_welford_stat.service import TideWelfordService
from port_tug_feats.training_frame_revision.contracts import (
    BACKFILL_ADOPTED,
    BACKFILL_RETRACTED,
    BACKFILL_SKIPPED,
    BackfillAdjudication,
    BackfillIngestResult,
    BackfillSample,
    BackfillSubmission,
    REVISION_ACTIVE,
    REVISION_RETRACTED,
    REVISION_SUPERSEDED,
    REVISION_VOIDED,
    TrainingFrameArtifact,
    TrainingFrameRevision,
)
from port_tug_feats.tug_schema_adapt.contracts import RawTugObservation
from port_tug_feats.tug_schema_adapt.service import TugSchemaAdaptService


DEFAULT_POLICY: dict[str, Any] = {
    "max_sample_age_minutes": 180.0,
    "min_adopted_samples": 1,
}

EMPTY_SOURCE_REASON = "ARCHIVED_FRAME_NOT_REVISABLE"


def _policy(store: TugWalStore) -> dict[str, Any]:
    merged = dict(DEFAULT_POLICY)
    raw = store.baselines.get("training_revision_policy")
    if isinstance(raw, dict):
        merged.update(raw)
    return merged


def _row_to_revision(row: sqlite3.Row) -> TrainingFrameRevision:
    return TrainingFrameRevision(
        revision_id=int(row["revision_id"]),
        request_id=str(row["request_id"]),
        ledger_id=int(row["ledger_id"]),
        status=str(row["status"]),
        reason=str(row["reason"]),
        config_hash=str(row["config_hash"]),
        adopted_backfill_ids=tuple(json.loads(row["adopted_backfill_ids_json"])),
        base_frame=json.loads(row["base_frame_json"]),
        revised_frame=json.loads(row["revised_frame_json"]),
        created_at_utc=str(row["created_at_utc"]),
        superseded_by=(int(row["superseded_by"]) if row["superseded_by"] is not None else None),
    )


def _fetch_archived_frame(conn: sqlite3.Connection, request_id: str) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT ledger_id, request_id, frame_json, config_hash, schema_version "
        "FROM tug_feature_ledger WHERE request_id = ? ORDER BY ledger_id DESC LIMIT 1",
        (request_id,),
    ).fetchone()


def _fetch_batch(conn: sqlite3.Connection, request_id: str, batch_id: str) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM training_backfill_batches WHERE request_id = ? AND batch_id = ?",
        (request_id, batch_id),
    ).fetchone()


def _fetch_batch_by_fingerprint(conn: sqlite3.Connection, request_id: str, fingerprint: str) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM training_backfill_batches WHERE request_id = ? AND fingerprint = ?",
        (request_id, fingerprint),
    ).fetchone()


def _adoptable_batches(conn: sqlite3.Connection, request_id: str) -> list[sqlite3.Row]:
    return conn.execute(
        "SELECT batch_id, observations_json FROM training_backfill_batches "
        "WHERE request_id = ? AND status = ? ORDER BY created_at_utc, batch_id",
        (request_id, BACKFILL_ADOPTED),
    ).fetchall()


def _fetch_active_revision(conn: sqlite3.Connection, request_id: str) -> sqlite3.Row | None:
    return conn.execute(
        "SELECT * FROM training_frame_revisions WHERE request_id = ? AND status = ? "
        "ORDER BY revision_id DESC LIMIT 1",
        (request_id, REVISION_ACTIVE),
    ).fetchone()


def _sample_epoch(raw: dict[str, Any], index: int) -> float:
    try:
        parsed, _ = parse_utc_epoch(raw["sample_ts"])
    except (KeyError, InvalidPayloadError) as exc:
        raise InvalidPayloadError(
            f"Backfill sample[{index}] has an invalid 'sample_ts'.",
            details={"index": index, "sample_ts": raw.get("sample_ts")},
        ) from exc
    return parsed


def _sample_float(raw: dict[str, Any], key: str, index: int) -> float:
    try:
        value = float(raw[key])
    except (KeyError, TypeError, ValueError) as exc:
        raise InvalidPayloadError(
            f"Backfill sample[{index}] field '{key}' must be numeric.",
            details={"index": index, "field": key},
        ) from exc
    if not math.isfinite(value):
        raise InvalidPayloadError(
            f"Backfill sample[{index}] field '{key}' must be finite.",
            details={"index": index, "field": key, "value": value},
        )
    return value


def adjudicate_submission(
    submission: BackfillSubmission,
    request_ts_iso: str,
    *,
    policy: dict[str, Any],
) -> BackfillAdjudication:
    """Decide which late samples may revise training and which are too early/stale."""
    if not submission.samples:
        raise InvalidPayloadError("Backfill submission requires at least one sample.")
    request_ts_utc, _ = parse_utc_epoch(request_ts_iso)
    max_age_sec = float(policy["max_sample_age_minutes"]) * 60.0
    min_adopted = int(policy.get("min_adopted_samples", 1))

    sample_verdicts: list[dict[str, Any]] = []
    accepted: list[int] = []
    for index, sample in enumerate(submission.samples):
        sample_ts_utc = _sample_epoch(sample.to_dict(), index)
        # Materialize numeric fields now so a bad batch fails before any row is written.
        _sample_float(sample.to_dict(), "vessel_draft_m", index)
        _sample_float(sample.to_dict(), "tidal_velocity_kn", index)
        _sample_float(sample.to_dict(), "draft_clearance_m", index)
        _sample_float(sample.to_dict(), "wind_drift_kn", index)
        age_sec = request_ts_utc - sample_ts_utc
        verdict = {
            "index": index,
            "sample_ts": sample.to_dict()["sample_ts"],
            "age_minutes": round(age_sec / 60.0, 6),
        }
        if age_sec < 0.0:
            verdict["accepted"] = False
            verdict["reason"] = "SAMPLE_AFTER_REQUEST_TS"
        elif age_sec > max_age_sec:
            verdict["accepted"] = False
            verdict["reason"] = "SAMPLE_TOO_STALE_BEFORE_BERTH"
        else:
            verdict["accepted"] = True
            verdict["reason"] = "SAMPLE_WITHIN_TIMELINESS_HORIZON"
            accepted.append(index)
        sample_verdicts.append(verdict)

    details = {
        "request_ts": request_ts_iso,
        "max_sample_age_minutes": float(policy["max_sample_age_minutes"]),
        "sample_verdicts": sample_verdicts,
    }
    if len(accepted) < max(min_adopted, 1):
        return BackfillAdjudication(
            request_id=submission.request_id,
            backfill_batch_id=submission.backfill_batch_id,
            status=BACKFILL_SKIPPED,
            reason="NO_TIMELY_LATE_SAMPLE",
            adopted_sample_count=0,
            details=details,
        )
    return BackfillAdjudication(
        request_id=submission.request_id,
        backfill_batch_id=submission.backfill_batch_id,
        status=BACKFILL_ADOPTED,
        reason="TIMELY_LATE_SAMPLES_ADOPTED",
        adopted_sample_count=len(accepted),
        details=details,
    )


def _build_revised_frame(
    original_frame: dict[str, Any],
    base_ledger_id: int,
    adopted_batches: list[tuple[str, list[dict[str, Any]]]],
    *,
    schema_service: TugSchemaAdaptService,
    welford_service: TideWelfordService,
) -> dict[str, Any]:
    """Recompute training feature values from archived observations plus adopted late samples."""
    source = original_frame.get("source_observations")
    if not isinstance(source, dict) or not source:
        raise PortTugError(
            "Archived frame has no source observations to revise.",
            code=EMPTY_SOURCE_REASON,
            details={"ledger_id": base_ledger_id},
        )

    latest_sample: dict[str, Any] | None = None
    latest_epoch = float("-inf")
    for _batch_id, samples in adopted_batches:
        for raw in samples:
            sample_epoch, _ = parse_utc_epoch(raw["sample_ts"])
            if sample_epoch > latest_epoch:
                latest_epoch = sample_epoch
                latest_sample = raw
    if latest_sample is None:
        raise PortTugError(
            "Adopted backfills produced no usable sample.",
            code=EMPTY_SOURCE_REASON,
            details={"ledger_id": base_ledger_id},
        )

    revised_source = dict(source)
    revised_source["vessel_draft_m"] = float(latest_sample["vessel_draft_m"])
    revised_source["tidal_velocity_kn"] = float(latest_sample["tidal_velocity_kn"])
    revised_source["draft_clearance_m"] = float(latest_sample["draft_clearance_m"])
    revised_source["wind_drift_kn"] = float(latest_sample["wind_drift_kn"])

    norm = welford_service.normalize_sample(
        HydroSample(
            tidal_velocity_kn=revised_source["tidal_velocity_kn"],
            draft_clearance_m=revised_source["draft_clearance_m"],
            wind_drift_kn=revised_source["wind_drift_kn"],
        ),
        use_locked_reference=True,
    )
    target_schema = str(original_frame["schema_version"])
    obs = RawTugObservation(
        observation_id=f"{original_frame['request_id']}:rev{base_ledger_id}:{latest_epoch}",
        bollard_pull_kn=revised_source["bollard_pull_kn"],
        vessel_draft_m=revised_source["vessel_draft_m"],
        tidal_velocity_kn=revised_source["tidal_velocity_kn"],
        draft_clearance_norm=norm.draft_clearance_norm,
        wind_drift_norm=norm.wind_drift_norm,
        tug_power_utilization=revised_source["tug_power_utilization"],
        sector_congestion_ratio=revised_source["sector_congestion_ratio"],
        source_schema=target_schema,
    )
    adapted = schema_service.transform_uncached(obs, target_schema=target_schema)

    revised = dict(original_frame)
    revised["feature_names"] = list(adapted.feature_names)
    revised["feature_vector"] = list(adapted.values)
    revised["weighted_readiness_score"] = adapted.weighted_readiness_score
    revised["config_hash"] = adapted.audit.config_hash
    revised["source_observations"] = revised_source
    revised["revision"] = {
        "base_ledger_id": base_ledger_id,
        "original_feature_vector": list(original_frame.get("feature_vector", [])),
        "applied_sample_ts": latest_sample["sample_ts"],
        "adopted_backfill_ids": [batch_id for batch_id, _ in adopted_batches],
    }
    return revised


def _create_revision_for_request(
    conn: sqlite3.Connection,
    request_id: str,
    *,
    reason: str,
    schema_service: TugSchemaAdaptService,
    welford_service: TideWelfordService,
) -> TrainingFrameRevision | None:
    """Rebuild one active revision from every still-adopted backfill batch."""
    archived = _fetch_archived_frame(conn, request_id)
    if archived is None:
        raise InvalidPayloadError(
            f"No archived feature frame for request_id '{request_id}'.",
            details={"request_id": request_id},
        )
    adoptable = _adoptable_batches(conn, request_id)
    if not adoptable:
        return None

    batches: list[tuple[str, list[dict[str, Any]]]] = []
    for row in adoptable:
        batches.append((str(row["batch_id"]), json.loads(row["observations_json"])))

    base_frame = json.loads(archived["frame_json"])
    revised_frame = _build_revised_frame(
        base_frame,
        int(archived["ledger_id"]),
        batches,
        schema_service=schema_service,
        welford_service=welford_service,
    )

    now_iso = utc_now_iso()
    conn.execute(
        "UPDATE training_frame_revisions SET status = ?, superseded_by = ? "
        "WHERE request_id = ? AND status = ?",
        (REVISION_SUPERSEDED, None, request_id, REVISION_ACTIVE),
    )
    cursor = conn.execute(
        """
        INSERT INTO training_frame_revisions (
            request_id, ledger_id, base_frame_json, revised_frame_json,
            adopted_backfill_ids_json, status, reason, config_hash, created_at_utc, superseded_by
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
        """,
        (
            request_id,
            int(archived["ledger_id"]),
            json.dumps(base_frame, sort_keys=True),
            json.dumps(revised_frame, sort_keys=True),
            json.dumps([batch_id for batch_id, _ in batches]),
            REVISION_ACTIVE,
            reason,
            str(revised_frame["config_hash"]),
            now_iso,
        ),
    )
    new_id = int(cursor.lastrowid)
    # Point the superseded predecessors at the revision that replaced them.
    conn.execute(
        "UPDATE training_frame_revisions SET superseded_by = ? "
        "WHERE request_id = ? AND status = ? AND superseded_by IS NULL",
        (new_id, request_id, REVISION_SUPERSEDED),
    )
    conn.execute(
        "UPDATE training_backfill_batches SET revision_id = ? "
        "WHERE request_id = ? AND status = ?",
        (new_id, request_id, BACKFILL_ADOPTED),
    )
    row = conn.execute(
        "SELECT * FROM training_frame_revisions WHERE revision_id = ?", (new_id,)
    ).fetchone()
    return _row_to_revision(row)


def _result_for_existing_batch(
    store: TugWalStore,
    row: sqlite3.Row,
) -> BackfillIngestResult:
    revisions = store.connection.execute(
        "SELECT revision_id, status FROM training_frame_revisions WHERE request_id = ? "
        "ORDER BY revision_id DESC LIMIT 1",
        (str(row["request_id"]),),
    ).fetchall()
    latest_revision_id = int(revisions[0]["revision_id"]) if revisions else None
    details = json.loads(row["details_json"]) if row["details_json"] else {}
    adjudication = BackfillAdjudication(
        request_id=str(row["request_id"]),
        backfill_batch_id=str(row["batch_id"]),
        status=str(row["status"]),
        reason=str(row["reason"]),
        adopted_sample_count=int(details.get("adopted_sample_count", 0)),
        details=details,
    )
    adopted_ids: tuple[str, ...] = ()
    if row["revision_id"] is not None:
        active = _fetch_active_revision(store.connection, str(row["request_id"]))
        if active is not None:
            adopted_ids = tuple(json.loads(active["adopted_backfill_ids_json"]))
    return BackfillIngestResult(
        request_id=str(row["request_id"]),
        backfill_batch_id=str(row["batch_id"]),
        status=str(row["status"]),
        reason=str(row["reason"]),
        duplicate=True,
        adjudication=adjudication,
        revision_id=latest_revision_id,
        adopted_backfill_ids=adopted_ids,
    )


def submit_backfill(
    store: TugWalStore,
    submission: BackfillSubmission,
    *,
    schema_service: TugSchemaAdaptService,
    welford_service: TideWelfordService,
) -> BackfillIngestResult:
    """Ingest one backfill batch idempotently and revise training frames only when timely."""
    request_id = submission.request_id.strip()
    if not request_id:
        raise InvalidPayloadError("Field 'request_id' is required for backfill submission.")
    if not submission.backfill_batch_id.strip():
        raise InvalidPayloadError("Field 'backfill_batch_id' is required for backfill submission.")

    fingerprint = compute_config_hash(submission.fingerprint_components())
    policy = _policy(store)

    with store.begin_immediate() as conn:
        existing = _fetch_batch(conn, request_id, submission.backfill_batch_id.strip())
        if existing is not None:
            if str(existing["fingerprint"]) != fingerprint:
                raise InvalidPayloadError(
                    "backfill_batch_id was already used with a different payload; "
                    "use a new id for changed late data.",
                    details={"request_id": request_id, "backfill_batch_id": submission.backfill_batch_id},
                )
            return _result_for_existing_batch(store, existing)

        # Same late samples retried under a fresh batch id must not revise twice.
        same_payload = _fetch_batch_by_fingerprint(conn, request_id, fingerprint)
        if same_payload is not None:
            return _result_for_existing_batch(store, same_payload)

        archived = _fetch_archived_frame(conn, request_id)
        if archived is None:
            raise InvalidPayloadError(
                f"No archived feature frame for request_id '{request_id}'.",
                details={"request_id": request_id},
            )
        request_ts_iso = str(json.loads(archived["frame_json"])["request_ts"])
        adjudication = adjudicate_submission(submission, request_ts_iso, policy=policy)

        now_iso = utc_now_iso()
        details = dict(adjudication.details)
        details["adopted_sample_count"] = adjudication.adopted_sample_count
        conn.execute(
            """
            INSERT INTO training_backfill_batches (
                batch_id, request_id, ledger_id, fingerprint, submitted_at_utc,
                observations_json, status, reason, details_json, revision_id, created_at_utc
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?)
            """,
            (
                submission.backfill_batch_id.strip(),
                request_id,
                int(archived["ledger_id"]),
                fingerprint,
                submission.submitted_at_utc or now_iso,
                json.dumps([s.to_dict() for s in submission.samples], sort_keys=True),
                adjudication.status,
                adjudication.reason,
                json.dumps(details, sort_keys=True),
                now_iso,
            ),
        )

        revision: TrainingFrameRevision | None = None
        if adjudication.contributes:
            revision = _create_revision_for_request(
                conn,
                request_id,
                reason=f"backfill:{submission.backfill_batch_id}",
                schema_service=schema_service,
                welford_service=welford_service,
            )
            conn.execute(
                "UPDATE training_backfill_batches SET revision_id = ? "
                "WHERE request_id = ? AND batch_id = ?",
                (revision.revision_id if revision else None, request_id, submission.backfill_batch_id.strip()),
            )

    return BackfillIngestResult(
        request_id=request_id,
        backfill_batch_id=submission.backfill_batch_id,
        status=adjudication.status,
        reason=adjudication.reason,
        duplicate=False,
        adjudication=adjudication,
        revision_id=revision.revision_id if revision else None,
        adopted_backfill_ids=revision.adopted_backfill_ids if revision else (),
    )


def retract_backfill(
    store: TugWalStore,
    request_id: str,
    backfill_batch_id: str,
    *,
    reason: str,
    schema_service: TugSchemaAdaptService,
    welford_service: TideWelfordService,
) -> dict[str, Any]:
    """Retract a backfill batch and purge any training revision that depended on it."""
    with store.begin_immediate() as conn:
        row = conn.execute(
            "SELECT * FROM training_backfill_batches WHERE request_id = ? AND batch_id = ? "
            "ORDER BY created_at_utc DESC LIMIT 1",
            (request_id, backfill_batch_id),
        ).fetchone()
        if row is None:
            raise InvalidPayloadError(
                f"Backfill batch '{backfill_batch_id}' not found for request '{request_id}'.",
                details={"request_id": request_id, "backfill_batch_id": backfill_batch_id},
            )
        already_retracted = str(row["status"]) == BACKFILL_RETRACTED
        conn.execute(
            "UPDATE training_backfill_batches SET status = ?, reason = ? "
            "WHERE request_id = ? AND batch_id = ?",
            (BACKFILL_RETRACTED, reason, request_id, backfill_batch_id),
        )

        revoked_ids: list[tuple[int, str]] = []
        revisions = conn.execute(
            "SELECT revision_id, adopted_backfill_ids_json, status FROM training_frame_revisions "
            "WHERE request_id = ?",
            (request_id,),
        ).fetchall()
        for rev in revisions:
            adopted = json.loads(rev["adopted_backfill_ids_json"])
            if backfill_batch_id in adopted:
                previous_status = str(rev["status"])
                # Already-untrusted revisions stay untrusted; the rest become retracted.
                new_status = (
                    previous_status
                    if previous_status in (REVISION_RETRACTED, REVISION_VOIDED)
                    else REVISION_RETRACTED
                )
                revoked_ids.append((int(rev["revision_id"]), previous_status))
                conn.execute(
                    "UPDATE training_frame_revisions SET status = ?, superseded_by = NULL "
                    "WHERE revision_id = ?",
                    (new_status, int(rev["revision_id"])),
                )

        rebuilt = None
        # Recomputed once, on the first effective retraction. Replays leave the
        # already-rebuilt revision untouched.
        if revoked_ids and not already_retracted:
            rebuilt = _create_revision_for_request(
                conn,
                request_id,
                reason=f"recompute_after_retract:{backfill_batch_id}",
                schema_service=schema_service,
                welford_service=welford_service,
            )

    return {
        "request_id": request_id,
        "backfill_batch_id": backfill_batch_id,
        "retracted": True,
        "already_retracted": already_retracted,
        "revoked_revision_ids": [rid for rid, _ in revoked_ids],
        "recomputed_revision_id": rebuilt.revision_id if rebuilt else None,
        "remaining_adopted_backfill_ids": (
            list(rebuilt.adopted_backfill_ids)
            if rebuilt
            else _remaining_adopted_ids(conn, request_id)
        ),
    }


def _remaining_adopted_ids(conn: sqlite3.Connection, request_id: str) -> list[str]:
    return [str(r["batch_id"]) for r in _adoptable_batches(conn, request_id)]


def resolve_training_frame(store: TugWalStore, request_id: str) -> TrainingFrameArtifact:
    """Return the original archived frame plus any non-retracted active revision."""
    archived = _fetch_archived_frame(store.connection, request_id)
    if archived is None:
        raise InvalidPayloadError(
            f"No archived feature frame for request_id '{request_id}'.",
            details={"request_id": request_id},
        )
    original = json.loads(archived["frame_json"])
    active = _fetch_active_revision(store.connection, request_id)
    all_revisions = store.connection.execute(
        "SELECT revision_id FROM training_frame_revisions WHERE request_id = ?",
        (request_id,),
    ).fetchall()
    had_revisions = len(all_revisions) > 0

    if active is None:
        return TrainingFrameArtifact(
            request_id=request_id,
            ledger_id=int(archived["ledger_id"]),
            training_available=True,
            original_frame=original,
            revision_id=None,
            training_frame=original,
            adopted_backfill_ids=(),
            revision_status="original",
            revision_reason=(
                "revision_superseded_by_retraction" if had_revisions else "no_timely_backfill_adopted"
            ),
        )
    rev = _row_to_revision(active)
    return TrainingFrameArtifact(
        request_id=request_id,
        ledger_id=int(archived["ledger_id"]),
        training_available=True,
        original_frame=original,
        revision_id=rev.revision_id,
        training_frame=rev.revised_frame,
        adopted_backfill_ids=rev.adopted_backfill_ids,
        revision_status=rev.status,
        revision_reason=rev.reason,
    )


def list_training_frames(store: TugWalStore, *, limit: int = 100) -> list[TrainingFrameArtifact]:
    if limit <= 0:
        raise InvalidPayloadError("Training frame query limit must be positive.")
    rows = store.connection.execute(
        "SELECT request_id FROM tug_feature_ledger "
        "GROUP BY request_id ORDER BY MAX(ledger_id) DESC LIMIT ?",
        (int(limit),),
    ).fetchall()
    return [resolve_training_frame(store, str(r["request_id"])) for r in rows]


def revision_history(store: TugWalStore, request_id: str) -> list[TrainingFrameRevision]:
    rows = store.connection.execute(
        "SELECT * FROM training_frame_revisions WHERE request_id = ? ORDER BY revision_id DESC",
        (request_id,),
    ).fetchall()
    return [_row_to_revision(r) for r in rows]


def backfill_audit(store: TugWalStore, *, request_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
    """Ledger-side view of every backfill batch and which revision adopted it."""
    if limit <= 0:
        raise InvalidPayloadError("Backfill query limit must be positive.")
    clauses = ""
    params: list[Any] = []
    if request_id:
        clauses = "WHERE request_id = ?"
        params.append(request_id)
    rows = store.connection.execute(
        f"SELECT * FROM training_backfill_batches {clauses} "
        "ORDER BY created_at_utc DESC, batch_id DESC LIMIT ?",
        tuple(params) + (int(limit),),
    ).fetchall()
    out: list[dict[str, Any]] = []
    for row in rows:
        details = json.loads(row["details_json"]) if row["details_json"] else {}
        out.append(
            {
                "request_id": str(row["request_id"]),
                "backfill_batch_id": str(row["batch_id"]),
                "ledger_id": int(row["ledger_id"]),
                "submitted_at_utc": str(row["submitted_at_utc"]),
                "status": str(row["status"]),
                "reason": str(row["reason"]),
                "adopted_sample_count": int(details.get("adopted_sample_count", 0)),
                "sample_verdicts": details.get("sample_verdicts", []),
                "revision_id": int(row["revision_id"]) if row["revision_id"] is not None else None,
                "fingerprint": str(row["fingerprint"]),
            }
        )
    return out

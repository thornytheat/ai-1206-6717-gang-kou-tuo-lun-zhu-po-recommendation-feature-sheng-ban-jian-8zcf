"""Public service facade for timing-adjudicated offline training-frame revision."""

from __future__ import annotations

from typing import Any

from port_tug_feats.core.tug_wal_store import TugWalStore
from port_tug_feats.tide_welford_stat.service import TideWelfordService
from port_tug_feats.training_frame_revision.contracts import (
    BackfillIngestResult,
    BackfillSubmission,
    TrainingFrameArtifact,
    TrainingFrameRevision,
)
from port_tug_feats.training_frame_revision.revision_engine import (
    backfill_audit,
    list_training_frames,
    resolve_training_frame,
    retract_backfill,
    revision_history,
    submit_backfill,
)
from port_tug_feats.tug_schema_adapt.service import TugSchemaAdaptService


class TrainingFrameRevisionService:
    """Service deciding when late data may revise training frames and recording adoption."""

    def __init__(
        self,
        store: TugWalStore,
        *,
        schema_service: TugSchemaAdaptService | None = None,
        welford_service: TideWelfordService | None = None,
    ) -> None:
        self._store = store
        self._schema = schema_service or TugSchemaAdaptService(store=store)
        self._welford = welford_service or TideWelfordService(
            reference_moments=store.baselines.get("reference_moments")
        )

    def submit_backfill(self, submission: BackfillSubmission) -> BackfillIngestResult:
        return submit_backfill(
            self._store,
            submission,
            schema_service=self._schema,
            welford_service=self._welford,
        )

    def retract_backfill(self, request_id: str, backfill_batch_id: str, *, reason: str) -> dict[str, Any]:
        return retract_backfill(
            self._store,
            request_id,
            backfill_batch_id,
            reason=reason,
            schema_service=self._schema,
            welford_service=self._welford,
        )

    def training_frame(self, request_id: str) -> TrainingFrameArtifact:
        return resolve_training_frame(self._store, request_id)

    def list_training_frames(self, *, limit: int = 100) -> list[TrainingFrameArtifact]:
        return list_training_frames(self._store, limit=limit)

    def revision_history(self, request_id: str) -> list[TrainingFrameRevision]:
        return revision_history(self._store, request_id)

    def backfill_audit(self, *, request_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        return backfill_audit(self._store, request_id=request_id, limit=limit)

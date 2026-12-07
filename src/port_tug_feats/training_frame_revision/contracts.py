"""Data contracts for backfill adjudication and training-frame revision bookkeeping."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


# Backfill batch lifecycle statuses.
BACKFILL_PENDING = "pending"
BACKFILL_ADOPTED = "adopted"
BACKFILL_SKIPPED = "skipped"
BACKFILL_RETRACTED = "retracted"
BACKFILL_SUPERSEDED = "superseded"

# Revision lifecycle statuses.
REVISION_ACTIVE = "active"
REVISION_SUPERSEDED = "superseded"
REVISION_RETRACTED = "retracted"
# An ancestor revision whose lineage depended on a retracted backfill; never trainable.
REVISION_VOIDED = "voided"


@dataclass(frozen=True)
class BackfillSample:
    """A single late hydro-meteorological observation cited by a backfill batch.

    ``sample_ts`` is the UTC observation time; it must lie strictly before the
    archived berthing ``request_ts`` so adopting it cannot leak the outcome.
    """

    sample_ts: str | int | float
    vessel_draft_m: float
    tidal_velocity_kn: float
    draft_clearance_m: float
    wind_drift_kn: float
    source: str = "late_report"

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_ts": self.sample_ts if isinstance(self.sample_ts, (int, float)) else str(self.sample_ts),
            "vessel_draft_m": self.vessel_draft_m,
            "tidal_velocity_kn": self.tidal_velocity_kn,
            "draft_clearance_m": self.draft_clearance_m,
            "wind_drift_kn": self.wind_drift_kn,
            "source": self.source,
        }


@dataclass(frozen=True)
class BackfillSubmission:
    """One backfill report batch submitted against an archived berthing request."""

    request_id: str
    backfill_batch_id: str
    samples: tuple[BackfillSample, ...]
    submitted_at_utc: str | None = None
    reason: str = "late_report_backfill"

    def fingerprint_components(self) -> dict[str, Any]:
        """Canonical payload used for idempotent dedupe of retried submissions.

        The batch id is deliberately excluded so a retry that re-uses the same
        late samples under a different id is still recognized as the same effect.
        """
        return {"samples": [s.to_dict() for s in self.samples]}


@dataclass(frozen=True)
class BackfillAdjudication:
    """System verdict on whether a backfill batch may feed training-frame revision."""

    request_id: str
    backfill_batch_id: str
    status: str
    reason: str
    adopted_sample_count: int = 0
    details: dict[str, Any] = field(default_factory=dict)

    @property
    def contributes(self) -> bool:
        return self.status == BACKFILL_ADOPTED and self.adopted_sample_count > 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "backfill_batch_id": self.backfill_batch_id,
            "status": self.status,
            "reason": self.reason,
            "adopted_sample_count": self.adopted_sample_count,
            "details": dict(self.details),
        }


@dataclass(frozen=True)
class TrainingFrameRevision:
    """A training-only revision of an archived frame, bound to the original ledger row."""

    revision_id: int
    request_id: str
    ledger_id: int
    status: str
    reason: str
    config_hash: str
    adopted_backfill_ids: tuple[str, ...]
    base_frame: dict[str, Any]
    revised_frame: dict[str, Any]
    created_at_utc: str
    superseded_by: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "revision_id": self.revision_id,
            "request_id": self.request_id,
            "ledger_id": self.ledger_id,
            "status": self.status,
            "reason": self.reason,
            "config_hash": self.config_hash,
            "adopted_backfill_ids": list(self.adopted_backfill_ids),
            "base_frame": self.base_frame,
            "revised_frame": self.revised_frame,
            "created_at_utc": self.created_at_utc,
            "superseded_by": self.superseded_by,
        }


@dataclass(frozen=True)
class TrainingFrameArtifact:
    """Training-time view of a request: original archive plus the active revision."""

    request_id: str
    ledger_id: int
    training_available: bool
    original_frame: dict[str, Any]
    revision_id: int | None
    training_frame: dict[str, Any]
    adopted_backfill_ids: tuple[str, ...]
    revision_status: str
    revision_reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "ledger_id": self.ledger_id,
            "training_available": self.training_available,
            "original_frame": self.original_frame,
            "revision_id": self.revision_id,
            "training_frame": self.training_frame,
            "adopted_backfill_ids": list(self.adopted_backfill_ids),
            "revision_status": self.revision_status,
            "revision_reason": self.revision_reason,
        }


@dataclass(frozen=True)
class BackfillIngestResult:
    """Outcome returned after ingesting one backfill submission batch."""

    request_id: str
    backfill_batch_id: str
    status: str
    reason: str
    duplicate: bool
    adjudication: BackfillAdjudication
    revision_id: int | None
    adopted_backfill_ids: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "request_id": self.request_id,
            "backfill_batch_id": self.backfill_batch_id,
            "status": self.status,
            "reason": self.reason,
            "duplicate": self.duplicate,
            "adjudication": self.adjudication.to_dict(),
            "revision_id": self.revision_id,
            "adopted_backfill_ids": list(self.adopted_backfill_ids),
        }

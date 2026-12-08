# SPDX-FileCopyrightText: Copyright (c) 2026, COPYRIGHT-OWNER-TBC
# SPDX-License-Identifier: Apache-2.0

"""Running the reference match step on demand, from the API server.

The step asks the model about every term that is due, so a run can take
minutes. The route starts it after answering and this module keeps what the
latest run is doing, for the status route to report. One run at a time: the
API server is a single process, so a lock here is enough to stop two runs
asking the model the same questions at once.

Compilation runs the same step at its end, on the ingestion service. A run is
not started while a compilation is running; the ingestion service is asked,
as the compilation status route asks it.
"""

from __future__ import annotations

import logging
import threading
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any

from auto_ontology.semantic.reference_match import match_reference_ontologies
from auto_ontology.server.ingestion.proxy import is_semantic_compilation_running

logger = logging.getLogger(__name__)


class MatchRunRefused(RuntimeError):
    """A run cannot start now; the message says why."""


@dataclass
class _Snapshot:
    running: bool = False
    database_name: str | None = None
    force: bool = False
    started_at: datetime | None = None
    finished_at: datetime | None = None
    summary: dict[str, int] | None = None
    error: str | None = None


class MatchRunState:
    """What the latest run was asked to do, and how it went."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._snapshot = _Snapshot()

    def begin(self, database_name: str | None, *, force: bool) -> bool:
        """Mark a run as started; ``False`` when one is running already."""
        with self._lock:
            if self._snapshot.running:
                return False
            self._snapshot = _Snapshot(
                running=True,
                database_name=database_name,
                force=force,
                started_at=datetime.now(UTC),
            )
            return True

    def finish(
        self, *, summary: dict[str, int] | None = None, error: str | None = None
    ) -> None:
        with self._lock:
            self._snapshot.running = False
            self._snapshot.finished_at = datetime.now(UTC)
            self._snapshot.summary = summary
            self._snapshot.error = error

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return asdict(self._snapshot)


_state = MatchRunState()


def start_run(database_name: str | None, *, force: bool) -> None:
    """Claim the one run slot, or raise :class:`MatchRunRefused`.

    The caller then calls :func:`run` (later, off the request) to do the work
    and free the slot again.
    """
    if is_semantic_compilation_running():
        raise MatchRunRefused(
            "A semantic compilation is running, and it matches terms to the "
            "reference ontologies when it ends. Try again once it has finished."
        )
    if not _state.begin(database_name, force=force):
        raise MatchRunRefused("A reference match run is already running")


def run(database_name: str | None, *, force: bool) -> None:
    """Run the match step for a slot :func:`start_run` claimed, and record how it went.

    Never raises: it runs after the response has gone, so a failure is logged
    and kept for the status route instead.
    """
    try:
        summary = match_reference_ontologies(database_name, force=force)
    except Exception as exc:
        logger.exception(
            "Reference match run failed (database=%r, force=%r)", database_name, force
        )
        _state.finish(error=str(exc) or type(exc).__name__)
        return
    _state.finish(summary=asdict(summary))


def status() -> dict[str, Any]:
    """The latest run: whether it is running, its scope, times and outcome."""
    return _state.snapshot()

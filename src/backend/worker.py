"""Independent publication worker: ``python -m backend.worker``.

Polls PostgreSQL for durable document and publication jobs, renews leases for
long parsing/model calls, and commits each fenced result or immutable release.
"""

from __future__ import annotations

import os
import time
from typing import Callable

from fastapi import HTTPException

from .store import LEASE_SECONDS, Store, build_release, claim_job, fail_job
from .document_jobs import process_document
from .errors import safe_error_message


def run_once(store: Store, *, lease_seconds: int = LEASE_SECONDS) -> dict | None:
    """Claim and process at most one ready job; return the updated job or None."""
    with store.connect() as db:
        candidate = db.execute(
            '''select kb,id from jobs
               where state in ('queued','building')
                 and (kind<>'publish' or state='queued' or (expires is null or expires <= now()))
                 and (state='queued' or expires is null or expires <= now())
               order by created,id
               for update skip locked
               limit 1'''
        ).fetchone()
        if not candidate:
            return None
        job, lease = claim_job(db, candidate['kb'], candidate['id'], lease_seconds)
    kb = job['kb']
    job_id = job['id']
    try:
        with store.connect() as db:
            if job['kind'] in ('parse', 'extract'):
                return process_document(store, {**job, 'lease': lease}, lease_seconds)
            if job['kind'] != 'publish':
                raise ValueError('unsupported job kind: ' + job['kind'])
            updated, _switched = build_release(store, db, kb, job, lease)
            return updated
    except Exception as exc:
        message = safe_error_message(str(exc.detail) if isinstance(exc, HTTPException) else str(exc))
        try:
            with store.connect() as db:
                return fail_job(db, kb, job_id, lease, message, {'code': getattr(exc, 'code', type(exc).__name__)})
        except Exception:
            return None


def run_forever(
    store: Store,
    *,
    poll_interval: float = 1.0,
    lease_seconds: int = LEASE_SECONDS,
    should_stop: Callable[[], bool] | None = None,
) -> None:
    """Process ready jobs until interrupted or ``should_stop`` returns true."""
    while not (should_stop and should_stop()):
        job = run_once(store, lease_seconds=lease_seconds)
        if job is None and not (should_stop and should_stop()):
            time.sleep(poll_interval)


def main() -> None:
    store = Store(os.environ['DATABASE_URL'])
    poll_interval = float(os.getenv('WORKER_POLL_SECONDS') or '1.0')
    lease_seconds = int(os.getenv('WORKER_LEASE_SECONDS') or str(LEASE_SECONDS))
    try:
        run_forever(store, poll_interval=poll_interval, lease_seconds=lease_seconds)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()

"""E06: sync robot episode metadata to a (flaky) remote database.

Reported: Google DeepMind robotics RE coding round ("implementing syncing to a mock database").
Budget: 35 min. The interview is about idempotency, retries and conflicts, not syntax.

Local state: dict episode_id -> (version: int, payload: dict). The remote is MockDB below (given, do not edit).
Rules:
- remote missing the id, or remote version < local version: upsert (counts as `uploaded`).
- remote version == local version: nothing to do (`skipped`), even if payloads differ (versions are the contract).
- remote version > local version: do NOT overwrite; record the id in `conflicts`.
- TransientError: retry up to max_retries times in total per record (call `backoff(attempt)` before each retry,
  attempt = 1, 2, ...). Still failing: record the id in `failed` and continue with the others.
- StaleWrite raised by upsert (someone wrote a newer version between your get and your upsert): `conflicts`.
- Process ids in sorted order. Running sync twice must upload nothing the second time.
"""
from dataclasses import dataclass, field


class TransientError(Exception):
    pass


class StaleWrite(Exception):
    pass


class MockDB:
    """Given. fail_plan: dict id -> number of upcoming upsert calls on that id that raise TransientError."""

    def __init__(self, rows=None, fail_plan=None):
        self.rows = dict(rows or {})
        self.fail_plan = dict(fail_plan or {})
        self.upsert_calls = 0

    def get(self, eid):
        return self.rows.get(eid)

    def upsert(self, eid, version, payload):
        self.upsert_calls += 1
        if self.fail_plan.get(eid, 0) > 0:
            self.fail_plan[eid] -= 1
            raise TransientError(eid)
        cur = self.rows.get(eid)
        if cur is not None and cur[0] > version:
            raise StaleWrite(eid)
        self.rows[eid] = (version, payload)


@dataclass
class SyncReport:
    uploaded: list = field(default_factory=list)
    skipped: list = field(default_factory=list)
    conflicts: list = field(default_factory=list)
    failed: list = field(default_factory=list)


def sync(local: dict, db: MockDB, max_retries: int = 3, backoff=lambda attempt: None) -> SyncReport:
    # >>> SOLUTION
    report = SyncReport()
    for eid in sorted(local):
        version, payload = local[eid]
        remote = db.get(eid)
        if remote is not None and remote[0] == version:
            report.skipped.append(eid)
            continue
        if remote is not None and remote[0] > version:
            report.conflicts.append(eid)
            continue
        for attempt in range(max_retries):
            if attempt:
                backoff(attempt)
            try:
                db.upsert(eid, version, payload)
                report.uploaded.append(eid)
                break
            except TransientError:
                continue
            except StaleWrite:
                report.conflicts.append(eid)
                break
        else:
            report.failed.append(eid)
    return report
    # <<< SOLUTION

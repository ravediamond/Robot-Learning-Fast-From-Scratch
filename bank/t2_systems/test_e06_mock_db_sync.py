from e06_mock_db_sync import MockDB, StaleWrite, sync


def test_basic_cases():
    local = {"e1": (1, {"n": 10}), "e2": (2, {"n": 20}), "e3": (1, {"n": 30}), "e4": (1, {})}
    db = MockDB(rows={"e2": (1, {}), "e3": (1, {"other": 1}), "e4": (5, {})})
    r = sync(local, db)
    assert r.uploaded == ["e1", "e2"] and r.skipped == ["e3"] and r.conflicts == ["e4"] and r.failed == []
    assert db.rows["e2"] == (2, {"n": 20}) and db.rows["e4"] == (5, {})


def test_idempotent():
    local = {f"e{i}": (1, {"i": i}) for i in range(5)}
    db = MockDB()
    sync(local, db)
    calls = db.upsert_calls
    r = sync(local, db)
    assert r.uploaded == [] and len(r.skipped) == 5 and db.upsert_calls == calls


def test_retries_then_success_and_failure():
    waits = []
    local = {"a": (1, {}), "b": (1, {}), "c": (1, {})}
    db = MockDB(fail_plan={"a": 2, "b": 3})
    r = sync(local, db, max_retries=3, backoff=waits.append)
    assert r.uploaded == ["a", "c"] and r.failed == ["b"]
    assert waits == [1, 2, 1, 2]  # a: two retries; b: two retries then gives up
    assert db.upsert_calls == 3 + 3 + 1


def test_stale_write_race():
    class RacyDB(MockDB):
        def upsert(self, eid, version, payload):
            self.rows[eid] = (version + 1, {"someone": "else"})  # concurrent writer wins
            raise StaleWrite(eid)

    r = sync({"x": (1, {})}, RacyDB())
    assert r.conflicts == ["x"] and r.uploaded == [] and r.failed == []

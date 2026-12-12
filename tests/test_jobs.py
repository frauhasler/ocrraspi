"""Job store tests (issue #20)."""
from ocr_service.jobs import DONE, ERROR, QUEUED, RUNNING, JobStore


def test_create_and_get():
    store = JobStore()
    job = store.create("a.png", "text", False)
    assert job.status == QUEUED
    assert store.get(job.id) is job
    assert store.get("nope") is None


def test_lifecycle_running_done():
    store = JobStore()
    job = store.create("a.png")
    store.set_running(job.id)
    assert store.get(job.id).status == RUNNING
    store.finish(job.id, {"pages": [], "meta": {}})
    got = store.get(job.id)
    assert got.status == DONE
    assert got.result == {"pages": [], "meta": {}}
    assert got.finished_at is not None


def test_fail():
    store = JobStore()
    job = store.create("a.png")
    store.set_running(job.id)
    store.fail(job.id, "boom")
    got = store.get(job.id)
    assert got.status == ERROR
    assert got.error == "boom"


def test_history_cleanup_keeps_recent():
    store = JobStore(max_history=3)
    ids = []
    for _ in range(10):
        job = store.create("a.png")
        store.finish(job.id, {"pages": []})
        ids.append(job.id)
    assert len(store) == 3
    for jid in ids[-3:]:
        assert store.get(jid) is not None
    for jid in ids[:-3]:
        assert store.get(jid) is None

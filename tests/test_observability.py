import asyncio
import concurrent.futures
import json
import logging
import time
import uuid

import pytest
from fastapi import BackgroundTasks, FastAPI
from fastapi.testclient import TestClient

from observability import profiler, transport
from scripts.telemetry_maintenance import parse_logs


def test_nested_exclusive_thread_cpu_and_async_wall():
    trace = profiler.Trace()
    token = profiler._current.set(trace)
    try:
        with profiler.stage("parent"):
            with profiler.stage("child"):
                sum(i*i for i in range(20000))
        child, parent = trace.spans
        assert child["cpu_ns"] > 0
        assert parent["cpu_ns"] >= child["cpu_ns"]
        assert parent["exclusive_cpu_ns"] + child["exclusive_cpu_ns"] == parent["cpu_ns"]
        @profiler.profiled("wait")
        async def wait():
            await asyncio.sleep(.001)
        asyncio.run(wait())
        assert trace.spans[-1]["cpu_ns"] is None
        assert trace.spans[-1]["wall_ns"] > 0
    finally:
        profiler._current.reset(token)


def test_request_capture_background_privacy_and_firestore(monkeypatch):
    from firestore_telemetry import record_firestore_op
    monkeypatch.setenv("LATERBOX_CPU_PROFILING_ENABLED", "1")
    captured = []
    monkeypatch.setattr(transport, "deliver", lambda records: captured.extend(records))
    app = FastAPI()
    app.add_middleware(profiler.ProfilingMiddleware)
    @app.get("/thing/{thing_id}")
    @profiler.profiled_route("endpoint")
    def thing(thing_id: str, background_tasks: BackgroundTasks):
        @profiler.profiled("background")
        def bg():
            record_firestore_op(repository="test", collection="sample", op_type="write", count=2)
        background_tasks.add_task(bg)
        with profiler.stage("work"):
            sum(range(100))
        return {"secret": thing_id}

    response = TestClient(app).get("/thing/PRIVATE?token=PRIVATE", headers={"Authorization":"Bearer PRIVATE"})
    assert response.status_code == 200
    [record] = captured
    assert record["route"] == "/thing/{thing_id}"
    assert "PRIVATE" not in json.dumps(record)
    assert record["response_end_ns"] is not None
    assert record["status"] == 200
    spans = {span["stage"]: span for span in record["spans"]}
    assert spans["background"]["offset_ns"] >= record["response_start_ns"]
    assert spans["work"]["cpu_ns"] >= 0
    assert record["firestore_operations"][0]["count"] == 2


def test_disabled_has_no_export(monkeypatch):
    monkeypatch.setenv("LATERBOX_CPU_PROFILING_ENABLED", "0")
    def fail(*args):
        pytest.fail("unexpected export")
    monkeypatch.setattr(transport, "deliver", fail)
    app = FastAPI()
    app.add_middleware(profiler.ProfilingMiddleware)
    @app.get("/")
    def index():
        return "ok"
    assert TestClient(app).get("/").status_code == 200


def test_transport_failure_does_not_break_response_and_recoverable(monkeypatch, caplog):
    monkeypatch.setenv("LATERBOX_CPU_PROFILING_ENABLED", "1")
    def fail(*args):
        raise RuntimeError("private failure")
    monkeypatch.setattr(transport, "deliver", fail)
    app = FastAPI()
    app.add_middleware(profiler.ProfilingMiddleware)
    @app.get("/")
    def index():
        return "ok"
    with caplog.at_level(logging.INFO):
        assert TestClient(app).get("/").status_code == 200
    records, started, acked, invalid = parse_logs(caplog.text.splitlines())
    assert len(records) == 1 and records[0]["trace_id"] in started
    assert not invalid and not acked
    assert "private failure" not in caplog.text


def test_concurrent_request_contexts_and_threadpool():
    def run(label):
        trace = profiler.Trace()
        token = profiler._current.set(trace)
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
                def task():
                    with profiler.stage(label):
                        time.sleep(.005)
                profiler.submit_with_context(pool, task).result()
            return trace
        finally:
            profiler._current.reset(token)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.map(run, ("a", "b"))
    assert [s["stage"] for s in a.spans] == ["a"]
    assert [s["stage"] for s in b.spans] == ["b"]


def test_span_limits_are_explicit(monkeypatch):
    monkeypatch.setattr(profiler, "MAX_SPANS", 1)
    trace = profiler.Trace()
    trace.add({"stage":"a"})
    trace.add({"stage":"b"})
    assert trace.dropped_spans == 1


def test_batch_acknowledgement(monkeypatch):
    seen = []
    monkeypatch.setattr(transport, "_deliver_batch", lambda rows: seen.extend(rows))
    records = [{"trace_id":str(uuid.uuid4())} for _ in range(10)]
    with concurrent.futures.ThreadPoolExecutor(max_workers=10) as pool:
        list(pool.map(lambda row: transport.deliver([row]), records))
    assert sorted(r["trace_id"] for r in seen) == sorted(r["trace_id"] for r in records)


def test_secret_key_header_only(monkeypatch):
    import httpx
    monkeypatch.setenv("LATERBOX_TELEMETRY_SUPABASE_URL", "https://example.supabase.co")
    monkeypatch.setenv("LATERBOX_TELEMETRY_SUPABASE_SECRET_KEY", "sb_secret_example")
    def handler(request):
        assert request.headers["apikey"] == "sb_secret_example"
        assert "Authorization" not in request.headers
        assert request.url.path == "/rest/v1/rpc/laterbox_ingest_traces"
        return httpx.Response(200, json=1)
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        monkeypatch.setattr(transport, "client", lambda: client)
        transport._deliver_batch([{"trace_id":"test"}])


def test_real_app_gzip_and_json_stages(monkeypatch):
    import api
    monkeypatch.setenv("LATERBOX_CPU_PROFILING_ENABLED", "1")
    captured = []
    monkeypatch.setattr(transport, "deliver", lambda records: captured.extend(records))
    response = TestClient(api.app).get("/health")
    assert response.status_code == 200
    assert captured[0]["route"] == "/health"
    assert any(s["stage"] == "response.json_render" for s in captured[0]["spans"])
    app = FastAPI()
    app.add_middleware(api._SelectiveGZipMiddleware)
    app.add_middleware(profiler.ProfilingMiddleware)
    @app.get("/large")
    def large():
        return {"text": "x" * 10000}
    response = TestClient(app).get("/large", headers={"Accept-Encoding": "gzip"})
    assert response.headers["Content-Encoding"] == "gzip"
    assert response.json()["text"] == "x" * 10000
    if hasattr(api.GZipResponder, "apply_compression"):
        assert any(s["stage"] == "response.gzip_middleware" for s in captured[-1]["spans"])

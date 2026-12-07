"""Opt-in request tracing. CPU is measured only within synchronous thread spans."""
from __future__ import annotations

import asyncio
import contextvars
import functools
import inspect
import logging
import os
import threading
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone

logger = logging.getLogger("laterbox.observability")
_current = contextvars.ContextVar("observability_trace", default=None)
_stack = threading.local()
_instance = str(uuid.uuid4())
MAX_SPANS = 4096
MAX_OPS = 1024
MAX_EVENTS = 1024
_active_lock = threading.Lock()
_active = 0
_sequence = 0


def capturing():
    return _current.get() is not None


def enabled():
    return os.getenv("LATERBOX_CPU_PROFILING_ENABLED", "").lower().strip() in ("1", "true", "yes")


def utc_now():
    return datetime.now(timezone.utc).isoformat()


class Trace:
    def __init__(self):
        self.id = str(uuid.uuid4())
        self.start = time.perf_counter_ns()
        self.started_at = utc_now()
        self.spans = []
        self.operations = {}
        self.events = []
        self.dropped_events = 0
        self.dropped_spans = 0
        self.dropped_operations = 0
        self.lock = threading.Lock()
        self.closed = False

    def add(self, span):
        with self.lock:
            if self.closed or len(self.spans) >= MAX_SPANS:
                self.dropped_spans += 1
            else:
                self.spans.append(span)

    def operation(self, repository, collection, op, count, cache):
        key = (repository, collection, op, cache)
        with self.lock:
            if self.closed or (key not in self.operations and len(self.operations) >= MAX_OPS):
                self.dropped_operations += count
            else:
                self.operations[key] = self.operations.get(key, 0) + count


@contextmanager
def stage(name):
    trace = _current.get()
    if trace is None:
        yield
        return
    frames = getattr(_stack, "frames", None)
    if frames is None:
        frames = _stack.frames = []
    parent = frames[-1] if frames and frames[-1]["trace"] is trace else None
    frame = {"trace": trace, "children": 0}
    frames.append(frame)
    start = time.perf_counter_ns()
    cpu = time.thread_time_ns()
    error = None
    try:
        yield
    except BaseException as exc:
        error = type(exc).__name__
        raise
    finally:
        elapsed_cpu = time.thread_time_ns() - cpu
        wall = time.perf_counter_ns() - start
        frames.pop()
        if parent is not None:
            parent["children"] += elapsed_cpu
        trace.add({"stage": name, "kind": "sync", "cpu_ns": elapsed_cpu,
                   "exclusive_cpu_ns": max(0, elapsed_cpu - frame["children"]),
                   "wall_ns": wall, "offset_ns": start - trace.start,
                   "thread": threading.get_ident(), "error": error})


def profiled(name):
    def decorate(fn):
        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def async_wrapper(*args, **kwargs):
                trace = _current.get()
                if trace is None:
                    return await fn(*args, **kwargs)
                start = time.perf_counter_ns()
                error = None
                try:
                    return await fn(*args, **kwargs)
                except BaseException as exc:
                    error = type(exc).__name__
                    raise
                finally:
                    trace.add({"stage": name, "kind": "async", "cpu_ns": None,
                               "exclusive_cpu_ns": None, "wall_ns": time.perf_counter_ns() - start,
                               "offset_ns": start - trace.start, "error": error})
            return async_wrapper
        @functools.wraps(fn)
        def sync_wrapper(*args, **kwargs):
            with stage(name):
                return fn(*args, **kwargs)
        return sync_wrapper
    return decorate


def profiled_route(name):
    def decorate(fn):
        wrapped = profiled(name)(fn)
        # FastAPI resolves annotations using the callable's module globals.
        # Resolve forward annotations against the original function now.
        wrapped.__signature__ = inspect.signature(fn, eval_str=True)
        return wrapped
    return decorate

def record_event(kind, **fields):
    trace = _current.get()
    if trace is None:
        return
    # Only fixed call-site metadata; never pass arbitrary request content.
    with trace.lock:
        if trace.closed or len(trace.events) >= MAX_EVENTS:
            trace.dropped_events += 1
        else:
            trace.events.append({"kind": kind, "offset_ns": time.perf_counter_ns() - trace.start, **fields})


def record_firestore(repository, collection, op, count, cache):
    trace = _current.get()
    if trace is not None:
        trace.operation(repository, collection, op, count, cache)


def submit_with_context(executor, fn, *args, **kwargs):
    if _current.get() is None:
        return executor.submit(fn, *args, **kwargs)
    ctx = contextvars.copy_context()
    return executor.submit(ctx.run, fn, *args, **kwargs)


def _rss_bytes():
    try:
        with open("/proc/self/status", encoding="ascii") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError):
        pass
    return None


def _route(scope):
    route = scope.get("route")
    return getattr(route, "path", None) or "_unmatched_or_middleware"


class ProfilingMiddleware:
    """Outer ASGI user middleware; captures completed body and background work."""
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http" or not enabled():
            return await self.app(scope, receive, send)
        from observability.transport import deliver, fallback
        global _active, _sequence
        logger.setLevel(logging.INFO)
        trace = Trace()
        with _active_lock:
            _active += 1
            _sequence += 1
            concurrency, sequence = _active, _sequence
        token = _current.set(trace)
        status = None
        response_start = None
        response_end = None
        request_bytes = response_bytes = 0
        error = None
        process_start = time.process_time_ns()
        logger.info("telemetry_start %s instance=%s sequence=%d", trace.id, _instance, sequence)

        async def counted_receive():
            nonlocal request_bytes
            message = await receive()
            if message.get("type") == "http.request":
                request_bytes += len(message.get("body", b""))
            return message

        async def counted_send(message):
            nonlocal status, response_start, response_end, response_bytes
            if message["type"] == "http.response.start":
                status = message["status"]
                response_start = time.perf_counter_ns() - trace.start
            elif message["type"] == "http.response.body":
                response_bytes += len(message.get("body", b""))
            await send(message)
            if message["type"] == "http.response.body" and not message.get("more_body", False):
                response_end = time.perf_counter_ns() - trace.start

        try:
            await self.app(scope, counted_receive, counted_send)
        except BaseException as exc:
            error = type(exc).__name__
            raise
        finally:
            wall = time.perf_counter_ns() - trace.start
            process_cpu = time.process_time_ns() - process_start
            _current.reset(token)
            with _active_lock:
                _active -= 1
            with trace.lock:
                trace.closed = True
                spans = list(trace.spans)
                operations = [{"repository": k[0], "collection": k[1], "op": k[2],
                               "cache": k[3], "count": v} for k, v in trace.operations.items()]
                dropped_spans = trace.dropped_spans
                dropped_operations = trace.dropped_operations
                events = list(trace.events)
                dropped_events = trace.dropped_events
            payload = {
                "schema_version": 1, "trace_id": trace.id, "runtime": "vercel" if os.getenv("VERCEL") else "python",
                "started_at": trace.started_at, "route": _route(scope), "method": scope.get("method") if scope.get("method") in ("GET","POST","PUT","DELETE","PATCH","HEAD","OPTIONS") else "OTHER",
                "status": status, "error": error, "instance_id": _instance,
                "instance_sequence": sequence, "active_requests_at_start": concurrency,
                "deployment": os.getenv("VERCEL_GIT_COMMIT_SHA", "unknown"),
                "region": os.getenv("VERCEL_REGION", "unknown"),
                "wall_ns": wall, "response_start_ns": response_start, "response_end_ns": response_end,
                "process_cpu_ns": process_cpu, "rss_bytes": _rss_bytes(),
                "request_bytes_observed": request_bytes, "response_bytes": response_bytes,
                "measured_exclusive_cpu_ns": sum(s["exclusive_cpu_ns"] or 0 for s in spans),
                "spans": spans, "firestore_operations": operations,
                "dropped_spans": dropped_spans, "dropped_operations": dropped_operations,
                "events": events, "dropped_events": dropped_events,
            }
            # Emit a recoverable fallback if the bounded, acknowledged export fails.
            # No transport error may replace an application error or response.
            try:
                await asyncio.to_thread(deliver, [payload])
            except asyncio.CancelledError:
                fallback(payload)
                raise
            except Exception:
                fallback(payload)

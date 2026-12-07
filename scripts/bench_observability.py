"""Measure local profiling overhead (no network, no database, no production claims)."""
import argparse
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from observability import profiler


@profiler.profiled("benchmark.work")
def work():
    return sum(i*i for i in range(100))


def run(n, enabled):
    trace = profiler.Trace() if enabled else None
    token = profiler._current.set(trace)
    start = time.thread_time_ns()
    try:
        for _ in range(n):
            work()
    finally:
        profiler._current.reset(token)
    return (time.thread_time_ns()-start)/n, len(trace.spans) if trace else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calls", type=int, default=2000)
    args = parser.parse_args()
    if not 1 <= args.calls <= profiler.MAX_SPANS:
        parser.error("calls must be within the trace span cap")
    disabled = [run(args.calls, False)[0] for _ in range(7)]
    enabled = [run(args.calls, True)[0] for _ in range(7)]
    base, prof = statistics.median(disabled), statistics.median(enabled)
    print(f"Disabled {base/1000:.3f} us/call; enabled {prof/1000:.3f} us/call; overhead {(prof-base)/1000:.3f} us/call")
    print("Excludes middleware, network, serialization, database and logging costs.")


if __name__ == "__main__":
    main()

"""
Phase 1/5 Backend Performance Harness for Laterbox-MovieBox-API.

Measures:
1. Cold-start Python import time of `api:app` in a fresh subprocess.
2. ASGI endpoint response times and payload sizes (raw + gzipped) using realistic stubbed
   upstream payloads via FastAPI TestClient (for deterministic VM benchmarking).
3. Optional live HTTP timings (`--live-url https://laterbox-moviebox-api.vercel.app`) when
   a test credential header is supplied via env (`MOVIEBOX_API_KEY` or `LATERBOX_SHARE_KEY`).
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import statistics
import subprocess
import sys
import time
from typing import Any, Dict, List


def measure_cold_import_ms(repo_root: str, iterations: int = 3) -> Dict[str, Any]:
    samples: List[float] = []
    cmd = [
        sys.executable,
        "-c",
        "import time; t0=time.perf_counter(); import api; print((time.perf_counter()-t0)*1000.0)",
    ]
    for _ in range(iterations):
        out = subprocess.check_output(cmd, cwd=repo_root, text=True).strip()
        samples.append(float(out.splitlines()[-1]))
    return {
        "iterations": iterations,
        "median_ms": round(statistics.median(samples), 2),
        "min_ms": round(min(samples), 2),
        "max_ms": round(max(samples), 2),
    }


def _sample_upstream_home() -> Dict[str, Any]:
    subjects = []
    for idx in range(1, 13):
        subjects.append(
            {
                "subjectId": f"1000{idx}",
                "subjectType": 1 if idx % 2 else 2,
                "title": f"Sample Title {idx}",
                "detailPath": f"sample-title-{idx}",
                "description": "Long upstream description " * 6,
                "releaseDate": "2024-05-10",
                "duration": 6400,
                "imdbRatingValue": "7.8",
                "imdbRatingCount": 14200,
                "genre": "Action,Drama",
                "language": "English",
                "countryName": "United States",
                "imdbId": f"tt12345{idx:02d}",
                "hasResource": True,
                "cover": {
                    "url": f"https://cdn.example/cover_{idx}.jpg",
                    "width": 400,
                    "height": 600,
                    "blurHash": "LEHV6nWB2yk8pyo0adR*.7kCMdnj",
                    "avgHueLight": "#abcdef",
                    "avgHueDark": "#123456",
                    "gif": None,
                },
                "stills": {
                    "url": f"https://cdn.example/stills_{idx}.jpg",
                    "width": 1280,
                    "height": 720,
                    "blurHash": "LEHV6nWB2yk8pyo0adR*.7kCMdnj",
                    "avgHueLight": "#abcdef",
                },
                "ops": "{\"track\":\"upstream_bloat_payload\"}",
                "corner": "HD",
                "postTitle": f"Post {idx}",
                "subtitles": "en,es,fr",
                "resourceDetial": {"unused": True, "mirrors": ["a", "b", "c"]},
                "staffList": [{"name": "Unused Staff", "id": "99"}],
            }
        )
    return {
        "code": 0,
        "data": {
            "operatingList": [
                {
                    "type": "BANNER",
                    "title": "Featured",
                    "banner": {
                        "items": [
                            {
                                "id": "b1",
                                "subjectId": "10001",
                                "subjectType": 1,
                                "title": "Sample Title 1",
                                "image": {"url": "https://cdn.example/b1.jpg", "width": 1280, "height": 720, "blurHash": "LEHV6nWB2yk8"},
                                "subject": subjects[0],
                                "ops": "{\"banner_track\":\"bloat\"}",
                            }
                        ]
                    },
                },
                {"type": "SUBJECTS_MOVIE", "opId": "trending_now", "title": "Trending Now", "subjects": subjects[:6]},
                {"type": "SUBJECTS_TV", "opId": "popular_series", "title": "Popular Series", "subjects": subjects[6:]},
            ]
        },
    }


def _sample_detail_dict() -> Dict[str, Any]:
    return {
        "subject_id": "10001",
        "title": "Sample Title 1",
        "subject_type": 2,
        "type": "Series",
        "description": "A rich sample series synopsis " * 5,
        "release_date": "2024-05-10",
        "duration": 2880,
        "duration_sec": 2880,
        "imdb_rating": "8.4",
        "imdb_id": "tt1234501",
        "genre": "Action,Drama",
        "country": "United States",
        "language": "English",
        "cover": "https://cdn.example/cover_1.jpg",
        "cover_width": 400,
        "cover_height": 600,
        "cover_blur_hash": "LEHV6nWB2yk8pyo0adR*.7kCMdnj",
        "stills": {"url": "https://cdn.example/stills_1.jpg", "width": 1280, "height": 720, "blur_hash": "LEHV6nWB2yk8"},
        "detail_path": "sample-title-1",
        "trailer": {
            "url": "https://cdn.example/trailer_1.mp4",
            "duration_sec": 120,
            "width": 1280,
            "height": 720,
            "cover": "https://cdn.example/trailer_cover.jpg",
            "headers": {"User-Agent": "Mozilla/5.0", "Referer": "https://moviebox.ph/", "Origin": "https://moviebox.ph"},
            "videoAddress": {"url": "https://cdn.example/trailer_1.mp4", "duration": 120, "width": 1280, "height": 720},
        },
        "trailer_url": "https://cdn.example/trailer_1.mp4",
        "intro_start_ms": 0,
        "intro_end_ms": 45000,
        "recap_start_ms": None,
        "recap_end_ms": None,
        "dubs": [{"subject_id": "10001", "lang_name": "English", "language": "en"}],
        "stars": [
            {
                "staff_id": str(500 + i),
                "staff_type": 1,
                "name": f"Actor {i}",
                "character": f"Role {i}",
                "avatar_url": f"https://cdn.example/avatar_{i}.jpg",
                "detail_path": f"actor-{i}",
            }
            for i in range(15)
        ],
        "seasons": [{"season": 1, "episode_count": 10, "all_ep": list(range(1, 11)), "resolutions": [1080, 720, 480]}],
        "related": [
            {
                "subject_id": f"2000{i}",
                "title": f"Related {i}",
                "subject_type": 2,
                "type": "Series",
                "cover": f"https://cdn.example/rel_{i}.jpg",
                "cover_width": 400,
                "cover_height": 600,
                "stills": {"url": f"https://cdn.example/rel_stills_{i}.jpg", "width": 1280, "height": 720, "blur_hash": "LEHV6nWB2yk8"},
                "imdb_rating": "7.5",
                "release_date": "2023-01-01",
                "genre": "Drama",
                "country": "United States",
                "detail_path": f"related-{i}",
            }
            for i in range(12)
        ],
    }


def measure_asgi_endpoints(repo_root: str) -> Dict[str, Any]:
    sys.path.insert(0, repo_root)
    os.environ.setdefault("MOVIEBOX_API_KEY", "perf-harness-key")
    os.environ.setdefault("MOVIEBOX_ALLOW_LEGACY_API_KEY", "1")

    import api
    from fastapi.testclient import TestClient

    eng = api._get_engine()
    eng._home_cache = (time.monotonic() + 300.0, _sample_upstream_home())
    detail_payload = _sample_detail_dict()
    eng._detail_cache["10001"] = (time.monotonic() + 300.0, dict(detail_payload))
    eng._episodes_cache["10001"] = (time.monotonic() + 300.0, detail_payload["seasons"])

    client = TestClient(api.app)
    headers = {"X-API-Key": os.environ["MOVIEBOX_API_KEY"], "Accept-Encoding": "gzip"}
    targets = [
        ("GET", "/health"),
        ("GET", "/home"),
        ("GET", "/detail/10001"),
        ("GET", "/episodes/10001"),
    ]
    results: Dict[str, Any] = {}
    for method, path in targets:
        timings: List[float] = []
        raw_bytes = 0
        wire_bytes = 0
        content_encoding = "none"
        cache_control = ""
        for _ in range(10):
            t0 = time.perf_counter()
            resp = client.request(method, path, headers=headers)
            timings.append((time.perf_counter() - t0) * 1000.0)
            raw_bytes = len(resp.content)
            content_encoding = resp.headers.get("content-encoding", "none")
            cache_control = resp.headers.get("cache-control", "")
            content_length_hdr = resp.headers.get("content-length")
            if content_encoding == "gzip" and content_length_hdr and content_length_hdr.isdigit():
                wire_bytes = int(content_length_hdr)
            elif content_encoding == "gzip":
                wire_bytes = len(gzip.compress(resp.content))
            else:
                wire_bytes = raw_bytes
        results[path] = {
            "median_ms": round(statistics.median(timings), 3),
            "raw_payload_bytes": raw_bytes,
            "gzip_wire_bytes_est": wire_bytes,
            "content_encoding": content_encoding,
            "cache_control": cache_control,
        }
    return results


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo-root", default=os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    parser.add_argument("--import-runs", type=int, default=5)
    args = parser.parse_args()
    report = {
        "cold_import": measure_cold_import_ms(args.repo_root, iterations=args.import_runs),
        "asgi_endpoints": measure_asgi_endpoints(args.repo_root),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

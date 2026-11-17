# Laterbox MovieBox API

[![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=flat-square&logo=fastapi)](https://fastapi.tiangolo.com/)
[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![License](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)](./LICENSE)

Hardened FastAPI backend powering Laterbox Movies, adapted from [walterwhite-69/Moviebox-API](https://github.com/walterwhite-69/Moviebox-API) under the original [MIT License](./LICENSE).

> [!NOTE]
> Upstream access (`apig.inmoviebox.com` / `api3.aoneroom.com` / web CDNs) can be region- or datacenter-IP-restricted. Catalogue discovery endpoints (`/home`, `/movies`, `/tv-series`, `/search/suggest`) typically respond from `h5-api.aoneroom.com`, whereas mobile token bootstrapping (`/search`, `/detail/{id}`, `/episodes/{id}`, `/api/stream/{id}`) may require configuring `MOVIEBOX_PROXY_URL` with an eligible residential/regional egress proxy.

---

## Key Additions Over Upstream

- **Security & Access Control (`security.py`)**:
  - Optional API key enforcement via `MOVIEBOX_API_KEY` (`X-API-Key` or `Authorization: Bearer <token>`), plus fail-closed `MOVIEBOX_REQUIRE_AUTH=1` (returns `503` if key is missing).
  - `/health` remains public (`{"status": "ok"}`) without leaking configuration or proxy details.
  - `/diagnostics/egress` is disabled by default (`404`) and requires both `MOVIEBOX_ENABLE_DIAGNOSTICS=1` and `MOVIEBOX_ADMIN_TOKEN` (or `MOVIEBOX_API_KEY`).
  - `subject_id` validation (`^[A-Za-z0-9_-]{1,64}$`), configurable CORS (`MOVIEBOX_CORS_ORIGINS`), `X-Content-Type-Options: nosniff`, and optional `MOVIEBOX_DISABLE_DOCS=1`.
- **Optional Outbound Proxy (`proxy_config.py`)**:
  - Routes **only** upstream MovieBox requests through `MOVIEBOX_PROXY_URL` (`http`, `https`, `socks4`, `socks5`, `socks5h`) without ever logging or returning credentials.
  - `requirements.txt` includes `httpx[socks]` (`socksio`) so SOCKS proxies also work if `curl_cffi` falls back to `httpx`.
- **Serverless & Container Readiness (`api.py`, `main.py`, `vercel.json`, `railway.json`)**:
  - Thread-local upstream HTTP sessions + lock-guarded token bootstrapping so concurrent FastAPI worker threads stay safe without assuming persistent cross-invocation state.
  - Configurable upstream/web-domain timeout budgets (`MOVIEBOX_UPSTREAM_TIMEOUT`, `MOVIEBOX_WEB_DOMAIN_TIMEOUT`, `MOVIEBOX_WEB_STREAM_BUDGET_SEC`) to avoid exhausting serverless execution limits across fallback web domains.

---

## Environment Variables

Copy `.env.example` to `.env` for local runs (never commit `.env`):

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `MOVIEBOX_API_KEY` | unset | Client API key expected in `X-API-Key` or `Authorization: Bearer ...` |
| `MOVIEBOX_REQUIRE_AUTH` | `0` | Set `1` to fail closed (`503`) if `MOVIEBOX_API_KEY` is unset |
| `MOVIEBOX_ENABLE_DIAGNOSTICS` | `0` | Set `1` to enable `/diagnostics/egress` (otherwise `404`) |
| `MOVIEBOX_ADMIN_TOKEN` | unset | Dedicated token for `/diagnostics/egress` (falls back to `MOVIEBOX_API_KEY`) |
| `MOVIEBOX_PROXY_URL` | unset | Optional outbound proxy for MovieBox upstream calls (`http://`, `https://`, `socks5://`, `socks5h://`) |
| `MOVIEBOX_DISABLE_DOCS` | `0` | Set `1` to disable `/docs`, `/redoc`, and `/openapi.json` |
| `MOVIEBOX_CORS_ORIGINS` | `*` | Comma-separated allowed CORS origins |
| `MOVIEBOX_UPSTREAM_TIMEOUT` | `20` | Upstream HTTP request timeout in seconds (`3..45`) |
| `MOVIEBOX_WEB_DOMAIN_TIMEOUT` | `5` | Per-domain timeout in seconds when probing fallback web stream hosts (`1..15`) |
| `MOVIEBOX_WEB_STREAM_BUDGET_SEC` | `16` | Total wall-clock budget in seconds for probing `WEB_DOMAINS` in `/api/stream/{id}` (`2..45`) |

---

## Local Setup & Testing

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

Run the unit test suite:

```bash
pip install pytest
pytest -v
```

---

## Deployment Option 1: Vercel (Python Runtime)

`vercel.json` is preconfigured for Vercel's native FastAPI Python runtime:

- **Entrypoint**: [`main.py`](./main.py) (exports FastAPI `app` from [`api.py`](./api.py))
- **Function config**: `regions: ["sin1"]` (Singapore), `maxDuration: 60` on `main.py`
- **Bundle exclusions**: [`.vercelignore`](./.vercelignore) excludes `.venv/`, `tests/`, `.env*`, `.git/`, and Railway files

### Setup Steps

1. Import the private `Laterbox-MovieBox-API` repository in Vercel (leave Framework Preset / Root Directory as repo root).
2. Configure **Environment Variables** in Project Settings -> Environment Variables:
   - `MOVIEBOX_REQUIRE_AUTH=1`
   - `MOVIEBOX_API_KEY=<generate-strong-secret>`
   - `MOVIEBOX_DISABLE_DOCS=1` (recommended in production)
   - `MOVIEBOX_PROXY_URL=<optional-proxy-url>` (if upstream blocks Vercel AWS egress IPs)
3. Deploy and test endpoints independently (see **Verification Commands** below) before updating Laterbox.

### Vercel-Specific Limitations to Know

- **Single vs Multi-Region**: `"regions": ["sin1"]` uses 1 region, which works on both Hobby and Pro plans. Multi-region function deployment requires Vercel Pro or Enterprise.
- **Execution Duration**: `vercel.json` sets `maxDuration: 60`. Fluid Compute supports up to `300s` on Hobby and `800s` on Pro; legacy serverless configurations without Fluid Compute enforce tighter caps.
- **Stateless Cold Starts**: `MovieBoxEngine` caches `bearer_token` and `device_id` only in-memory inside warm instances. Cold starts re-bootstrap fresh sessions automatically, adding one extra upstream round-trip on first authenticated call (`apig.inmoviebox.com`).
- **Egress IP Reputation**: Vercel Functions run on shared AWS Lambda egress IPs (`sin1` / AWS `ap-southeast-1`), which upstream CDNs may block or challenge unless `MOVIEBOX_PROXY_URL` is configured.
- **`curl_cffi` Native Dependency & Fallback**: `curl_cffi` bundles a ~41 MB C extension (`_wrapper.abi3.so` linking `libc`/`libpthread`, comfortably inside Vercel's 500 MB Python bundle limit). If `curl_cffi` fails to load or initialize on a serverless host, `api.py` automatically falls back to `httpx[socks]`, which preserves HTTP/HTTPS/SOCKS proxy routing but does **not** perform Chrome TLS/JA3 fingerprint impersonation.

---

## Deployment Option 2: Railway (Alternative)

Railway configurations are preserved intact in [`railway.json`](./railway.json) and [`Procfile`](./Procfile):

- **Builder**: `RAILPACK`
- **Start Command**: `uvicorn main:app --host 0.0.0.0 --port $PORT`
- **Health Check**: `GET /health` (`healthcheckTimeout: 30`)
- **Restart Policy**: `ON_FAILURE` (max 3 retries)

### Setup Steps

1. Create a new Railway service connected to `Laterbox-MovieBox-API`.
2. Verify Start Command is `uvicorn main:app --host 0.0.0.0 --port $PORT` and Healthcheck Path is `/health`.
3. Add the same environment variables (`MOVIEBOX_REQUIRE_AUTH=1`, `MOVIEBOX_API_KEY`, optional `MOVIEBOX_PROXY_URL`, etc.) under Service Variables.
4. Generate a public domain and run the verification commands below.

---

## Independent Verification Commands

Replace `https://your-deployment.example` and `$MOVIEBOX_API_KEY` with your deployed host and key:

```bash
# 1. Public health check (no auth required, should return {"status":"ok"})
curl -i https://your-deployment.example/health

# 2. Confirm diagnostics is disabled by default (should return 404)
curl -i https://your-deployment.example/diagnostics/egress

# 3. Confirm auth is enforced when MOVIEBOX_API_KEY is set (should return 401)
curl -i https://your-deployment.example/movies

# 4. Authenticated catalogue & home feed
curl -sS -H "X-API-Key: $MOVIEBOX_API_KEY" https://your-deployment.example/home | head -c 500
curl -sS -H "X-API-Key: $MOVIEBOX_API_KEY" "https://your-deployment.example/movies?page=1"
curl -sS -H "X-API-Key: $MOVIEBOX_API_KEY" "https://your-deployment.example/tv-series?page=1"

# 5. Authenticated search, detail, episodes, streams, and captions
curl -sS -H "X-API-Key: $MOVIEBOX_API_KEY" "https://your-deployment.example/search?q=Avatar"
curl -sS -H "X-API-Key: $MOVIEBOX_API_KEY" https://your-deployment.example/detail/8906247916759695608
curl -sS -H "X-API-Key: $MOVIEBOX_API_KEY" https://your-deployment.example/episodes/6207982430134357800
curl -sS -H "X-API-Key: $MOVIEBOX_API_KEY" "https://your-deployment.example/api/stream/8906247916759695608"
curl -sS -H "X-API-Key: $MOVIEBOX_API_KEY" "https://your-deployment.example/api/stream/8906247916759695608/captions"
```

---

## Connecting Laterbox Android App

Do **not** embed `MOVIEBOX_API_KEY` inside the Android APK. Configure the deployed URL and optional key dynamically in Laterbox under **Movies -> Data Sources** at runtime.

---

## Endpoints Summary

| Endpoint | Method | Auth | Description |
| :--- | :--- | :--- | :--- |
| `/health` | `GET` | Public | Liveness check (`{"status": "ok"}`) |
| `/` | `GET` | API key | Embedded HTML test dashboard |
| `/home` | `GET` | API key | Featured banners, hot sections, discovery feeds |
| `/movies` | `GET` | API key | Paginated movie catalogue |
| `/tv-series` | `GET` | API key | Paginated TV series catalogue |
| `/search` | `GET` | API key | Movie & series keyword search |
| `/search/suggest` | `GET` | API key | Search autocomplete suggestions |
| `/detail/{subject_id}` | `GET` | API key | Metadata, cover, genres, and dubs |
| `/episodes/{subject_id}` | `GET` | API key | Season & episode breakdown |
| `/api/stream/{subject_id}` | `GET` | API key | MP4 & DASH playback sources (`se`, `ep`, `detail_path`) |
| `/api/stream/{subject_id}/captions` | `GET` | API key | Subtitle tracks (`se`, `ep`, `stream_id`) |
| `/diagnostics/egress` | `GET` | Disabled by default (`404`) | Redacted proxy/client/egress status when `MOVIEBOX_ENABLE_DIAGNOSTICS=1` |

---

## License & Attribution

- Upstream project: [walterwhite-69/Moviebox-API](https://github.com/walterwhite-69/Moviebox-API)
- License: MIT License (`Copyright (c) 2026 Walter`). See [`LICENSE`](./LICENSE).

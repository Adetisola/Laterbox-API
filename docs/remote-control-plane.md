# Laterbox Remote Control Plane (Backend)

## Architecture Overview

- **Storage**: Google Cloud Firestore on Firebase project `gen-lang-client-0860665988` (server-side only via `firebase-admin`).
- **Firestore Collections** (prefixed by `LATERBOX_FIRESTORE_COLLECTION_PREFIX`, default `laterbox_remote_config`):
  - `<prefix>/published`: Authoritative published `ConfigPayload` snapshot, revision, and ETag.
  - `<prefix>/draft`: Mutable administrator working draft.
  - `<prefix>_revisions/<revision>`: Immutable historical configuration snapshots.
  - `<prefix>_audit/<eventId>`: Append-only audit events (`save_draft`, `publish`, `rollback`).
- **Firestore Security Rules** (`firestore.rules`): Denies all client SDK reads/writes; only Firebase Admin service accounts can read/write configuration documents.

## API Surface

### Public Android Endpoints (Protected by `X-Firebase-AppCheck`)
- `GET /config/v1/published?versionCode=&versionName=&capabilities=&refresh=`
  - Supports `If-None-Match` (`304 Not Modified`), short-TTL single-flight memory cache, and stale fallback if Firestore is temporarily unreachable.
- `GET /config/v1/capabilities`
  - Returns allowlisted feature keys, UI component types, rail IDs, and destinations.

### Administrator Control Centre Endpoints (`X-Firebase-Session` or `Authorization: Bearer <ID Token>`)
Every admin endpoint verifies a Firebase ID token or session cookie with `check_revoked=True` and custom claim `admin == true`.
- `POST /config/v1/admin/session` & `POST /config/v1/admin/session/revoke`
- `GET /config/v1/admin/me`, `/overview`, `/capabilities`, `/published`, `/draft`
- `PUT /config/v1/admin/draft`, `POST /config/v1/admin/draft/validate`
- `POST /config/v1/admin/publish` (transactional optimistic-lock publish)
- `GET /config/v1/admin/revisions`, `/revisions/{revision}`
- `POST /config/v1/admin/rollback` (atomic revision restoration)
- `GET /config/v1/admin/audit`

## Provisioning Administrators

Use a Firebase service account with **Firebase Authentication Admin** and **Cloud Datastore/Firestore User** permissions:

```bash
FIREBASE_SERVICE_ACCOUNT_JSON=/path/to/service-account.json \
  python3 scripts/provision_admin.py --email admin@example.com --grant
```

## Required Vercel Environment Variables (`Laterbox-MovieBox-API`)

Set **either**:
- `FIREBASE_SERVICE_ACCOUNT_JSON` (raw or base64 service account JSON), **or**
- `FIREBASE_PROJECT_ID`, `FIREBASE_CLIENT_EMAIL`, `FIREBASE_PRIVATE_KEY`

If your Firebase project uses a named Firestore database instead of `(default)` (for example, `ai-studio-97c6d26f-0c18-4b05-a3c8-5b44b0cc8827`), also set:
- `LATERBOX_FIRESTORE_DATABASE_ID=<database-name>`

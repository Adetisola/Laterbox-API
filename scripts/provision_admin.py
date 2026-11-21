#!/usr/bin/env python3
"""
Server-side administrator provisioning CLI for Laterbox Control Centre.
Grants or revokes the `admin: true` custom claim on an existing Firebase Auth
account in project gen-lang-client-0860665988. Never writes secrets to code.
"""

from __future__ import annotations

import argparse
import os
import sys

# Ensure repo root is importable when invoked as scripts/provision_admin.py
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from firebase_admin import auth as fb_auth
from config.auth import get_firebase_app


def main() -> int:
    parser = argparse.ArgumentParser(description="Provision or revoke Laterbox Control Centre admin claims")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--email", help="Firebase Auth user email address")
    group.add_argument("--uid", help="Firebase Auth user UID")
    parser.add_argument(
        "--revoke",
        action="store_true",
        help="Revoke admin claim and invalidate active refresh tokens instead of granting",
    )
    args = parser.parse_args()

    app = get_firebase_app()
    user = fb_auth.get_user_by_email(args.email, app=app) if args.email else fb_auth.get_user(args.uid, app=app)

    existing_claims = dict(user.custom_claims or {})
    if args.revoke:
        existing_claims.pop("admin", None)
        fb_auth.set_custom_user_claims(user.uid, existing_claims, app=app)
        fb_auth.revoke_refresh_tokens(user.uid, app=app)
        print(f"Revoked admin claim and active sessions for uid={user.uid} email={user.email}")
    else:
        existing_claims["admin"] = True
        fb_auth.set_custom_user_claims(user.uid, existing_claims, app=app)
        print(f"Granted admin=true custom claim for uid={user.uid} email={user.email}")
        print("User must sign out and sign back in (or refresh token) to receive the updated claim.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

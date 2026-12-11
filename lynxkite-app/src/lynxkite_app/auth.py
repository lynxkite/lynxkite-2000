"""User authentication and permission checking using OpenID Connect.

Auth is on when LYNXKITE_AUTH_ISSUER and LYNXKITE_AUTH_AUDIENCE are set. Audience is the SPA client id.
The browser sends the ID token. Who may log in is configured in the identity provider. This module only verifies JWTs.
"""

from functools import lru_cache
import os
import httpx
from jose import jwt
from jose.exceptions import JWTError
from fastapi import HTTPException, Request
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from . import acl

security = HTTPBearer(auto_error=False)
# Keycloak: https://<host>/realms/lynxkite, Auth0: https://dev-lynxkite.eu.auth0.com/
issuer = os.environ.get("LYNXKITE_AUTH_ISSUER")
# Keycloak: lynxkite-web, Auth0: the SPA application's client id.
audience = os.environ.get("LYNXKITE_AUTH_AUDIENCE")


class OIDCProvider:
    def __init__(self, issuer: str, audience: str):
        self.audience = audience
        # Strip trailing slash: Auth0 issuers end in "/", Keycloak issuers do not.
        discovery = f"{issuer.rstrip('/')}/.well-known/openid-configuration"
        self.config = httpx.get(discovery).json()
        self.issuer = self.config.get("issuer") or issuer
        self.jwks = httpx.get(self.config["jwks_uri"]).json()

    def verify(self, token: str) -> dict:
        payload = jwt.decode(
            token,
            self.jwks,
            issuer=self.issuer,
            algorithms=["RS256"],
            # We receive the ID token alone. Keycloak's ID tokens carry at_hash, which python-jose
            # can only check against the access token. at_hash matters only for implicit/hybrid flows.
            options={"verify_aud": False, "verify_at_hash": False},
        )
        value = payload.get("aud")
        if value == self.audience:
            return payload
        if isinstance(value, list) and self.audience in value:
            return payload
        if payload.get("azp") == self.audience:
            return payload
        raise JWTError("Invalid audience")


@lru_cache
def get_provider():
    assert issuer is not None and audience is not None, "Authentication is not configured"
    return OIDCProvider(issuer, audience)


def is_auth_enabled() -> bool:
    return bool(issuer and audience)


async def get_current_user(request: Request) -> acl.User:
    if not is_auth_enabled():
        return {"sub": "user", "email": ""}
    credentials: HTTPAuthorizationCredentials | None = await security(request)
    if credentials is None:
        return {}
    try:
        return get_provider().verify(credentials.credentials)
    except JWTError:
        raise HTTPException(
            status_code=401,
            headers={"WWW-Authenticate": "Bearer"},
        )


def user_label_for(user: acl.User) -> str | None:
    """Display name of a user. None when auth is off.

    Keycloak and Auth0 both send "name" and "email" for the "profile email" scopes,
    but Keycloak omits "name" when the user has no first or last name.
    """
    if not is_auth_enabled():
        return None
    return str(user.get("name") or user.get("email") or "Unknown")


async def check_permission(
    request: Request, action: acl.Action, requested_path: str | None = None
) -> acl.User:
    """Raises 403 unless the user may perform the action. Returns the user."""
    user = await get_current_user(request)
    if is_auth_enabled() and not acl.has_permission(user, action, requested_path):
        raise HTTPException(status_code=403, detail="Forbidden")
    return user


async def effective_permissions(request: Request, path: str | None = None) -> dict[str, bool]:
    if not is_auth_enabled():
        return {"read": True, "write": True}
    user = await get_current_user(request)
    return acl.effective_permissions(user, path)

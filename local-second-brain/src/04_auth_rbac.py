import os
import json
import time
import secrets
from pathlib import Path
import jwt
import pyotp

BASE_DIR = Path(__file__).resolve().parent.parent
SECRETS_PATH = BASE_DIR / "data" / ".secrets.json"  # inside data/, which is git-ignored

JWT_ALGORITHM = "HS256"

# How long a login (standard or vault_admin) lasts before it must be renewed. Default 1 hour.
SESSION_TTL_SECONDS = int(os.environ.get("LAGGY_SESSION_TTL_SECONDS", "3600"))


def _load_secrets() -> tuple[str, str]:
    """
    Secrets are never hardcoded. Resolution order for each one:
      1. Environment variable  (LAGGY_JWT_SECRET / LAGGY_TOTP_SECRET)
      2. data/.secrets.json    (auto-generated on first run, local to this machine, git-ignored)
    """
    stored = {}
    if SECRETS_PATH.exists():
        try:
            stored = json.loads(SECRETS_PATH.read_text(encoding="utf-8"))
        except Exception:
            stored = {}

    jwt_secret = os.environ.get("LAGGY_JWT_SECRET") or stored.get("jwt_secret")
    totp_secret = os.environ.get("LAGGY_TOTP_SECRET") or stored.get("totp_secret")

    generated_totp = False
    changed = False
    if not jwt_secret:
        jwt_secret = secrets.token_urlsafe(48)
        stored["jwt_secret"] = jwt_secret
        changed = True
    if not totp_secret:
        totp_secret = pyotp.random_base32()
        stored["totp_secret"] = totp_secret
        changed = generated_totp = True

    if changed:
        SECRETS_PATH.parent.mkdir(parents=True, exist_ok=True)
        SECRETS_PATH.write_text(json.dumps(stored, indent=2), encoding="utf-8")
        try:
            os.chmod(SECRETS_PATH, 0o600)
        except OSError:
            pass
        print(f"[auth] Generated new local secrets -> {SECRETS_PATH}")
        if generated_totp:
            print("[auth] Add this to your authenticator app (Google Authenticator / Authy / Bitwarden) to unlock the vault:")
            print(f"[auth]   TOTP secret : {totp_secret}")
            print(f"[auth]   Or run      : python src/04_auth_rbac.py   (prints the otpauth:// URI)")
    return jwt_secret, totp_secret


JWT_SECRET, TOTP_SECRET = _load_secrets()

# Role-Based Access Control (RBAC) Policy Matrix
RBAC_POLICIES = {
    "standard": {
        "allowed_clearances": ["standard"],
        "allowed_tools": ["search_knowledge_base", "manage_todo_tasks", "search_the_web"],
    },
    "vault_admin": {
        "allowed_clearances": ["standard", "vault"],
        "allowed_tools": [
            "search_knowledge_base",
            "manage_todo_tasks",
            "search_the_web",
            "save_file_to_disk",
            "learn_new_skill",
            "read_skill_details",
            # execute_terminal_command is left out on purpose: it runs shell commands without confirmation.
        ],
    },
}


def get_current_totp_code() -> str:
    """Current 6-digit code. Used only by local tests / the opt-in debug unlock."""
    return pyotp.TOTP(TOTP_SECRET).now()


def get_provisioning_uri(account: str = "local-user", issuer: str = "Laggy") -> str:
    """otpauth:// URI you can turn into a QR code or paste into an authenticator app."""
    return pyotp.TOTP(TOTP_SECRET).provisioning_uri(name=account, issuer_name=issuer)


def create_session_token(username: str, totp_code: str = None, ttl_seconds: int = None) -> str:
    """
    Issues a signed JWT token.
    - Default login gets 'standard' role.
    - Providing a valid 6-digit TOTP code elevates the token to 'vault_admin' for SESSION_TTL_SECONDS (default 1 hour).
    
    """
    role = "standard"
    if totp_code:
        totp = pyotp.TOTP(TOTP_SECRET)
        if totp.verify(totp_code, valid_window=1):
            role = "vault_admin"
        else:
            raise PermissionError("Invalid 6-digit TOTP code. Vault elevation denied.")

    payload = {
        "sub": username,
        "role": role,
        "iat": int(time.time()),
        "exp": int(time.time()) + (ttl_seconds or SESSION_TTL_SECONDS),
    }
    return jwt.encode(payload, JWT_SECRET, algorithm=JWT_ALGORITHM)


def verify_token_and_permissions(token: str, required_tool: str = None) -> dict:
    """
    Decodes the JWT token, verifies it hasn't expired, and checks if the user's
    role is allowed to execute the requested MCP tool.
    """
    try:
        decoded = jwt.decode(token, JWT_SECRET, algorithms=[JWT_ALGORITHM])
    except jwt.ExpiredSignatureError:
        raise PermissionError("Session token expired. Please re-authenticate.")
    except jwt.InvalidTokenError:
        raise PermissionError("Invalid authentication token.")

    role = decoded.get("role", "standard")
    policy = RBAC_POLICIES.get(role, RBAC_POLICIES["standard"])

    if required_tool and required_tool not in policy["allowed_tools"]:
        raise PermissionError(
            f"RBAC BLOCKED: Role '{role}' is not authorized to call tool '{required_tool}'. "
            f"Requires 'vault_admin' elevation."
        )

    return {
        "username": decoded["sub"],
        "role": role,
        "allowed_clearances": policy["allowed_clearances"],
        "allowed_tools": policy["allowed_tools"],
    }


if __name__ == "__main__":
    # `python src/04_auth_rbac.py` -> show how to enrol your authenticator app
    print("TOTP secret      :", TOTP_SECRET)
    print("Authenticator URI:", get_provisioning_uri())

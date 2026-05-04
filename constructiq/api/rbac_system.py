"""
constructiq/api/rbac_system.py
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Role-Based Access Control + JWT Authentication for ConstructIQ.

Roles (in descending privilege)
  Admin          → full system control
  ProjectManager → CRUD + audit log access
  Engineer       → upload / view / edit / download
  Viewer         → view + download only

JWT design
  • Access token  – short-lived (default 8 h), signed HS256
  • Refresh token – longer-lived (default 7 d), separate type claim
  • No token blacklist: short TTL + role check on every request keeps
    the system stateless while remaining secure for most threat models.
    Use Redis-backed blacklist for stricter requirements.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Callable, List, Optional, Set

from fastapi import Depends, HTTPException, Request, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import ExpiredSignatureError, JWTError, jwt
from passlib.context import CryptContext
from sqlalchemy.orm import Session

from constructiq.core.logger import get_logger
from constructiq.core.models import ActionEnum, AuditLog, RoleEnum, User, get_db
from constructiq.core.settings import get_settings

logger   = get_logger("api.rbac")
settings = get_settings()

# ── Password context ──────────────────────────────────────────────────────────
_pwd = CryptContext(schemes=["bcrypt"], deprecated="auto")

# ── JWT constants ─────────────────────────────────────────────────────────────
_ALGO      = settings.jwt.get("algorithm", "HS256")
_ACCESS_M  = int(settings.jwt.get("access_token_expire_minutes", 480))
_REFRESH_D = int(settings.jwt.get("refresh_token_expire_days", 7))


# ═══════════════════════════════════════════════════════════════════════════
# Password helpers
# ═══════════════════════════════════════════════════════════════════════════

def hash_password(plain: str) -> str:
    return _pwd.hash(plain)


def verify_password(plain: str, hashed: str) -> bool:
    return _pwd.verify(plain, hashed)


# ═══════════════════════════════════════════════════════════════════════════
# Token creation & decoding
# ═══════════════════════════════════════════════════════════════════════════

def create_access_token(user_id: int, username: str, role: str) -> str:
    payload = {
        "sub":      str(user_id),
        "username": username,
        "role":     role,
        "type":     "access",
        "iat":      datetime.utcnow(),
        "exp":      datetime.utcnow() + timedelta(minutes=_ACCESS_M),
    }
    return jwt.encode(payload, settings.secret_key, algorithm=_ALGO)


def create_refresh_token(user_id: int) -> str:
    payload = {
        "sub":  str(user_id),
        "type": "refresh",
        "iat":  datetime.utcnow(),
        "exp":  datetime.utcnow() + timedelta(days=_REFRESH_D),
    }
    return jwt.encode(payload, settings.secret_key, algorithm=_ALGO)


def decode_token(token: str) -> dict:
    """Decode and validate a JWT; raise 401 HTTPException on failure."""
    try:
        return jwt.decode(token, settings.secret_key, algorithms=[_ALGO])
    except ExpiredSignatureError:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token has expired – please log in again",
            headers={"WWW-Authenticate": "Bearer"},
        )
    except JWTError as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail=f"Invalid token: {exc}",
            headers={"WWW-Authenticate": "Bearer"},
        )


# ═══════════════════════════════════════════════════════════════════════════
# Permission matrix
# ═══════════════════════════════════════════════════════════════════════════

_PERMISSIONS: dict[str, Set[str]] = {
    role: set(perms)
    for role, perms in settings.role_permissions.items()
}


def has_permission(role: str, permission: str) -> bool:
    return permission in _PERMISSIONS.get(role, set())


# ═══════════════════════════════════════════════════════════════════════════
# FastAPI security scheme
# ═══════════════════════════════════════════════════════════════════════════

_bearer = HTTPBearer(auto_error=True)


def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(_bearer),
    db: Session = Depends(get_db),
) -> User:
    """FastAPI dependency: decode JWT → load user from DB."""
    payload = decode_token(credentials.credentials)

    if payload.get("type") != "access":
        raise HTTPException(status_code=401, detail="Must be an access token")

    uid  = int(payload["sub"])
    user = db.query(User).filter_by(id=uid, is_active=True).first()
    if not user:
        raise HTTPException(status_code=401, detail="User not found or inactive")
    return user


def require_permission(permission: str) -> Callable:
    """
    FastAPI dependency factory that enforces a single permission.

    Usage
    -----
        @router.delete("/files/{fid}")
        def delete_file(
            fid: int,
            current_user: User = Depends(require_permission("delete")),
        ): ...
    """
    def _dep(current_user: User = Depends(get_current_user)) -> User:
        if not has_permission(current_user.role.value, permission):
            logger.warning(
                "Permission denied: user=%s role=%s perm=%s",
                current_user.username, current_user.role, permission,
            )
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail=f"Role '{current_user.role.value}' cannot perform '{permission}'",
            )
        return current_user
    return _dep


def require_role(role: RoleEnum) -> Callable:
    """Dependency that enforces an exact role (Admin, etc.)."""
    def _dep(current_user: User = Depends(get_current_user)) -> User:
        if current_user.role != role:
            raise HTTPException(
                status_code=403,
                detail=f"Requires role '{role.value}'",
            )
        return current_user
    return _dep


# ═══════════════════════════════════════════════════════════════════════════
# Token refresh helper
# ═══════════════════════════════════════════════════════════════════════════

def exchange_refresh_token(refresh_token: str, db: Session) -> str:
    payload = decode_token(refresh_token)
    if payload.get("type") != "refresh":
        raise HTTPException(status_code=401, detail="Must be a refresh token")
    uid  = int(payload["sub"])
    user = db.query(User).filter_by(id=uid, is_active=True).first()
    if not user:
        raise HTTPException(status_code=401, detail="User not found or inactive")
    return create_access_token(user.id, user.username, user.role.value)


# ═══════════════════════════════════════════════════════════════════════════
# User Service (CRUD + audit)
# ═══════════════════════════════════════════════════════════════════════════

class UserService:
    """Business logic for user management."""

    def __init__(self, db: Session) -> None:
        self._db = db

    # ── Auth ───────────────────────────────────────────────────────────────

    def authenticate(self, username: str, plain_password: str) -> Optional[User]:
        user = self._db.query(User).filter_by(username=username, is_active=True).first()
        if not user or not verify_password(plain_password, user.hashed_password):
            return None
        user.last_login = datetime.utcnow()
        self._audit(user.id, None, ActionEnum.login, "Login successful")
        self._db.commit()
        return user

    # ── CRUD ───────────────────────────────────────────────────────────────

    def create(
        self,
        username:     str,
        email:        str,
        full_name:    str,
        password:     str,
        role:         RoleEnum      = RoleEnum.Viewer,
        department:   Optional[str] = None,
        created_by:   Optional[int] = None,
    ) -> User:
        if self._db.query(User).filter_by(username=username).first():
            raise ValueError(f"Username '{username}' already exists")
        if self._db.query(User).filter_by(email=email).first():
            raise ValueError(f"Email '{email}' already registered")

        user = User(
            username        = username,
            email           = email,
            full_name       = full_name,
            hashed_password = hash_password(password),
            role            = role,
            department      = department,
        )
        self._db.add(user)
        self._db.flush()
        self._audit(
            created_by or user.id, None, ActionEnum.user_created,
            f"User '{username}' created with role {role.value}",
        )
        self._db.commit()
        self._db.refresh(user)
        logger.info("User created: %s (%s)", username, role.value)
        return user

    def update_role(
        self,
        admin:         User,
        target_id:     int,
        new_role:      RoleEnum,
    ) -> User:
        if admin.role != RoleEnum.Admin:
            raise PermissionError("Only Admins can change roles")
        target = self._get(target_id)
        old    = target.role
        target.role = new_role
        self._audit(admin.id, None, ActionEnum.user_modified,
                    f"user_id={target_id} role: {old.value} → {new_role.value}")
        self._db.commit()
        self._db.refresh(target)
        return target

    def deactivate(self, admin: User, target_id: int) -> User:
        if admin.role != RoleEnum.Admin:
            raise PermissionError("Only Admins can deactivate users")
        target = self._get(target_id)
        target.is_active = False
        self._audit(admin.id, None, ActionEnum.user_modified,
                    f"user_id={target_id} deactivated")
        self._db.commit()
        self._db.refresh(target)
        return target

    def list_all(self) -> List[User]:
        return self._db.query(User).order_by(User.created_at.desc()).all()

    def get_audit_logs(
        self,
        limit:   int = 200,
        user_id: Optional[int] = None,
        action:  Optional[ActionEnum] = None,
    ) -> List[AuditLog]:
        q = self._db.query(AuditLog).order_by(AuditLog.created_at.desc())
        if user_id:
            q = q.filter_by(user_id=user_id)
        if action:
            q = q.filter_by(action=action)
        return q.limit(limit).all()

    # ── Helpers ────────────────────────────────────────────────────────────

    def _get(self, uid: int) -> User:
        u = self._db.query(User).filter_by(id=uid).first()
        if not u:
            raise ValueError(f"User id={uid} not found")
        return u

    def _audit(
        self,
        user_id:  Optional[int],
        file_id:  Optional[int],
        action:   ActionEnum,
        detail:   str,
    ) -> None:
        self._db.add(AuditLog(
            user_id=user_id, file_record_id=file_id,
            action=action, detail=detail,
        ))

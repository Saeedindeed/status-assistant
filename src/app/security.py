"""Identity check, session tokens, and the small text guards that keep personal data away from the model.

The rules:
1. An applicant proves who they are with their case reference + date of birth (verify_identity).
   This happens in code, before the agent runs: the date of birth is never put in a prompt.
2. A successful check returns a signed, short-lived session token that names exactly one case.
   Every tool call in that chat is limited to that case (see tools.py).
3. Text that came from documents or the FAQ is wrapped as untrusted data before the model sees it.
4. Dates and passport-like numbers typed by the applicant are masked before the message reaches the model.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import re
import time
from dataclasses import dataclass, field
from datetime import date

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from .db import Applicant, Case

CASE_REF = re.compile(r"\bEV-\d{4}\b", re.IGNORECASE)


class InvalidToken(Exception):
    """The session token is missing, forged, malformed or expired."""


async def verify_identity(session: AsyncSession, case_ref: str, date_of_birth: date) -> bool:
    """True only if the case exists and belongs to an applicant with this date of birth.

    The caller gets the same answer for "no such case" and "wrong date of birth", so the endpoint cannot be used
    to find out which case references exist.
    """
    query = select(Applicant.date_of_birth).join(Case, Case.applicant_id == Applicant.id)
    row = await session.execute(query.where(Case.ref == case_ref.upper()))
    stored = row.scalar_one_or_none()
    if stored is None:
        return False
    return hmac.compare_digest(stored.isoformat(), date_of_birth.isoformat())


@dataclass
class FailedAttempts:
    """Counts wrong verifications per case reference and locks the case after too many.

    Kept in memory: enough for one server. With several servers this would move to Redis or the database.
    """

    limit: int
    lockout_s: int
    _failures: dict[str, list[float]] = field(default_factory=dict)

    def is_locked(self, case_ref: str, now: float | None = None) -> bool:
        now = time.time() if now is None else now
        recent = [t for t in self._failures.get(case_ref.upper(), []) if now - t < self.lockout_s]
        self._failures[case_ref.upper()] = recent
        return len(recent) >= self.limit

    def record_failure(self, case_ref: str, now: float | None = None) -> None:
        self._failures.setdefault(case_ref.upper(), []).append(time.time() if now is None else now)

    def reset(self, case_ref: str) -> None:
        self._failures.pop(case_ref.upper(), None)


def _sign(payload: bytes, secret: str) -> str:
    digest = hmac.new(secret.encode(), payload, hashlib.sha256).digest()
    return base64.urlsafe_b64encode(digest).decode().rstrip("=")


def issue_token(case_ref: str, secret: str, ttl_s: int, now: float | None = None) -> str:
    """A token like `<payload>.<signature>`; the payload is `case_ref|expiry` in base64.

    The payload is readable but cannot be changed: changing it breaks the HMAC signature, and only the server
    knows the secret.
    """
    expires = int((time.time() if now is None else now) + ttl_s)
    payload = f"{case_ref.upper()}|{expires}".encode()
    return base64.urlsafe_b64encode(payload).decode().rstrip("=") + "." + _sign(payload, secret)


def read_token(token: str, secret: str, now: float | None = None) -> str:
    """The case reference inside a valid token. Raises InvalidToken otherwise."""
    try:
        encoded, signature = token.split(".")
        payload = base64.urlsafe_b64decode(encoded + "=" * (-len(encoded) % 4))
        case_ref, expires = payload.decode().split("|")
        expires_at = int(expires)
    except (ValueError, UnicodeDecodeError) as exc:
        raise InvalidToken("malformed token") from exc
    if not hmac.compare_digest(signature, _sign(payload, secret)):
        raise InvalidToken("bad signature")
    if (time.time() if now is None else now) >= expires_at:
        raise InvalidToken("expired")
    return case_ref


def wrap_untrusted(text: str) -> str:
    """Mark text as data. Angle brackets are removed so the text cannot close the wrapper and escape it."""
    cleaned = text.replace("<", "").replace(">", "")
    return f"<untrusted_data>{cleaned}</untrusted_data>"


_DATE = re.compile(r"\b\d{4}[-/.]\d{1,2}[-/.]\d{1,2}\b|\b\d{1,2}[-/.]\d{1,2}[-/.]\d{4}\b")
_PASSPORT = re.compile(r"\b[A-Z]{1,2}\d{6,8}\b", re.IGNORECASE)


def mask_personal_data(text: str) -> str:
    """Replace dates and passport-like numbers with placeholders. The model does not need them to help."""
    return _PASSPORT.sub("[passport number]", _DATE.sub("[date]", text))


def other_case_refs(text: str, own_ref: str) -> set[str]:
    """Case references in `text` that are not the session's own case."""
    return {m.upper() for m in CASE_REF.findall(text)} - {own_ref.upper()}

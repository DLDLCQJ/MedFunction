"""Validation shared by multipart prediction and JSON chat requests."""
from __future__ import annotations

import math
import re
from fastapi import HTTPException

SESSION_PATTERN = r"^[A-Za-z0-9_-]{16,128}$"


def validate_session_id(value: str) -> str:
    if not re.fullmatch(SESSION_PATTERN, value):
        raise HTTPException(422, "session_id must be a random 16–128 character identifier (letters, numbers, _ or -).")
    return value


def optional_number(value, name: str, *, integer=False, minimum=0.0, maximum=1000000.0):
    if value is None or str(value).strip() == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise HTTPException(422, f"{name} must be numeric.") from None
    if not math.isfinite(number) or not minimum <= number <= maximum or (integer and not number.is_integer()):
        raise HTTPException(422, f"{name} must be a finite {'integer' if integer else 'number'} between {minimum:g} and {maximum:g}.")
    return int(number) if integer else number

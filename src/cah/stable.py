"""Deterministic hashing; every random choice in cah derives from this (never Python's hash())."""

import hashlib


def stable_hash(*parts) -> int:
    s = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(s).digest()[:8], "big") % (2**31)

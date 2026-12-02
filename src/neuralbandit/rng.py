"""Stable named seed streams, independent of task scheduling and Python hash randomization."""

import hashlib


def derive_seed(seed: int, name: str) -> int:
    payload = f"neuralbandit-v1:{seed}:{name}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "little")

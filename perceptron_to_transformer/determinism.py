"""perceptron_to_transformer.determinism - seed control + a report-only determinism sentinel.

Doctrine: SENSORS-NOT-ACTUATORS. The sentinel *observes* and *reports*; it
never mutates state or silently 'fixes' a mismatch. The caller (a test, a gate)
decides what to do with the report.
"""
from __future__ import annotations
import hashlib
import random
import numpy as np

SEED = 42

def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)

def _hash(obj) -> str:
    arr = np.ascontiguousarray(obj)
    return hashlib.sha256(arr.tobytes()).hexdigest()

def sentinel(fn, *args, **kwargs) -> dict:
    """Run `fn` twice under identical seeds; SHA-256 the outputs; compare."""
    seed_everything()
    a = fn(*args, **kwargs)
    seed_everything()
    b = fn(*args, **kwargs)
    parts_a = a if isinstance(a, tuple) else (a,)
    parts_b = b if isinstance(b, tuple) else (b,)
    ha = "-".join(_hash(p) for p in parts_a)
    hb = "-".join(_hash(p) for p in parts_b)
    return {"name": getattr(fn, "__name__", "fn"),
            "sha256": ha, "deterministic": ha == hb}

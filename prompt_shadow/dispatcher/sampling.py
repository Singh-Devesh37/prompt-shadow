from __future__ import annotations

import random


def should_sample(sample_rate: float) -> bool:
    """Return True if a job at this sample_rate should be dispatched.

    Stateless — each call is an independent coin flip. Thread-safe (random
    module uses per-thread state in CPython 3.9+).
    """
    if sample_rate >= 1.0:
        return True
    if sample_rate <= 0.0:
        return False
    return random.random() < sample_rate

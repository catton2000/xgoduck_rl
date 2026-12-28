"""Weights-only resume switch for the microduck runners.

Set ``XGODUCK_RESUME_WEIGHTS_ONLY=1`` to load only the actor/critic weights from
a resume checkpoint, leaving the optimizer state fresh (and keeping the
iteration counter so logs/checkpoints continue where the checkpoint left off).
"""

from __future__ import annotations

import os

WEIGHTS_ONLY_ENV = "XGODUCK_RESUME_WEIGHTS_ONLY"
_TRUTHY = ("1", "true", "yes", "on")


def resume_load_cfg(environ=None) -> dict | None:
    """``load_cfg`` for a weights-only resume, or None for the default."""
    env = os.environ if environ is None else environ
    raw = env.get(WEIGHTS_ONLY_ENV)
    if raw is None or str(raw).strip().lower() not in _TRUTHY:
        return None
    return {"actor": True, "critic": True, "optimizer": False, "iteration": True}

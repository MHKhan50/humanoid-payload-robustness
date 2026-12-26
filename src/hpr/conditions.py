"""Training conditions and the held-out evaluation grid."""
from __future__ import annotations

from .payload import Payload, PayloadRange

TRAIN = {
    "nominal": PayloadRange(),                                         # no payload ever seen in training
    "randomised": PayloadRange(mass_frac=(0.0, 0.15), lateral_offset=(-0.10, 0.10)),
    # v0.3: twice the range, to test whether a wider training range covers the heavy loads the first one missed
    "wide": PayloadRange(mass_frac=(0.0, 0.30), lateral_offset=(-0.20, 0.20)),
}

EVAL_MASS = (0.0, 0.05, 0.10, 0.15, 0.20, 0.30)
EVAL_OFFSET = (0.0, 0.10, 0.20)


def eval_grid() -> list[Payload]:
    return [Payload(m, o) for m in EVAL_MASS for o in EVAL_OFFSET if not (m == 0.0 and o > 0)]


def split(p: Payload) -> str:
    """'in range' if the (standard) randomised condition saw such payloads in training, else 'held out'."""
    return "in range" if TRAIN["randomised"].contains(p) else "held out"

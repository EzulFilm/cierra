"""Every op on the pixels that break colour code: black, white, one channel clipped, far over range, negative, tiny, and
a broken (NaN or infinite) pixel, which must stay the only broken one."""

import numpy as np
import pytest
from regression_cases import OP_CASES, H

from cierra.checker import load
from cierra.engine import render

Y, X = 30, 40
FINITE = {"black": [0, 0, 0], "white": [1, 1, 1], "red clipped": [1, 0.1, 0.05], "very bright": [500, 480, 400],
          "one huge channel": [1e4, 0, 0], "negative": [-0.2, 0.1, 0.3], "tiny": [1e-12, 0, 1e-9]}
BROKEN = {"nan": [np.nan, 0.2, 0.2], "infinite": [np.inf, 0.2, 0.2]}


def _render(name, pixel):
    lin = np.random.default_rng(0).uniform(0.02, 0.8, (3, 72, 96))
    prog, aux = load(H + OP_CASES[name] + "\ngraph a\n"), {}
    if "frames" in prog.requires:
        aux["frames"] = {-1: lin.copy(), 1: lin.copy()}
    if "depth" in prog.requires:
        aux["depth"] = np.full((72, 96), 2.0)
    if "segments" in prog.requires:
        aux["segments"] = np.zeros((72, 96), int)
    lin[:, Y, X] = pixel
    return render(prog, lin, aux=aux or None, px_scale=1.0)  # full-size radii on a small picture: blurs reach far


@pytest.mark.parametrize("name", sorted(OP_CASES))
def test_every_op_on_hard_pixels(name):
    for what, pixel in FINITE.items():
        assert np.isfinite(_render(name, pixel)).all(), what
    for what, pixel in BROKEN.items():
        bad = ~np.isfinite(_render(name, pixel)).all(0)
        assert bad[Y, X] and bad.sum() == 1, (what, int(bad.sum()))

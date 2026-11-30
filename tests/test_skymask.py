"""cierra.skymask is pinned by sha256: the sky rule and the check that measures it run the same bytes."""
import hashlib
from pathlib import Path

import numpy as np
import pytest

from cierra import skymask as S

PINNED = {"e83a33d89b714f2b16e3b9f27e32c10520ee643aa5d27446fc0df5e4917cd5f0",   # the original bytes
          "8bba6ea1d52f1134daa311415fe47495e0116ee98bf5e483ee1352bd79dc38b3"}   # the public copy (docstring only)


def test_skymask_is_the_pinned_module_byte_for_byte():
    assert hashlib.sha256(Path(S.__file__).read_bytes()).hexdigest() in PINNED


def test_skymask_refuses_a_missing_ev100_and_finds_a_plain_sky():
    a = np.full((100, 150, 3), 90, np.uint8)
    a[:30] = [110, 160, 225]                                              # a smooth blue sky touching the top
    with pytest.raises(ValueError):
        S.region(a, None)
    m, rec = S.region(a, 12.0)
    assert rec["eligible"] and m[:30].all() and not m[30:].any()
    m, rec = S.region(a, 6.0)
    assert not rec["eligible"] and "not day" in rec["why_not"]

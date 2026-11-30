"""cierra.replay: record then replay gives the same grade, samples are kept apart, a missing or mismatched reply
fails closed, and replay twice gives byte-identical programs."""
import json

import numpy as np
import pytest

from cierra import autograde as A
from cierra import replay as R


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(0)
    x = np.zeros((120, 160, 3))
    x[:40] = [0.25, 0.45, 0.9]
    x[40:] = [0.12, 0.2, 0.06]
    x[80:, 53:106] = [0.5, 0.25, 0.08]
    return x * (1 + 0.05 * rng.standard_normal((120, 160, 1)))


GOOD = {"name": "T", "about": "t", "exposure": 0.3, "contrast": 1.12, "shadow_lift": 0.02, "density": 0.01,
        "richness": 0.8, "objects": [{"hue": 340, "sat": 1.2, "shift": 6, "lum": 0}]}


class Fake:
    def __init__(self, texts, model="m", effort="medium"):
        self.texts, self.model, self.effort, self.calls = list(texts), model, effort, 0
        self.last_usage = {"model": model, "input_tokens": 10, "output_tokens": 5}

    def complete(self, system, user):
        self.calls += 1
        return self.texts.pop(0)


def test_record_then_replay_gives_the_same_grade(frame, tmp_path):
    rec = R.RecordingProvider(Fake([json.dumps(GOOD)]), tmp_path)
    a = A.generate(frame, driver=rec, style="v12")
    b = A.generate(frame, driver=R.ReplayProvider(tmp_path, "m", "medium"), style="v12")
    assert a["status"] == b["status"] == "graded" and a["master"] == b["master"]
    assert b["usage"]["replayed"] and b["usage"]["output_tokens"] == 0


def test_samples_are_kept_apart(frame, tmp_path):
    g2 = {**GOOD, "exposure": -0.2}
    rec = R.RecordingProvider(Fake([json.dumps(GOOD), json.dumps(g2)]), tmp_path)
    A.generate(frame, driver=rec, style="v12")
    A.generate(frame, driver=rec, style="v12")
    assert R.samples(tmp_path, rec.last_key) == [0, 1]
    m0 = A.generate(frame, driver=R.ReplayProvider(tmp_path, "m", "medium", 0), style="v12")["master"]
    m1 = A.generate(frame, driver=R.ReplayProvider(tmp_path, "m", "medium", 1), style="v12")["master"]
    assert m0 != m1


def test_missing_or_other_request_fails_closed(frame, tmp_path):
    R.RecordingProvider(Fake([json.dumps(GOOD)]), tmp_path).complete("sys", "user")
    with pytest.raises(LookupError):
        R.ReplayProvider(tmp_path, "m", "medium").complete("sys", "another user")
    with pytest.raises(LookupError):
        R.ReplayProvider(tmp_path, "m", "low").complete("sys", "user")      # effort is part of the key
    with pytest.raises(LookupError):
        R.ReplayProvider(tmp_path, "m", "medium", 1).complete("sys", "user")
    r = A.generate(frame, driver=R.ReplayProvider(tmp_path, "m", "medium"))
    assert r["status"] == "plain" and "LookupError" in r["reason"]           # never a silent model call


def test_replay_twice_is_byte_identical(frame, tmp_path):
    R.RecordingProvider(Fake([json.dumps(GOOD)]), tmp_path).complete(*_prompt(frame))
    rp = lambda: A.generate(frame, driver=R.ReplayProvider(tmp_path, "m", "medium"), style="v12")  # noqa: E731
    a, b = rp(), rp()
    assert a["status"] == b["status"] == "graded"                            # not two empty failures
    assert json.dumps(a["master"], sort_keys=True) == json.dumps(b["master"], sort_keys=True)


def _prompt(frame):
    sys_ = A.SYSTEM + A.V12_NOTE
    return sys_, A.build_user(A.describe(frame), "")


def test_a_broken_sample_is_a_miss_and_temperature_is_refused(tmp_path):
    rec = R.RecordingProvider(Fake(["x"]), tmp_path)
    rec.complete("s", "u")
    (tmp_path / rec.last_key / "sample_000.json").write_text("{")
    with pytest.raises(LookupError):
        R.ReplayProvider(tmp_path, "m", "medium").complete("s", "u")
    with pytest.raises(ValueError):
        R.ReplayProvider(tmp_path, "m", "medium").complete("s", "u", temperature=0)
    assert not list((tmp_path / rec.last_key).glob(".tmp_*"))

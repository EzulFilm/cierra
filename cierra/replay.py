"""Development reply cache for the auto grade. RecordingProvider wraps a real provider and stores
every reply under a key made from the request (model, effort, system prompt, user message); ReplayProvider returns a
stored reply for the same request without calling any model. Several samples of one request are kept apart
(sample_000, sample_001, ...). Not used by the product path; generate() runs its checker on a replayed reply as on a
live one."""
import hashlib
import json
import os
import time
from pathlib import Path


def _sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def request_key(model, effort, system, user):
    """sha256 of the request as the model sees it."""
    return _sha(json.dumps({"model": model, "effort": effort, "system": system, "user": user},
                           sort_keys=True, ensure_ascii=True))


class RecordingProvider:
    """Calls `inner` (which must expose .model and .effort) and stores the reply; returns it unchanged."""

    def __init__(self, inner, cache_dir):
        self.inner, self.dir = inner, Path(cache_dir)
        self.model, self.effort = inner.model, inner.effort
        self.dir.mkdir(parents=True, exist_ok=True)
        self.last_usage, self.last_key, self.last_sample = {}, None, None

    def complete(self, system, user, temperature=None):
        if temperature is not None:
            raise ValueError("sampling parameters are not part of the cache key; the model rejects them")
        text = self.inner.complete(system, user)
        self.last_usage = dict(getattr(self.inner, "last_usage", {}) or {})
        key = request_key(self.model, self.effort, system, user)
        d = self.dir / key
        d.mkdir(exist_ok=True)
        rec = {"key": key, "model": self.model, "effort": self.effort, "system_sha256": _sha(system), "user": user,
               "reply": text, "usage": self.last_usage,
               "recorded_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        tmp = d / f".tmp_{os.getpid()}_{time.monotonic_ns()}.json"
        tmp.write_text(json.dumps(rec, indent=1))
        os.chmod(tmp, 0o600)
        i = 0
        try:
            while True:                   # publish whole: os.link never overwrites, so no sample is clobbered or half-written
                try:
                    os.link(tmp, d / f"sample_{i:03d}.json")
                    break
                except FileExistsError:
                    i += 1
        finally:
            tmp.unlink(missing_ok=True)
        self.last_key, self.last_sample = key, i
        return text


class ReplayProvider:
    """Returns the stored reply `sample` for this exact request; LookupError when there is none (no fallback)."""

    def __init__(self, cache_dir, model, effort, sample=0):
        self.dir, self.model, self.effort, self.sample = Path(cache_dir), model, effort, int(sample)
        self.last_usage, self.last_key = {}, None

    def complete(self, system, user, temperature=None):
        if temperature is not None:
            raise ValueError("sampling parameters are not part of the cache key")
        key = request_key(self.model, self.effort, system, user)
        p = self.dir / key / f"sample_{self.sample:03d}.json"
        if not p.is_file():
            raise LookupError(f"no stored reply for request {key[:12]} sample {self.sample}")
        try:
            rec = json.loads(p.read_text())
        except (OSError, ValueError) as e:
            raise LookupError(f"stored reply {key[:12]} sample {self.sample} unreadable: {type(e).__name__}") from e
        if rec.get("key") != key or rec.get("system_sha256") != _sha(system) or rec.get("user") != user:
            raise LookupError(f"stored reply {key[:12]} sample {self.sample} does not match this request")
        self.last_key = key
        self.last_usage = {"model": rec.get("model"), "input_tokens": 0, "output_tokens": 0, "replayed": True}
        return rec["reply"]


def samples(cache_dir, key):
    """Sample numbers stored for one request key."""
    out = []
    for p in (Path(cache_dir) / key).glob("sample_*.json"):
        tail = p.stem.split("_", 1)[1]
        if tail.isdigit():
            out.append(int(tail))
    return sorted(out)

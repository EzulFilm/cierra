"""The proof file: what an edit claims, what was measured, and hashes of both pictures, so anyone can check it again.

One JSON object in canonical form (UTF-8, sorted keys, no spaces), so it has one hash. The form is shared with other
tools (`record: {form: "edit-record", version: 2}`):

    tool, program {text, sha256}, source / delivered {name, sha256, content_sha256, size, profile, orientation},
    content_form,
    colour {input, output}, frame, edit ("program": this program made the picture; "other": it was made elsewhere and
    only measured), checks [{name, check, pass, value, asked, text}], damage, nodes {id: {ran, changed_de00}},
    unwatched_pct, result, made

`content_sha256` is a hash of the decoded picture, not of the file, so a copy with other metadata still matches.
`orientation` is how the file asks to be turned (EXIF 1..8); a copy that asks for another turn does not match.

What it proves: these two pictures, this program, these numbers. What it does not: who made it or when. Anyone who can
change the file can write a new one, so keep its hash (printed when it is written) somewhere else if that matters.
"""

import hashlib
import json
import math
import re
import time
from pathlib import Path

import numpy as np

from . import __version__
from .format import format_program

FORM = {"form": "edit-record", "version": 2}
CONTENT = "rgb f32le, row by row, as decoded"
TOL = 2e-3  # a re-measured value may differ by this much (another machine's last digits; values are rounded to 1e-3)
PAIR = ("source", "delivered")
# what no second measurement can tell: verify says so
UNCHECKED = ("made", "tool.version", "source.name", "source.sha256", "delivered.name", "delivered.sha256")
_NUMBER = re.compile(r"[-+]?\d+(?:\.\d+)?")


def canonical(rec):
    return json.dumps(rec, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(rec):
    return hashlib.sha256(canonical(rec).encode("utf-8")).hexdigest()


def picture(path, codes, profile, turn):
    """The identity of one picture: its file, its codes as decoded (3, H, W), the colour profile it was read with and
    the turn it asks for (EXIF orientation)."""
    data = np.ascontiguousarray(np.asarray(codes, dtype="<f4").transpose(1, 2, 0))
    return {"name": Path(path).name, "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(),
            "content_sha256": hashlib.sha256(data.tobytes()).hexdigest(), "size": [codes.shape[2], codes.shape[1]],
            "profile": profile, "orientation": turn}


def _finite(v):
    return None if isinstance(v, float) and not math.isfinite(v) else v


def _asked(check):
    out = {}
    for k, v in check.call.args.items():
        if v is not None and k != "measure":
            out[k] = [v.lo, v.hi] if hasattr(v, "lo") else v
    return out


def value_of(row):
    return next((_finite(row[k]) for k in ("change", "spot_pct") if k in row), None)


def make(prog, result, before_path, before, after_path, after, edit, kind, nodes=None, frame=0):
    """The record of one proof. result: what cierra.prove returned; before / after: what cierra.__main__.read_for
    returned; edit: "program" or "other"."""
    text = format_program(prog)
    out = "srgb display" if edit == "other" else text.split("\noutput ")[1].split("\n")[0]
    return {"record": FORM, "tool": {"name": "cierra", "version": __version__},
            "program": {"text": text, "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest()},
            "source": picture(before_path, *before[1:]), "delivered": picture(after_path, *after[1:]),
            "content_form": CONTENT,
            "colour": {"input": kind, "output": out}, "frame": frame, "edit": edit, "models": [],
            "checks": [{"name": r["check"], "check": r["claim"], "pass": r["ok"], "value": value_of(r),
                        "asked": _asked(prog.checks[r["check"]]), "text": r["text"]} for r in result["checks"]],
            "damage": list(result["damage"]), "unwatched_pct": result.get("unwatched_pct"), "nodes": nodes or {},
            "result": "pass" if result["ok"] else "fail", "made": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}


def node_effects(prog, image, kind, frame=0):
    """{node: {ran, changed_de00}}: the largest colour difference each node makes, found by leaving it out. A node that
    is off, unused or without effect shows here; the finished picture would not tell."""
    import copy

    from . import colour as C
    from .engine import render
    from .prove import grid
    from .walk import graph_nodes
    small = grid(np.asarray(image, dtype=np.float64))
    used = {n.id for n in graph_nodes(prog, prog.graph)}
    whole = render(prog, small, input=kind, frame=frame)
    out = {}
    for nid, node in prog.nodes.items():
        ran, change = nid in used and node.enabled, 0.0
        if ran:
            p = copy.deepcopy(prog)
            p.nodes[nid].enabled = False
            de = C.delta_e00_display(render(p, small, input=kind, frame=frame), whole, C.output_eotf(prog.output))
            change = round(float(np.nanmax(de)), 3)
        out[nid] = {"ran": ran, "changed_de00": change}
    return out


class NotAProof(ValueError):
    """The file is no proof file: there is nothing to verify."""


def _shape(rec):
    """The parts verify needs before it can measure, and the ones it cannot check but which must at least be what they
    say they are. Everything else is compared with a new record."""
    want = {"record.form": str, "program.text": str, "program.sha256": str, "colour.input": str, "frame": int,
            "edit": str, "result": str, "made": str, "tool.version": str}
    want |= {f"{k}.{f}": t for k in PAIR for f, t in (("name", str), ("sha256", str), ("content_sha256", str),
                                                      ("profile", str), ("orientation", int))}
    for key, kind in want.items():
        v = rec
        for part in key.split("."):
            if not isinstance(v, dict) or part not in v:
                raise NotAProof(f"no {key}")
            v = v[part]
        if type(v) is not kind:
            raise NotAProof(f"{key} is not {'text' if kind is str else 'a whole number'}")
    for key, v, form in (("made", rec["made"], r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ"),
                         ("tool.version", rec["tool"]["version"], r"[0-9][0-9A-Za-z.+-]{0,30}")):
        if not re.fullmatch(form, v):
            raise NotAProof(f"{key} is {v[:40]!r}")
    if rec["edit"] not in ("program", "other") or not 0 <= rec["frame"] < 2 ** 31:
        raise NotAProof("edit or frame has a value that does not exist")


def _same_text(a, b):
    """Equal, but for a last digit: a number written with two or more decimals may differ by 0.01."""
    x, y = _NUMBER.findall(a), _NUMBER.findall(b)
    return a == b or _NUMBER.sub("#", a) == _NUMBER.sub("#", b) and all(
        p == q or min(len(n.partition(".")[2]) for n in (p, q)) >= 2 and abs(float(p) - float(q)) < 0.0101
        for p, q in zip(x, y))


def differences(old, new, at=""):
    """[(field, recorded, now)] of two records. Re-measured numbers may differ by TOL, everything else must be equal."""
    key = at.rpartition(".")[2]
    if isinstance(old, dict) and isinstance(new, dict):
        out = []
        for k in sorted(old.keys() | new.keys()):
            name = f"{at}.{k}" if at else k
            if name in UNCHECKED:
                continue
            out += (differences(old[k], new[k], name) if k in old and k in new else
                    [(name, old.get(k, "nothing"), new.get(k, "nothing"))])
        return out
    if isinstance(old, list) and isinstance(new, list):
        if len(old) != len(new):
            return [(at, f"{len(old)} entries", f"{len(new)} entries")]
        return [d for i, (a, b) in enumerate(zip(old, new)) for d in differences(a, b, f"{at}[{i}]")]
    if key in ("value", "unwatched_pct", "changed_de00") and {type(old), type(new)} <= {int, float}:
        return [] if new - TOL <= old <= new + TOL else [(at, old, new)]
    if (key == "text" and at != "program.text" or at.startswith("damage[")) and type(old) is type(new) is str:
        return [] if _same_text(old, new) else [(at, old, new)]
    return [] if type(old) is type(new) and old == new else [(at, old, new)]


def _short(v):
    s = v if isinstance(v, str) else json.dumps(v, ensure_ascii=True)
    return ascii(s)[1:-1][:60] + (".." if len(s) > 60 else "")


def verify(text, before_path, after_path, read):
    """Check a proof file against the two pictures: ([(step, ok, text)], the recorded result). read(kind, path):
    read_for. The record is made again from the pictures and the program, and every field is compared but UNCHECKED.
    NotAProof when the text is no proof file."""
    from .checker import load
    from .errors import CierraError
    from .prove import prove_pair, prove_program
    try:
        rec = json.loads(text)
        _shape(rec)
        whole = (rec["record"] == FORM and rec["content_form"] == CONTENT and canonical(rec) == text.strip() and
                 rec["program"]["sha256"] == hashlib.sha256(rec["program"]["text"].encode("utf-8")).hexdigest())
    except (ValueError, KeyError, TypeError, RecursionError) as e:
        raise NotAProof(f"not a proof file: {e if isinstance(e, NotAProof) else type(e).__name__}") from None
    kind, frame, edit, said = rec["colour"]["input"], rec["frame"], rec["edit"], rec["result"]
    note = f"sha256 {digest(rec)[:16]}.." if whole else "changed, or another form"
    steps = [("the proof file is whole", whole, note)]
    if not whole:
        return steps, said
    pics = {}
    for key, path in zip(PAIR, (before_path, after_path)):
        try:
            pics[key] = read(kind if key == "source" else "srgb_photo", path)
        except ValueError as e:
            return steps + [(f"the {key} picture can be read", False, str(e))], said
        now, was = picture(path, *pics[key][1:]), rec[key]
        wrong = [f for f in ("content_sha256", "size", "profile", "orientation") if now[f] != was.get(f)]
        note = "" if now["sha256"] == was["sha256"] else "; the file differs (metadata or packing), the picture does not"
        if wrong:
            note = (" is another picture" if "content_sha256" in wrong else
                    f" has the same pixels but another {' and '.join(wrong)}")
        steps.append((f"the {'picture before' if key == 'source' else 'picture after'} is the recorded one", not wrong,
                      f"{Path(path).name}{note}"))
    if not all(s[1] for s in steps):
        return steps, said
    source, delivered = (pics[k][0] for k in PAIR)
    try:
        prog = load(rec["program"]["text"])
        if edit == "program":
            from .engine import render
            codes = np.clip(render(prog, source, input=kind, frame=frame), 0, 1) * 255
            fits = codes.shape == delivered.shape
            off = float(np.abs(np.floor(codes + 0.5) - np.round(delivered * 255)).max()) if fits else 255.0
            steps.append(("the program makes this picture again", off <= 1, f"largest difference {off:g} of 255"))
            if not off <= 1:
                return steps, said
            res, nodes = prove_program(prog, source, input=kind, frame=frame, delivered=delivered), None
            nodes = node_effects(prog, source, kind, frame)
        else:
            res, nodes = prove_pair(prog, source, delivered, frame=frame), None
        new = make(prog, res, before_path, pics["source"], after_path, pics["delivered"], edit, kind, nodes, frame)
    except (CierraError, ValueError, RecursionError) as e:
        return steps + [("the program runs", False, str(e))], said
    bad = [f"{k}: recorded {_short(a)}, now {_short(b)}" for k, a, b in differences(rec, json.loads(canonical(new)))]
    more = f"; and {len(bad) - 6} more" if len(bad) > 6 else ""
    return steps + [("the checks measure the same again", not bad,
                     "; ".join(bad[:6]) + more or f"{len(res['checks'])} checks, result {said}")], said

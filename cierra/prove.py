"""Prove an edit: measure a program's `check` statements on a before / after pair, PASS or FAIL each.

    key faces = skin()
    key rest = not skin(width: 60)
    check faces_warmer = change(at: faces, measure: warmth, by: 0.5..4)
    check rest_kept = keep(at: rest)

`change` says what the edit must do, `keep` what it must leave alone. Three more name faults people see first: `hue` (a
blue sky turned violet), `left` (a sunset washed out, bright parts gone flat) and `white` (a clipped lamp got a colour).
The pair is either this program's own render (prove_program) or any two pictures of the same frame, made by any tool
(prove_pair).

How it is measured
- Regions are made on the picture BEFORE the edit, so an edit cannot pass by moving other pixels into a region.
- Both pictures are box-averaged to about 480 px wide first, every pixel in a cell. A change that averages out inside
  the cells is not seen, however large its area: fine stripes, grain, sharpening, a smoothed skin.
- `change` averages over the cells at least half inside the region. `keep` reads only cells fully inside it (weight
  >= 0.98): the soft edge belongs to neither side, and its share is reported as "edge", not hidden.
- All but `change` are decided by the largest connected spot, not by an average: a mean or a 90th percentile hides a
  wrong patch covering 1 % of a sky, and the eye does not. Spots connect through corners too.
- `hue`, `left` and `white` read only the cells that had something to lose: C* >= 8 for colour and hue, a local L*
  spread >= 0.5 for detail, clipped white. A spot is measured against those cells, so a small lamp counts in full, and
  the cells no check reads are reported as unwatched. A cell whose colour is gone (C* < 2) has no hue; that is `left`'s business. A turn in a dull colour too
  small to notice (hue difference under 2.3) is not counted.
- Closed on doubt: a region with fewer than MIN_CELLS cells to read, or a picture with a non-finite value, FAILS. Only
  `white` passes when there was no clipped white, and says so. Two pictures that are the same in 8 bits are never
  "proved": nothing ran.
- The damage gate (cierra.qc) always runs. A pair with damage is never "proved", whatever the checks say.

A PASS says the numbers hold. It does not say the picture looks good, and it does not say who made the edit.
"""

import numpy as np

from . import colour as C
from .format import fcall, program_hash
from .ops import CHECKS

MIN_CELLS = 16
COLOURED, GREY = 8.0, 2.0  # C*: has a colour worth keeping / has none
SEEN = 2.3  # CIELAB: the usual just-noticeable difference; a turn that moves a dull colour by less is not a fault
DETAIL, DETAIL_CELLS = 0.5, 7  # L*: least local spread counted as detail, over a square this many cells wide
CLIPPED = 0.998  # every channel at display white (as cierra.qc)
INSIDE = 0.98
WIDTH = 480


def grid(img):
    """(3, H, W) box-averaged by a whole factor to WIDTH or more cells wide. The last row and column are repeated to
    fill the last cells, so no pixel goes unmeasured."""
    h, w = img.shape[1:]
    s = max(1, min(w // WIDTH, h))
    if s == 1:
        return img
    img = np.pad(img, ((0, 0), (0, -h % s), (0, -w % s)), mode="edge")
    h, w = img.shape[1:]
    return img.reshape(3, h // s, s, w // s, s).mean(axis=(2, 4))


def _codes8(d):
    return np.floor(np.clip(d, 0, 1) * 255 + 0.5)


def _measure(name, disp, lab, m):
    if name == "lightness":
        return float(lab[0][m].mean())
    if name == "colour":
        return float(np.hypot(lab[1], lab[2])[m].mean())
    if name == "warmth":
        from .notes import warmth
        return 100 * warmth(disp, m)
    lo, hi = np.quantile(lab[0][m], [0.25, 0.75])
    return float(hi - lo)


def _largest_spot(moved):
    """(cells, [left, top, right, bottom] as fractions of the picture) of the largest connected spot, or (0, None)."""
    from scipy.ndimage import find_objects, label
    lab, n = label(moved, structure=np.ones((3, 3)))
    if not n:
        return 0, None
    sizes = np.bincount(lab.ravel())[1:]
    k = int(np.argmax(sizes))
    ys, xs = find_objects(lab)[k]
    h, w = moved.shape
    return int(sizes[k]), [round(v, 3) for v in (xs.start / w, ys.start / h, xs.stop / w, ys.stop / h)]


def _spread(L):
    """Local spread of L*: the standard deviation in a DETAIL_CELLS square, mirrored at the picture's edges."""
    from scipy.ndimage import uniform_filter
    m = uniform_filter(L, DETAIL_CELLS, mode="reflect")
    return np.sqrt(np.maximum(uniform_filter(L * L, DETAIL_CELLS, mode="reflect") - m * m, 0.0))


def _spots(row, kind, a, region, before, labs):
    """hue / left / white: a bad cell is one that breaks the limit; the largest connected bad spot decides, as a share
    of the cells read. Returns (row, the cells read)."""
    (L0, a0, b0), (L1, a1, b1) = labs
    c0, c1 = np.hypot(a0, b0), np.hypot(a1, b1)
    if kind == "white":
        read = region & (before.min(0) >= CLIPPED)
        if not read.any():
            return {**row, "ok": True, "cells_read": 0,
                    "text": "no clipped white before the edit, nothing to keep"}, read
        bad, worst = c1 > a["max_c"], float(c1[read].max())
        what = f"most colour in clipped white C* {{:.1f}} (allowed {a['max_c']:g})"
    elif kind == "hue":
        read = region & (c0 >= COLOURED) & (c1 >= GREY)
        turn = (np.degrees(np.arctan2(b1, a1) - np.arctan2(b0, a0)) + 180) % 360 - 180
        moved = 2 * np.sqrt(c0 * c1) * np.sin(np.radians(np.abs(turn)) / 2)  # the hue difference of CIELAB
        bad = (np.abs(turn) > a["max_deg"]) & (moved > SEEN)
        worst = float(np.median(turn[read])) if read.any() else 0.0
        what = f"median turn {{:+.1f}} deg (allowed {a['max_deg']:g} either way)"
    else:
        b, n = (c0, c1) if a["measure"] == "colour" else (_spread(L0), _spread(L1))
        read = region & (b >= (COLOURED if a["measure"] == "colour" else DETAIL))
        bad = 100 * n < a["min_pct"] * b
        worst = 100 * float(n[read].sum() / b[read].sum()) if read.any() else 0.0
        what = f"{a['measure']} left {{:.0f}} % overall (each spot needs {a['min_pct']:g})"
    n = int(read.sum())
    if kind != "white" and n < MIN_CELLS:
        thing = "colour" if kind == "hue" or a["measure"] == "colour" else "detail"
        return {**row, "ok": False, "text": f"too little {thing} in the region to measure ({n} cells)"}, read & False
    cells, where = _largest_spot(read & bad)
    spot = 100 * cells / n
    text = (f"{what.format(worst)}; largest bad spot {spot:.2f} % of what it read (allowed {a['spot_pct']:g}); "
            f"read {100 * n / int(region.sum()):.2f} % of the region")
    return {**row, "ok": bool(spot <= a["spot_pct"]), "cells_read": n, "value": round(worst, 3),
            "spot_pct": round(spot, 3), "spot_where": where, "text": text}, read


def _one(c, weight, before, after, labs, de):
    """One check: (row, the cells it read)."""
    a = c.call.args
    region = weight >= (0.5 if c.call.name == "change" else INSIDE)
    n = int(region.sum())
    row = {"check": c.id, "claim": fcall(c.call, CHECKS[c.call.name]), "region_pct": round(100 * n / region.size, 2)}
    if n < MIN_CELLS:
        return {**row, "ok": False,
                "text": f"the region is empty or too small to measure in this picture ({n} cells)"}, region & False
    if c.call.name == "change":
        b, now = (_measure(a["measure"], d, lab, region) for d, lab in zip((before, after), labs))
        delta = now - b
        return {**row, "ok": bool(a["by"].lo <= delta <= a["by"].hi), "before": round(b, 3), "after": round(now, 3),
                "change": round(delta, 3), "text": f"{a['measure']} {b:.2f} -> {now:.2f} ({delta:+.2f}; "
                                                   f"asked {a['by'].lo:g}..{a['by'].hi:g})"}, region
    if c.call.name in ("hue", "left", "white"):
        return _spots(row, c.call.name, a, region, before, labs)
    moved = region & (de > a["max_de"])
    cells, where = _largest_spot(moved)
    spot, share = 100 * cells / n, 100 * float(moved.sum()) / n
    edge = 100 * float(((weight > 1 - INSIDE) & (weight < INSIDE)).mean())
    text = (f"largest moved spot {spot:.2f} % of the region (allowed {a['spot_pct']:g}), moved in all {share:.2f} % "
            f"(allowed {a['share_pct']:g}), moved = over {a['max_de']:g} dE00")
    return {**row, "ok": bool(spot <= a["spot_pct"] and share <= a["share_pct"]), "spot_pct": round(spot, 3),
            "spot_where": where, "share_pct": round(share, 3), "max_de00": round(float(de[region].max()), 3),
            "mean_de00": round(float(de[region].mean()), 3), "edge_pct": round(edge, 2), "text": text}, region


def _prove(prog, code, before, after, eotf, frame, same):
    """same: whether the two pictures are the same in 8 bits, at the size they were given."""
    from .engine import make_ctx, mask_value
    from .qc import damage
    if not prog.checks:
        raise ValueError("the program states no checks: add `check NAME = change(...)` or `check NAME = keep(...)`")
    if prog.requires:
        raise ValueError(f"proving a program that requires {', '.join(prog.requires)} is not supported yet")
    out = {"program": program_hash(prog), "size": list(before.shape[1:])}
    bad = [n for n, d in (("before", before), ("after", after)) if not np.isfinite(d).all()]
    if bad:
        return {**out, "ok": False, "damage": [f"non-finite values in the {' and '.join(bad)} picture"],
                "checks": [{"check": c.id, "claim": fcall(c.call, CHECKS[c.call.name]), "ok": False,
                            "text": "not measured"} for c in prog.checks.values()]}
    before, after = np.clip(before, 0, 1), np.clip(after, 0, 1)
    labs = C.srgb_to_lab(before, eotf), C.srgb_to_lab(after, eotf)
    de = C.delta_e00(*labs)
    ctx = make_ctx(prog, code.shape[-1], frame)
    rows, watched = [], np.zeros(de.shape, dtype=bool)
    for c in prog.checks.values():
        weight = np.ones(de.shape) if c.target is None else np.asarray(mask_value(code, c.target, ctx))
        row, read = _one(c, weight, before, after, labs, de)
        watched |= read
        rows.append(row)
    flags = damage(before, after, base="before")["flags"]
    return {**out, "ok": all(r["ok"] for r in rows) and not flags and not same, "same": same, "damage": flags,
            "moved_pct": round(100 * float((de > 1.0).mean()), 2),
            "unwatched_pct": round(100 * float((~watched).mean()), 2), "checks": rows}


def prove_program(prog, image, input=None, frame=0, delivered=None):
    """The program's own edit: `image` (3, H, W) rendered with and without its graph. delivered: the finished picture as
    it was written (display codes, full size); it is then the one measured, against the full-size ungraded render."""
    from .engine import render
    from .llm import ungraded
    eotf = C.output_eotf(prog.output)
    if eotf is None:
        raise ValueError(f"the checks need an SDR display output, not {prog.output.name}")
    kind = input or prog.input
    small = grid(np.asarray(image, dtype=np.float64))
    code, _ = C.input_to_working(small, kind)
    if delivered is not None:
        if delivered.shape != np.shape(image):
            raise ValueError("the finished picture and the source differ in size: not comparable")
        before = render(ungraded(prog), image, input=kind, frame=frame)
        # the same 8-bit steps as the written file; otherwise rounding alone would make an idle edit look like one
        before = np.where(np.isfinite(before), _codes8(before) / 255, before)
        same = np.array_equal(_codes8(before), _codes8(delivered))
        return _prove(prog, code, grid(before), grid(delivered), eotf, frame, same)
    before, after = (render(p, small, input=kind, frame=frame) for p in (ungraded(prog), prog))
    return _prove(prog, code, before, after, eotf, frame, np.array_equal(_codes8(before), _codes8(after)))


def prove_pair(prog, before, after, frame=0):
    """Two display pictures (3, H, W), sRGB codes 0..1, of the same frame at the same size, made by any tool. The
    program supplies the checks and their keys; its nodes and graph are not used."""
    before, after = (np.asarray(d, dtype=np.float64) for d in (before, after))
    if before.shape != after.shape:
        raise ValueError(f"the pictures differ in size ({before.shape[2]}x{before.shape[1]} and "
                         f"{after.shape[2]}x{after.shape[1]}): not comparable")
    same = np.array_equal(_codes8(before), _codes8(after))
    before, after = grid(before), grid(after)
    code, _ = C.input_to_working(np.nan_to_num(before), "srgb_photo")
    return _prove(prog, code, before, after, "srgb", frame, same)


def lines(result):
    """The result as plain text, one line per check."""
    out = [f"{'PASS' if r['ok'] else 'FAIL'}  {r['check']}: {r['text']}"
           + (f"; at x {r['spot_where'][0]:.0%}-{r['spot_where'][2]:.0%}, y {r['spot_where'][1]:.0%}-"
              f"{r['spot_where'][3]:.0%}" if not r["ok"] and r.get("spot_where") else "") for r in result["checks"]]
    out += [f"DAMAGE  {f}" for f in result["damage"]]
    if result.get("same"):
        out.append("NOTHING DONE  the two pictures are the same in 8 bits: the edit did not run, or one file was given twice")
    if result.get("unwatched_pct", 0) >= 0.01:
        out.append(f"NOTE  no check looks at {result['unwatched_pct']:g} % of the picture")
    return out + ["PROVED: every check holds and no damage was found" if result["ok"] else "NOT PROVED"]

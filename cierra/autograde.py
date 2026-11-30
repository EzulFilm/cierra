"""Automatic grade generator: one photo (or one clip) -> one Cierra grade, graded for printing on film.

    from cierra.autograde import generate
    result = generate(frames, note="", driver="model")      # frames: one (H, W, 3) scene-linear Rec.709 array,
                                                             # or a list of them for a clip (ONE grade for the clip)
    result["status"]   # "graded" or "plain" (Plain print: the user's own picture, no grade)
    result["master"]   # node list (the grade as seen on a display), ending with a matte
    result["filmout"]  # node list for the film-out route (graded under for the print, film-print ops only)

What leaves this process: only `describe()`'s numbers (brightness percentiles, colour by region and by hue, clipped
share, the share of pixels in the skin-tone hue range) and the user's note. Never pixels, EXIF, location or anything
about people. Nothing derived from the photo is logged or kept: the result carries the grade, the model id and the
usage; callers keep only the grade's hash.

Drivers: "model" (Anthropic API, key from the environment only; any failure, refusal, timeout or invalid grade gives
Plain print, never another model), "rules" (deterministic, no network; the offline mode), or a provider object with
`complete(system, user)` (tests, a relay). Every grade, whoever wrote it, goes through the same checks: Cierra's
checker, op and value bounds, no masks, and the damage gates on a preview (clipping, crushed blacks, banding).
The film-out version keeps the sky's red channel out of the film recorder's toe."""

import json
import math
import re
import time

import numpy as np

from . import colour as C
from .ops import GREY

# ---------------------------------------------------------------- what the grade may contain
# The film-print grade-before-film-out route accepts these ops; `matte` is appended by us, never by the model.
ALLOWED = {"exposure", "white_balance", "contrast", "saturation", "curve", "wheels", "hue_vs_hue", "hue_vs_sat",
           "hue_vs_lum", "sat_vs_sat", "lum_vs_sat"}
MAX_NODES = 14
# bounds that keep a model's grade inside the house style (gentle contrast, no neon, no wash)
CLAMP = {("exposure", "stops"): (-1.0, 1.0), ("contrast", "amount"): (0.9, 1.2), ("saturation", "amount"): (0.7, 1.4),
         ("white_balance", "temperature"): (-0.2, 0.2), ("white_balance", "tint"): (-0.35, 0.35)}
# the matte finish of the v12 look (black / white levels, knee, ink and paper tints)
MATTE = {"op": "matte", "black": 0.05, "white": 5.0, "knee": 2.5, "ink": [1.04, 1.0, 0.97], "paper": [1.03, 1.0, 0.93]}
PREVIEW_PX = 256
SKY_RED_MIN = 0.12        # sky red p10 (scene-linear Rec.709, after the film-out grade) whose proofs printed clean
MODEL = "claude-opus-5-5"
TIMEOUT_S = 30.0


# ---------------------------------------------------------------- description (the only thing the model sees)

def _small(x, px=PREVIEW_PX):
    h, w = x.shape[:2]
    k = max(1, int(math.ceil(max(h, w) / px)))
    h2, w2 = (h // k) * k, (w // k) * k
    return x[:h2, :w2].reshape(h2 // k, k, w2 // k, k, 3).mean((1, 3))


def _opp(code):
    from .engine import opponent
    y, h, c, _, _ = [np.asarray(a) for a in opponent(code)]
    return y, h, c


def describe(frames):
    """Numbers about one photo or a whole clip (pooled over up to 9 evenly spaced frames, so a clip gets one
    description and one grade). No pixels; nothing about people beyond the skin-tone hue share."""
    if isinstance(frames, np.ndarray) and frames.ndim == 3:
        frames = [frames]
    frames = list(frames)
    pick = [frames[int(round(i))] for i in np.linspace(0, len(frames) - 1, min(9, len(frames)))]
    smalls = [_small(np.clip(np.asarray(f, np.float64), 0, None)) for f in pick]
    lin = np.concatenate([s.reshape(-1, 3) for s in smalls], 0)
    code = np.asarray(C.to_working(lin.T[:, :, None]))[:, :, 0]
    y, h, c = _opp(code[:, :, None])
    y, h, c = y.ravel(), h.ravel(), c.ravel()
    d = {"frames_pooled": len(pick),
         "luma_acescct_percentiles": {p: round(float(np.percentile(y, p)), 3) for p in (1, 10, 50, 90, 99)},
         "clipped_share": round(float((lin.max(1) >= 0.98 * lin.max()).mean()) if lin.max() > 0 else 0.0, 4),
         "coloured_share": round(float((c > 0.02).mean()), 3)}
    bins = []
    cmin = 0.02 if (c > 0.02).mean() >= 0.05 else 0.01   # muted pictures: count fainter colour too
    d["hue_bins_chroma_min"] = cmin
    for b0 in range(0, 360, 15):
        m = (c > cmin) & (((h - b0) % 360) < 15)
        if m.mean() >= 0.01:
            bins.append({"hue_from": b0, "share": round(float(m.mean()), 3), "luma": round(float(y[m].mean()), 3),
                         "chroma": round(float(c[m].mean()), 3)})
    d["hue_bins"] = bins
    grid = []
    for s in smalls[:1] if len(smalls) == 1 else [np.median(np.stack([_small(s, 96) for s in smalls]), 0)]:
        cs = np.asarray(C.to_working(s.transpose(2, 0, 1)))
        gy, gh, gc = _opp(cs)
        H, W = gy.shape
        for r, rn in enumerate(("top", "middle", "bottom")):
            for q, qn in enumerate(("left", "centre", "right")):
                sl = (slice(r * H // 3, (r + 1) * H // 3), slice(q * W // 3, (q + 1) * W // 3))
                ww = gc[sl].ravel() + 1e-9
                ang = np.radians(gh[sl].ravel())
                hue = math.degrees(math.atan2((np.sin(ang) * ww).sum(), (np.cos(ang) * ww).sum())) % 360
                grid.append({"region": f"{rn}-{qn}", "luma": round(float(gy[sl].mean()), 3),
                             "hue": round(hue), "chroma": round(float(gc[sl].mean()), 3)})
    d["grid"] = grid
    # the average colour of the mid-tones: a strong one over the whole frame is usually a camera cast
    from .engine import opponent
    _, _, _, cb, cr = [np.asarray(a).ravel() for a in opponent(code[:, :, None])]
    mid = (y > 0.3) & (y < 0.65)
    if mid.any():
        mcb, mcr = float(cb[mid].mean()), float(cr[mid].mean())
        d["midtone_average"] = {"hue": round(math.degrees(math.atan2(mcr, mcb)) % 360),
                                "chroma": round(math.hypot(mcb, mcr), 3)}
    d["skin_tone_range_share"] = round(float(((c > 0.015) & (np.abs(((h - 141 + 180) % 360) - 180) < 20)).mean()), 3)
    return d


# ---------------------------------------------------------------- the prompt

SYSTEM = """You are a film colourist writing ONE grade for a photo you cannot see. You get numbers about it and,
sometimes, the user's note. You answer with JSON only.

The working space is ACEScct (mid-grey 0.4136). Hue is Cierra's opponent hue in degrees: red ~123, skin ~141,
orange ~150, yellow ~173, green ~206, cyan ~300, blue ~340-350, magenta ~60. In the numbers, "luma" is ACEScct luma
(0.15 deep shadow, 0.41 grey, 0.6 bright, 0.75+ highlight) and "chroma" is opponent chroma (0.02 faint, 0.06 clear,
0.1+ strong). hue_bins list the coloured hues present (share of the picture, their luma and chroma); grid gives the
mean of each third of the frame (top / middle / bottom x left / centre / right).

The house style (what the client liked; follow it):
1. Separation, not strength: each object keeps its own clean colour with a clear gap to its neighbours. Push hues
   apart (yellows to the lemon side of orange; a grey-cyan sky to the blue side; foliage clearly green) with hue_vs_hue and
   strengthen each object on its own hue with hue_vs_sat. Do not pull a bold separation back to "natural".
2. No wash: never tint the whole frame warm or cool. But DO remove a camera cast. Nature rarely makes the whole
   mid-tone range magenta: if midtone_average has hue ~30-90 and chroma above ~0.012, it is a magenta cast; set
   cast_tint -0.10 (one fixed value, whatever the chroma), and add an object at that hue with sat ~0.5 so
   no magenta tinge is left in water, sky or walls. A warm or blue average is usually the scene
   (sunlight, foliage, sky): leave it unless its chroma is above ~0.035 and nothing in the scene explains it.
   Skies: a grey-cyan sky (hue ~290-330) gets a hue shift of +10..+16 at its hue and is given a
   little colour; a clear blue sky is kept, not pushed further.
3. Density: mid-tones a little dark and full of colour, like a good print; not bright and thin.
4. Gentle contrast: contrast 1.06-1.15 at grey, open shadows, soft highlights, nothing crushed or harsh.
5. Subject first: lift the subject's hue a little (hue_vs_lum +0.015..+0.03), set the background back
   (e.g. greens -0.02..-0.045).
6. Each picture its own grade; a matte finish is added after yours (do not add one).
7. Keep skin in the skin-tone range natural if present; never decide anything about people.

The recipe that worked, as a guide (adapt every number to this photo):
- exposure +0.3 stop if the median luma is below 0.40, otherwise 0 (one fixed step; the app sets the final brightness
  after you, relative to the plain picture);
- contrast 1.08-1.14 and a dense luma curve, e.g. points [[0,0.012],[0.15,0.142],[0.4136,0.405],[0.62,0.63],
  [0.8,0.8],[1,0.94]] (lift the first point to 0.02-0.03 for open shadows);
- sat_vs_sat rich curve [[0,0],[0.03,0.058],[0.06,0.114],[0.1,0.18],[0.2,0.325],[0.7,0.9]];
- hue_vs_sat per object x1.1-1.5 on its own hue; hue_vs_hue shifts of 4-16 degrees to separate neighbours;
- hue_vs_lum to set the background back and lift the subject.

Answer with exactly one JSON object and nothing else, in this fixed schema (code turns it into the grade):
{"name": "<2-3 word title>", "about": "<one line: what the grade does to this picture>",
 "exposure": <0 or +0.3 stops>, "contrast": <1.0..1.2>, "shadow_lift": <0..0.04, curve foot>,
 "density": <0..0.02, how far mid-grey drops>, "richness": <0..1, the rich sat_vs_sat curve's strength>,
 "cast_temperature": <0, -0.10 or +0.10; 0 unless a camera cast>, "cast_tint": <0, -0.10 or +0.10; 0 unless a camera cast>,
 "objects": [{"hue": <0..360>, "sat": <0.6..1.8>, "shift": <-20..20 degrees>, "lum": <-0.05..0.05>}, ... at most 4]}
One entry in "objects" per colour family that matters in this picture (sky, foliage, a warm subject, water ...):
"sat" strengthens it on its own hue, "shift" moves its hue away from a neighbour, "lum" lifts the subject or sets
the background back."""


# hue_guard: a model can apply the sky rule (hue 300: shift +12, sat x1.35) to a painted teal and turn it
# royal blue (CIELAB hue 228 -> 268). With the guard the prompt keeps the sky rule for a real sky and the code
# limits family-wide hue moves of anything that is not a sky in the top third (HUE_MOVE_MAX; one Cierra degree
# moved that blue ~1.75 CIELAB degrees, so +-5 keeps small separating shifts and blocks teal -> royal).
HUE_GUARD_NOTE = """

Skies and man-made colours (strict): the sky rule above is ONLY for a real sky, a large bright area in the TOP
third of the grid. Painted, dyed or man-made colours (walls, doors, furniture, cars, signs, clothing, tiles, pool
water) keep their own hue: shift them at most 4 degrees and strengthen them gently (sat at most 1.15). Separate
neighbouring hues by small shifts; never turn one colour family into another (teal into royal blue, orange into
red, yellow into green). A sky that is already a clear blue (its hue_bins chroma 0.05 or more) is kept: no shift,
sat at most 1.05."""
# style="v12": few strong aimed object moves with their own width, a hard background setback, the full rich
# curve, hue shifts only where neighbours collide, a mood note's warmth on the warm objects (never the whole
# frame), the v12 matte on every route.
V12_NOTE = """

How the client's chosen grades were built (follow this closely):
- Pick the 1-3 colour families that MAKE the picture (the subject, the one colour the picture is about, a sky only if
  it matters) and give only those an object. Each strong: "sat" 1.3-1.5 for the main one, 1.05-1.3 for the others.
  Give each its own "width" (30 narrow, 45, 60, 80 broad) to cover that object's hues and no more. Everything else
  gets NO object (the rich curve already carries it).
- Set the background back: foliage / greens behind the subject "role": "background" with "lum" -0.03..-0.045.
  The subject "role": "subject" may get "lum" +0.015..+0.03.
- "shift" only where two neighbouring families collide (2 pictures in 8 in the chosen set); otherwise 0.
- "richness" 1 (the full rich curve), contrast 1.08-1.14, exposure +0.3 if the median luma is below 0.40, else 0.
- A mood in the note (warmer, cooler, softer) is given to the OBJECTS it concerns: "a touch warmer" = the warm
  objects (skin, wood, stone in sun, a sunset) a little stronger or shifted a few degrees to the warm side. Never the whole frame:
  cast_temperature / cast_tint stay 0 unless the camera made a cast, and no printer keys for a mood.
Each object: {"hue", "sat", "shift", "lum", "width": 30..80, "role": "subject" | "background" | "sky" | "other"}."""
V12_CAST_NOTE = """
- "near_grey_cast" is the average colour of the near-grey pixels (a* < 0 green, > 0 magenta; b* < 0 blue, > 0
  yellow) and their share of the picture. If grey surfaces (road, walls, clouds, bark, mist) clearly carry it (a*
  below -2.5 with a share of 0.3 or more) it is a camera cast: cast_tint +0.10 (one fixed value, whatever the a*).
  A picture made of green or yellow things (a green wall, a sunflower, foliage) reads a* below 0 with no cast:
  leave cast_tint 0 then. When in doubt, 0."""
V12_SCAN_KEYS_NOTE = """
For this client the printer keys are for a scan's own colour fault only (a cast the scanner left); a mood note is
given to the objects, not to the keys: leave all keys 0 unless the scan has a cast."""


# Yellow hold (style v12): the rich sat_vs_sat curve turns yellows toward orange (4-6 CIELAB degrees measured on
# reference grades); the v12 look pairs a yellow object with hue_vs_hue +8..+10 at the family's orange side
# (158-160, width 35-40), so every object keeps its own hue. After the grade, a yellow family that sits more
# than YELLOW_HOLD_DEG more orange than the photo gets that shift.
YELLOW_FAMILY = (150.0, 182.0)   # Cierra opponent hue (orange ~150, yellow ~173)
YELLOW_HOLD_DEG = 2.0
YELLOW_NODE = (160.0, 35.0)      # the node's place: the orange side of the family, narrow


def _family_lab_hue(code, mask):
    c = np.clip(np.asarray(code, np.float64), 0, 1)[:, mask]
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = (m @ lin) / np.array([0.95047, 1.0, 1.08883])[:, None]
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    a, b = 500 * (f[0] - f[1]), 200 * (f[1] - f[2])
    return float(np.degrees(np.arctan2(b.mean(), a.mean())) % 360)


def hold_yellow(master, small, lemon_intent=0.0):
    """-> (master, record). See YELLOW_HOLD_DEG; measured on the preview through the current finish. lemon_intent
    (Cierra degrees the model asked to move a yellow family toward lemon) raises the target to photo + that much
    (one Cierra degree moves yellow about one CIELAB degree)."""
    from .engine import opponent
    _, h, c = (np.asarray(a) for a in opponent(_grade_working([], small))[:3])
    mask = (h >= YELLOW_FAMILY[0]) & (h <= YELLOW_FAMILY[1]) & (c > 0.02)
    rec = {"share": round(float(mask.mean()), 3), "applied": False}
    if mask.mean() < 0.01:
        return master, rec
    photo = _family_lab_hue(_display([dict(MATTE)], small), mask)
    now = _family_lab_hue(_display(master, small), mask)
    rec.update(photo_hue=round(photo, 1), graded_hue=round(now, 1))
    target = photo - YELLOW_HOLD_DEG + max(0.0, float(lemon_intent))
    rec["target_hue"] = round(target, 1)
    if now >= target:
        return master, rec

    def with_shift(k):
        out, done = [], False
        for d in master:
            if d["op"] == "hue_vs_hue" and not done:
                out.append({**d, "points": [p for p in d["points"] if abs(p[0] - YELLOW_NODE[0]) > 1] +
                            [[YELLOW_NODE[0], round(k, 2), YELLOW_NODE[1]]]})
                done = True
            else:
                out.append(d)
        if not done:   # no hue node yet: put one in front of the colour nodes, after the tone ones
            i = next((j for j, d in enumerate(out) if d["op"] in ("hue_vs_lum", "sat_vs_sat", "hue_vs_sat", "matte")),
                     len(out))
            out = out[:i] + [{"op": "hue_vs_hue", "points": [[YELLOW_NODE[0], round(k, 2), YELLOW_NODE[1]]]}] + out[i:]
        return out
    lo, hi = 0.0, 16.0
    for _ in range(8):
        mid = (lo + hi) / 2
        if _family_lab_hue(_display(with_shift(mid), small), mask) >= target:
            hi = mid
        else:
            lo = mid
    out = with_shift(hi)
    rec.update(applied=True, shift=round(hi, 2), held_hue=round(_family_lab_hue(_display(out, small), mask), 1))
    return out, rec


# v12 hue policy (style v12): in the v12 reference grades a hue shift appears only twice: yellow pulled toward
# lemon from its orange side (hold_yellow does that) and a GREY-CYAN sky moved to blue (Cierra hue 315, chroma
# 0.011, +16). Skies already at 325+ were not shifted, nor anything else.
V12_SKY_HUE_MAX = 320.0      # a sky family whose median Cierra hue is below this is grey-cyan: it may be moved
V12_SHIFT_OTHER = 2.0        # any other family-wide shift is capped here


def v12_hue_policy(nodes, lin_small):
    """-> (nodes, problems). hue_vs_hue points kept only for a grey-cyan sky (bright, top third, median hue below
    V12_SKY_HUE_MAX, median chroma below CLEAR_SKY_CHROMA); every other shift capped at V12_SHIFT_OTHER."""
    from .engine import opponent
    y, hue, ch = (np.asarray(a) for a in opponent(_grade_working([], lin_small))[:3])
    top = np.zeros_like(hue, bool)
    top[: hue.shape[0] // 3] = True
    out, problems = [], []
    for nd in nodes:
        if nd["op"] != "hue_vs_hue":
            out.append(nd)
            continue
        pts = []
        for p in nd["points"]:
            p = list(p)
            width = p[2] if len(p) > 2 else 40.0
            fam = (np.abs((hue - p[0] + 180.0) % 360.0 - 180.0) <= width / 2) & (ch > 0.005)
            sky = bool(fam.sum() >= 0.005 * fam.size and fam[top].sum() >= SKY_TOP_SHARE * fam.sum()
                       and float(np.median(y[fam])) >= SKY_LUMA_MIN)
            grey_cyan = sky and float(np.median(hue[fam & top])) < V12_SKY_HUE_MAX and \
                float(np.median(ch[fam & top])) < CLEAR_SKY_CHROMA
            lemon = YELLOW_FAMILY[0] <= p[0] <= YELLOW_FAMILY[1] and p[1] > 0   # yellow toward lemon: v12's move
            if not grey_cyan and not lemon and abs(p[1]) > V12_SHIFT_OTHER:
                v = math.copysign(V12_SHIFT_OTHER, p[1])
                problems.append(f"hue_vs_hue at {p[0]:.0f}: shift {p[1]:+g} limited to {v:+g} (v12: only a grey-cyan sky "
                                f"or yellow toward lemon is moved)")
                p[1] = v
            pts.append(p)
        out.append({**nd, "points": pts})
    return out, problems


# White hold (style v12): the reference grades have 0-1.9 % of pixels with any channel at white. When the grade
# pushes more than WHITE_HOLD_PCT of the preview to a channel at white, the per-hue saturation boosts are
# scaled back.
WHITE_HOLD_PCT = 1.5        # the 256 px preview reads ~0.5-1 % lower than the full picture


def _white_pct(code):
    return float((np.asarray(code) >= 254 / 255).any(0).mean() * 100)


def hold_whites(master, small):
    """-> (master, record): hue_vs_sat gains above 1 scaled toward 1 (the least that brings the share of pixels with
    any channel at white to WHITE_HOLD_PCT). One fixed limit; the plain picture's share is recorded only."""
    plain = _white_pct(_display([dict(MATTE)], small))
    now = _white_pct(_display(master, small))
    limit = WHITE_HOLD_PCT
    rec = {"white_pct": round(now, 2), "plain_pct": round(plain, 2), "applied": False}
    if now <= limit or not any(d["op"] == "hue_vs_sat" for d in master):
        return master, rec

    def scaled(k):
        return [{**d, "points": [[p[0], round(1 + (p[1] - 1) * k, 3) if p[1] > 1 else p[1], *p[2:]] for p in d["points"]]}
                if d["op"] == "hue_vs_sat" else d for d in master]
    lo, hi = 0.0, 1.0           # k: 1 = as written, 0 = no boost
    for _ in range(8):
        mid = (lo + hi) / 2
        if _white_pct(_display(scaled(mid), small)) <= limit:
            lo = mid
        else:
            hi = mid
    out = scaled(lo)
    rec.update(applied=True, scale=round(lo, 3), white_pct_after=round(_white_pct(_display(out, small)), 2))
    return out, rec


# Sky saturation cap (style v12): a sky family that is already rich (median chroma >= SKY_RICH_CHROMA, bright,
# top third) gets at most SKY_RICH_SAT; a x1.4 boost on a rich blue sky (opponent chroma 0.031) clipped it.
SKY_RICH_CHROMA = 0.025
# input_kind="jpeg" (style v12): a phone JPEG is exposed bright and already coloured, unlike the metered RAW
# light the v12 style was tuned on (plain medians 0.32-0.44).
JPEG_BRIGHT_P50 = 0.45     # a plain display median above this keeps the phone's own exposure (no nudge)
JPEG_RICHNESS = 0.6        # the global rich curve's strength on JPEG light (the phone already added colour)
SKY_ANY_SHARE = 0.15
BLACK_MIN = 0.0215         # the lowest black of the v12 reference grades on the screen measure; it is measured on the full frame
                           # the generator receives (BLACK_PX), not the 256 px preview: averaging lifts deep blacks
                           # (a preview at the line read 0.008-0.009 at full size)
BLACK_PX = 1024
# Family ceiling (style v12, JPEG input): the v12 reference greens (Cierra hue 190-220) peak at CIELAB C p90
# 29-41; a test leaf reached 56. A family past the reference range for that family is brought back to it by
# one hue_vs_sat point below 1 at the family's hue; nothing changes inside the range.
FAMILY_CEIL = {"green": ((190.0, 220.0), 42.0)}


def family_ceiling(master, small):
    """-> (master, record)."""
    from .engine import opponent
    _, hue, ch = (np.asarray(a) for a in opponent(_grade_working([], small))[:3])
    rec, out = {}, master
    for name, ((lo, hi), cmax) in FAMILY_CEIL.items():
        m = (hue >= lo) & (hue <= hi) & (ch > 0.015)
        if m.mean() < 0.02:
            continue
        def cp90(nodes):
            return float(np.percentile(_lab_chroma(_display(nodes, small))[m], 90))
        now = cp90(out)
        rec[name] = {"c_p90": round(now, 1), "applied": False}
        if now <= cmax:
            continue
        centre, width = (lo + hi) / 2, hi - lo + 10
        def with_gain(g):
            base = [d for d in out if d["op"] != "matte"]
            matte = [d for d in out if d["op"] == "matte"]
            return base + [{"op": "hue_vs_sat", "points": [[centre, round(g, 3), width]]}] + matte
        a, b = 0.5, 1.0
        for _ in range(10):
            mid = (a + b) / 2
            if cp90(with_gain(mid)) > cmax:
                b = mid
            else:
                a = mid
        out = with_gain(a)
        rec[name].update(applied=True, gain=round(a, 3), c_p90_after=round(cp90(out), 1))
    return out, rec


# Shade hold (style v12): shaded snow and pale walls under a blue sky lean faintly blue in the plain picture;
# the rich sat_vs_sat curve (x1.9 at low chroma) and a blue hue_vs_sat boost then turn them lavender (grade /
# plain chroma up to x3.07 on a third of the frame). The reference grades lift that class x2.0-2.5. Where the
# class covers at least SHADE_SHARE of the frame, the blue boost and the rich curve's excess are scaled back
# together until the class's chroma gain is SHADE_RATIO_MAX. Colour ops only (no mask): the class is
# measured, the ops stay global.
SHADE_SHARE = 0.085        # between a reference grade's share (0.063) and a test snow scene's (0.106)
SHADE_RATIO_MAX = 2.55     # the reference grades reach x2.54 on this class: they stay unchanged
SHADE_HUE = (230.0, 300.0) # CIELAB hue of the class in the plain picture (blue-leaning)
SHADE_LOW = 0.4            # the class is counted below the top 40 % of the frame (ground, not sky)


def _lab(code):
    c = np.clip(np.asarray(code, np.float64), 0, 1)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = np.tensordot(m, lin, 1) / np.array([0.95047, 1.0, 1.08883])[:, None, None]
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return 116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])


def hold_shade(master, small):
    """-> (master, record)."""
    L, a, b = _lab(_display([], small))
    C = np.hypot(a, b)
    h = np.degrees(np.arctan2(b, a)) % 360
    m = (h > SHADE_HUE[0]) & (h < SHADE_HUE[1]) & (C > 3) & (C < 20) & (L > 25) & (L < 80)
    m[: int(m.shape[0] * SHADE_LOW)] = False
    rec = {"share": round(float(m.mean()), 3), "applied": False}
    if m.mean() < SHADE_SHARE:
        return master, rec
    c0 = float(C[m].mean())

    def ratio(nodes):
        return float(_lab_chroma(_display(nodes, small))[m].mean()) / max(c0, 1e-6)
    now = ratio(master)
    rec["ratio"] = round(now, 2)
    if now <= SHADE_RATIO_MAX:
        return master, rec
    from .engine import opponent
    _, oh, _ = (np.asarray(v) for v in opponent(_grade_working([], small))[:3])
    hue = float(np.degrees(np.arctan2(np.sin(np.radians(oh[m])).mean(), np.cos(np.radians(oh[m])).mean())) % 360)

    def near(x):
        return abs((x - hue + 180) % 360 - 180) <= 40

    def scaled(k):
        out = []
        for d in master:
            if d["op"] == "sat_vs_sat":
                d = {**d, "points": [[x, round(x + (y - x) * k, 4)] for x, y in d["points"]]}
            elif d["op"] == "hue_vs_sat":
                d = {**d, "points": [[p[0], round(1 + (p[1] - 1) * k, 3) if p[1] > 1 and near(p[0]) else p[1], *p[2:]]
                                     for p in d["points"]]}
            out.append(d)
        return out
    lo, hi = 0.0, 1.0
    for _ in range(8):
        mid = (lo + hi) / 2
        if ratio(scaled(mid)) <= SHADE_RATIO_MAX:
            lo = mid
        else:
            hi = mid
    out = scaled(lo)
    after = ratio(out)
    # "applied" = the program changed; "reached" = the class ratio is at its limit after the hold (at strength 0
    # with the ratio still over, the hold failed: reported, not hidden).
    rec.update(applied=out != master, class_hue=round(hue, 1), strength=round(lo, 3), ratio_after=round(after, 2),
               reached=bool(after <= SHADE_RATIO_MAX + 1e-9))
    return out, rec


BLACK_MAX = 0.0895         # the highest black of the v12 reference grades on the screen measure; on RAW,
                           # lifted phone shadows plus the veil can put it at 0.10-0.11


BLACK_AIM = 0.002          # a hold that acts aims this far inside the limit
RAW_CEIL_P90, RAW_CEIL_P99 = 63.0, 71.0   # RAW display ceiling at the reference grades' maximum on this measure (62.6 / 70.4)
V12_MATTE_KNEE = 0.75     # the v12 matte's shorter highlight roll-off
NIGHT_PLAIN_P50 = 0.30    # a plain display median below this is a night / dark scene (reference grades >= 0.32)
NIGHT_DARK_LUMA = 0.30    # ACEScct luma below which a night picture's saturation gain is held (the dark sky)
NIGHT_DARK_GAIN = 0.6     # the gain there: about the inverse of the rich curve's x1.6-1.9 at low chroma
SCREEN_PX = 1536          # the screen measure: 8-bit sRGB, BOX-reduced to 1536 px on the long side, then measured


def _screen_black(nodes, frame):
    """Display luma p0.1 measured as the screen measures it: the FULL frame rendered, 8-bit, BOX to SCREEN_PX."""
    from PIL import Image
    d = np.clip(_display(nodes, np.clip(np.asarray(frame, np.float64), 0, None)), 0, 1)
    q = np.floor(d * 255 + 0.5) / 255
    h, w = q.shape[1:]
    sc = SCREEN_PX / max(h, w)
    if sc < 1:
        size = (round(w * sc), round(h * sc))
        q = np.stack([np.asarray(Image.fromarray(np.ascontiguousarray(c, dtype=np.float32), "F").resize(size, Image.BOX))
                      for c in q])
    return float(np.percentile(0.2126 * q[0] + 0.7152 * q[1] + 0.0722 * q[2], 0.1))


def _screen_p50(nodes, frame):
    """Display luma median on the screen measure (full frame, 8-bit, BOX to SCREEN_PX)."""
    from PIL import Image
    d = np.clip(_display(nodes, np.clip(np.asarray(frame, np.float64), 0, None)), 0, 1)
    q = np.floor(d * 255 + 0.5) / 255
    h, w = q.shape[1:]
    sc = SCREEN_PX / max(h, w)
    if sc < 1:
        size = (round(w * sc), round(h * sc))
        q = np.stack([np.asarray(Image.fromarray(np.ascontiguousarray(c, dtype=np.float32), "F").resize(size, Image.BOX))
                      for c in q])
    return float(np.percentile(0.2126 * q[0] + 0.7152 * q[1] + 0.0722 * q[2], 50))


def night_rich_guard(master, small, matte):
    """-> (master, record). Night / dark scenes: one lum_vs_sat after the grade's colour nodes holds the saturation gain
    to NIGHT_DARK_GAIN where the picture is dark (ACEScct luma below NIGHT_DARK_LUMA, the night sky whose colour
    noise the rich curve doubles into speckle), easing to 1 by NIGHT_DARK_LUMA + 0.08; lit parts keep the full grade
    (flattening the whole picture would take the night's colour lift away)."""
    p50 = _display_p50(small, [dict(matte)])
    rec = {"plain_p50": round(p50, 3), "applied": False}
    if p50 >= NIGHT_PLAIN_P50 or not any(d["op"] == "sat_vs_sat" for d in master):
        return master, rec
    node = {"op": "lum_vs_sat", "points": [[0.0, NIGHT_DARK_GAIN], [NIGHT_DARK_LUMA, NIGHT_DARK_GAIN],
                                           [round(NIGHT_DARK_LUMA + 0.08, 4), 1.0], [1.0, 1.0]]}
    i = next((k for k, d in enumerate(master) if d["op"] == "matte"), len(master))
    rec.update(applied=True, node=node)
    return master[:i] + [node] + master[i:], rec


def hold_black_ceiling(master, small, frame=None, limit=None):
    """-> (master, record). The matte's veil is lowered (never below a black floor of BLACK_MIN) until the display black
    floor is at most BLACK_MAX. Only the matte's black amount changes; exposure and every other node stay."""
    meas = small if frame is None else frame

    def floor(m):
        return _screen_black(m, meas)
    BMAX = BLACK_MAX if limit is None else limit
    now = floor(master)
    rec = {"black": round(now, 4), "applied": False}
    i = next((j for j, d in enumerate(master) if d["op"] == "matte"), None)
    if now <= BMAX or i is None:
        if now > BMAX:
            rec["reached"] = False   # outside the limit, no matte to act on
        return master, rec

    def with_black(b):
        out = [dict(d) for d in master]
        out[i] = {**out[i], "black": round(b, 4)}
        return out
    lo, hi = 0.0, float(master[i]["black"])
    if floor(with_black(lo)) > BMAX - BLACK_AIM:   # the scene's own black is above the ceiling: veil off, recorded
        out = with_black(lo)
        after = floor(out)      # applied = the program changed; reached is read on the final measure
        rec.update(applied=out != master, matte_black=0.0, black_after=round(after, 4), reached=bool(after <= BMAX + 1e-9))
        return out, rec
    for _ in range(10):
        mid = (lo + hi) / 2
        if floor(with_black(mid)) <= BMAX - BLACK_AIM:
            lo = mid
        else:
            hi = mid
    out = with_black(lo)
    after = floor(out)
    rec.update(applied=out != master, matte_black=round(lo, 4), black_after=round(after, 4),
               reached=bool(after <= BMAX + 1e-9))   # measured, not assumed
    return out, rec


def hold_black(master, small, frame=None, limit=None):
    """-> (master, record). JPEG light can carry a deeper black than the matte lifts (0.004 on an interior). The
    matte's black is raised just until the display black floor reaches BLACK_MIN; nothing changes above it."""
    meas = small if frame is None else frame

    def floor(m):
        return _screen_black(m, meas)
    BMIN = BLACK_MIN if limit is None else limit
    now = floor(master)
    rec = {"black": round(now, 4), "applied": False}
    i = next((j for j, d in enumerate(master) if d["op"] == "matte"), None)
    if now >= BMIN or i is None:
        if now < BMIN:
            rec["reached"] = False   # outside the limit, no matte to act on
        return master, rec
    def with_black(b):
        out = [dict(d) for d in master]
        out[i] = {**out[i], "black": round(b, 4)}
        return out
    lo, hi = float(master[i]["black"]), 0.3
    if lo >= hi:   # a matte black already at / over the 0.3 end must not be LOWERED by this hold
        rec["reached"] = False
        return master, rec
    if floor(with_black(hi)) < BMIN + BLACK_AIM:
        lo = hi
    else:
        for _ in range(10):
            mid = (lo + hi) / 2
            if floor(with_black(mid)) >= BMIN + BLACK_AIM:
                hi = mid
            else:
                lo = mid
    out = with_black(hi)
    after = floor(out)      # at the 0.3 end the floor can stay under BMIN: reported, not hidden
    rec.update(applied=out != master, matte_black=round(hi, 4), black_after=round(after, 4),
               reached=bool(after >= BMIN - 1e-9))
    return out, rec       # JPEG input: a bright blue-range family this large is a sky wherever it sits
SKY_RICH_SAT = 1.05
SKY_RICH_TOP_SHARE = 0.45   # a portrait frame's sky runs below the top third


def cap_rich_sky(nodes, lin_small, chroma_min=None):
    from .engine import opponent
    y, hue, ch = (np.asarray(a) for a in opponent(_grade_working([], lin_small))[:3])
    top = np.zeros_like(hue, bool)
    top[: hue.shape[0] // 3] = True
    out, problems = [], []
    for nd in nodes:
        if nd["op"] != "hue_vs_sat":
            out.append(nd)
            continue
        pts = []
        for p in nd["points"]:
            p = list(p)
            width = p[2] if len(p) > 2 else 45.0
            fam = (np.abs((hue - p[0] + 180.0) % 360.0 - 180.0) <= width / 2) & (ch > 0.005)
            sky = bool(fam.sum() >= 0.05 * fam.size and fam[top].sum() >= SKY_RICH_TOP_SHARE * fam.sum()
                       and float(np.median(y[fam])) >= SKY_LUMA_MIN)
            if chroma_min is not None and not sky:   # JPEG input: a sky need not sit on top (a tilted frame)
                sky = bool(fam.mean() >= SKY_ANY_SHARE and float(np.median(y[fam])) >= SKY_LUMA_MIN
                           and 290.0 <= p[0] <= 360.0)
            area = fam & top if (fam & top).sum() >= 0.2 * max(fam.sum(), 1) else fam
            med_c = float(np.median(ch[area])) if area.any() else 0.0
            med_h = float(np.median(hue[area])) if area.any() else 0.0
            grey_cyan = med_h < V12_SKY_HUE_MAX and med_c < CLEAR_SKY_CHROMA
            limit_c = SKY_RICH_CHROMA if chroma_min is None else chroma_min
            if sky and med_c >= limit_c and not (chroma_min is not None and grey_cyan) and p[1] > SKY_RICH_SAT:
                problems.append(f"hue_vs_sat at {p[0]:.0f}: x{p[1]:g} limited to x{SKY_RICH_SAT:g} (an already rich sky)")
                p[1] = SKY_RICH_SAT
            pts.append(p)
        out.append({**nd, "points": pts})
    return out, problems


HUE_MOVE_MAX = 5.0        # Cierra hue degrees, for a colour family that is not a sky in the top third
SKY_TOP_SHARE = 0.6       # share of the family's coloured pixels in the top third of the frame
SKY_LUMA_MIN = 0.45       # their median ACEScct luma (a sky is bright)
CLEAR_SKY_CHROMA = 0.05   # a sky family already this clean (median opponent chroma) is kept: clear blue skies measured
                          # 0.058-0.061, grey / dusk / hazy ones 0.019-0.040 (6 photos)


def guard_hue_moves(nodes, lin_small):
    """-> (nodes, problems). hue_vs_hue points that move a colour family by more than HUE_MOVE_MAX are clamped unless
    the family's pixels are a sky (mostly in the top third and bright). Small separating shifts pass untouched."""
    from .engine import opponent
    y, hue, ch = (np.asarray(a) for a in opponent(_grade_working([], lin_small))[:3])
    h = hue.shape[0]
    top = np.zeros_like(hue, bool)
    top[: h // 3] = True
    out, problems = [], []
    for nd in nodes:
        if nd["op"] != "hue_vs_hue":
            out.append(nd)
            continue
        pts = []
        for p in nd["points"]:
            p = list(p)
            if abs(p[1]) > HUE_MOVE_MAX:
                width = p[2] if len(p) > 2 else 40.0
                d = np.abs((hue - p[0] + 180.0) % 360.0 - 180.0)
                fam = (d <= width / 2) & (ch > 0.015)
                sky = bool(fam.sum() >= 0.005 * fam.size and fam[top].sum() >= SKY_TOP_SHARE * fam.sum()
                           and float(np.median(y[fam])) >= SKY_LUMA_MIN)
                clear = sky and float(np.median(ch[fam])) >= CLEAR_SKY_CHROMA
                if not sky or clear:
                    v = math.copysign(HUE_MOVE_MAX, p[1])
                    why = "already a clear blue sky" if clear else "not a sky in the top third"
                    problems.append(f"hue_vs_hue at {p[0]:.0f}: shift {p[1]:+g} limited to {v:+g} ({why})")
                    p[1] = v
            pts.append(p)
        out.append({**nd, "points": pts})
    return out, problems


COMPACT_KEYS = {"exposure": (-1.0, 1.0, 0.0), "contrast": (1.0, 1.2, 1.1), "shadow_lift": (0.0, 0.04, 0.015),
                "density": (0.0, 0.02, 0.008), "richness": (0.0, 1.0, 0.8), "cast_temperature": (-0.2, 0.2, 0.0),
                "cast_tint": (-0.35, 0.35, 0.0)}


# The fixed schema as JSON Schema, for guided generation (llama.cpp json_schema / grammars, Apple @Generable).
COMPACT_SCHEMA = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "maxLength": 40}, "about": {"type": "string", "maxLength": 160},
        **{k: {"type": "number", "minimum": lo, "maximum": hi} for k, (lo, hi, _) in COMPACT_KEYS.items()},
        "cast_tint": {"type": "number", "enum": [-0.1, 0.0, 0.1]},   # one fixed tint (= CAST_TINT)
        "cast_temperature": {"type": "number", "enum": [-0.1, 0.0, 0.1]},   # one fixed value (= CAST_TEMPERATURE)
        "exposure": {"type": "number", "enum": [0.0, 0.3]},   # one fixed step (= MODEL_EXPOSURE_STEP)
        "objects": {"type": "array", "maxItems": 4, "items": {
            "type": "object",
            "properties": {"hue": {"type": "number", "minimum": 0, "maximum": 360},
                           "sat": {"type": "number", "minimum": 0.6, "maximum": 1.8},
                           "shift": {"type": "number", "minimum": -20, "maximum": 20},
                           "lum": {"type": "number", "minimum": -0.05, "maximum": 0.05}},
            "required": ["hue", "sat", "shift", "lum"]}}},
    "required": ["name", "about", *COMPACT_KEYS, "objects"]}


def out_of_range(g):
    """Count of schema values outside their ranges in a raw reply (before clamping); None if not an object."""
    if not isinstance(g, dict):
        return None
    n = 0
    for k, (lo, hi, _) in COMPACT_KEYS.items():
        try:
            n += not (lo <= float(g.get(k, (lo + hi) / 2)) <= hi)
        except (TypeError, ValueError):
            n += 1
    for o in (g.get("objects") or []):
        for k, lo, hi in (("sat", 0.6, 1.8), ("shift", -20, 20), ("lum", -0.05, 0.05)):
            try:
                n += not (lo <= float(o.get(k, (lo + hi) / 2)) <= hi)
            except (TypeError, ValueError, AttributeError):
                n += 1
    return n


def expand(g, style="today"):
    """The fixed schema (about 25 numbers; small and on-device models can fill it with guided generation) -> nodes.
    Out-of-range numbers are clamped; missing ones take the house default."""
    v = {}
    for k, (lo, hi, dflt) in COMPACT_KEYS.items():
        if style == "v12" and k == "richness":
            dflt = 1.0                                   # v12: the full rich curve unless the reply says otherwise
        try:
            v[k] = _num_clamp(g.get(k, dflt), lo, hi)
        except (TypeError, ValueError):
            v[k] = dflt
    if v["cast_tint"]:   # a model's tint is snapped to the one fixed CAST_TINT
        v["cast_tint"] = math.copysign(CAST_TINT, v["cast_tint"])
    # the model's exposure is one fixed step or none: any positive answer is the step,
    # anything else 0
    v["exposure"] = MODEL_EXPOSURE_STEP if v["exposure"] > 0 else 0.0
    if v["cast_temperature"]:   # the same for the temperature
        v["cast_temperature"] = math.copysign(CAST_TEMPERATURE, v["cast_temperature"])
    nodes = []
    if v["cast_temperature"] or v["cast_tint"]:
        nodes.append({"op": "white_balance", "temperature": v["cast_temperature"], "tint": v["cast_tint"]})
    if abs(v["exposure"]) >= 0.02:
        nodes.append({"op": "exposure", "stops": round(v["exposure"], 3)})
    nodes.append({"op": "contrast", "amount": round(v["contrast"], 3), "pivot": 0.4135884})
    t, dn = v["shadow_lift"], v["density"]
    nodes.append({"op": "curve", "channel": "luma", "points": [[0, round(t, 4)], [0.15, round(0.14 + t * 0.5, 4)],
                  [0.4136, round(0.4136 - dn, 4)], [0.62, 0.63], [0.8, 0.8], [1, 0.94]]})
    objs = [o for o in (g.get("objects") or [])[:4] if isinstance(o, dict) and "hue" in o]
    hh, hs, hl = [], [], []
    for o in objs:
        try:
            hue = float(o["hue"]) % 360
            if style == "v12":   # the object's own width and role; a background set back by default; no idle node
                w = float(_num_clamp(o.get("width", 45), 30, 80))
                lum = o.get("lum") or (-0.035 if o.get("role") == "background" else 0)
                if o.get("shift"):
                    hh.append([hue, _num_clamp(o["shift"], -20, 20), w])
                if lum:
                    hl.append([hue, _num_clamp(lum, -0.05, 0.05), w])
                sat = _num_clamp(o.get("sat", 1.0), 0.6, 1.8)
                if abs(sat - 1.0) >= 0.03:
                    hs.append([hue, sat, w])
                continue
            if o.get("shift"):
                hh.append([hue, _num_clamp(o["shift"], -20, 20), 40])
            if o.get("lum"):
                hl.append([hue, _num_clamp(o["lum"], -0.05, 0.05), 45])
            hs.append([hue, _num_clamp(o.get("sat", 1.0), 0.6, 1.8), 45])
        except (TypeError, ValueError):
            continue
    if hh:
        nodes.append({"op": "hue_vs_hue", "points": hh})
    if hl:
        nodes.append({"op": "hue_vs_lum", "points": hl})
    r = v["richness"]
    rich = [[0, 0], [0.03, 0.058], [0.06, 0.114], [0.1, 0.18], [0.2, 0.325], [0.7, 0.9]]
    nodes.append({"op": "sat_vs_sat", "points": [[a, round(a + (b - a) * r, 4)] for a, b in rich]})
    if hs:
        nodes.append({"op": "hue_vs_sat", "points": hs})
    return nodes


def build_user(desc, note=""):
    note = (note or "").strip()[:500]
    head = f"The user's note: {note}\n\n" if note else "No note from the user.\n\n"
    return head + "Numbers about the photo:\n" + json.dumps(desc, separators=(",", ":"))


# ---------------------------------------------------------------- validation

def _num_clamp(v, lo, hi):
    return float(min(max(float(v), lo), hi))


def sanitize(nodes):
    """-> (nodes, problems). Drops unknown ops and masks, clamps values to the house bounds, rejects malformed
    nodes. A grade with no usable node is a problem, not an empty grade."""
    problems, out = [], []
    if not isinstance(nodes, list):
        return [], ["nodes is not a list"]
    for i, nd in enumerate(nodes[:MAX_NODES]):
        if not isinstance(nd, dict) or nd.get("op") not in ALLOWED:
            problems.append(f"node {i}: op not allowed ({nd.get('op') if isinstance(nd, dict) else nd!r})")
            continue
        nd = {k: v for k, v in nd.items() if k not in ("mask", "mix", "key", "name", "label")}
        op = nd["op"]
        for (o, k), (lo, hi) in CLAMP.items():
            if o == op and k in nd:
                v = _num_clamp(nd[k], lo, hi)
                if v != nd[k]:
                    problems.append(f"node {i}: {op}.{k} clamped to {v}")
                nd[k] = v
        if op in ("hue_vs_hue", "hue_vs_sat", "hue_vs_lum"):
            lim = {"hue_vs_hue": (-30, 30), "hue_vs_sat": (0.5, 1.8), "hue_vs_lum": (-0.06, 0.06)}[op]
            pts = []
            for p in nd.get("points", []):
                p = list(p)[:3]
                if len(p) < 2:
                    continue
                p[0] = float(p[0]) % 360
                p[1] = _num_clamp(p[1], *lim)
                if len(p) == 3:
                    p[2] = _num_clamp(p[2], 20, 90)
                pts.append(p)
            nd["points"] = pts
            if not pts:
                problems.append(f"node {i}: {op} without points, dropped")
                continue
        if op == "wheels":
            for k in ("lift", "gamma", "gain", "offset"):
                if k in nd:
                    nd[k] = [_num_clamp(v, -0.05, 0.05) for v in nd[k]]
        if op == "curve":
            nd["channel"] = "luma"
        if op == "contrast":
            nd["pivot"] = 0.4135884
        out.append(nd)
    if len(nodes) > MAX_NODES:
        problems.append(f"{len(nodes)} nodes, kept {MAX_NODES}")
    return out, problems


def program_text(nodes, name="auto"):
    lines = ["cierra 0.1", f'name "{name}"', "input linear_rec709", "output aces2(display: srgb)"]
    ids = []
    for i, d in enumerate(nodes):
        args = ", ".join(f"{k}: {v if isinstance(v, str) else json.dumps(v)}" for k, v in d.items() if k != "op")
        lines.append(f"node n{i} = {d['op']}({args})")
        ids.append(f"n{i}")
    if ids:
        lines.append("graph " + " -> ".join(ids))
    return "\n".join(lines) + "\n"


def parse_reply(text):
    """The first JSON object in the reply -> dict, or raise ValueError."""
    m = re.search(r"\{.*\}", text or "", re.S)
    if not m:
        raise ValueError("no JSON object in the reply")
    return json.loads(m.group(0))


# ---------------------------------------------------------------- film-out version

def _veil_curves(amount, tint):
    xs = [-0.1, 0.0, 0.04, 0.08, 0.12, 0.16, 0.2, 0.25, 0.3, 0.36, 0.4136, 0.5, 0.6, 0.75, 0.95, 1.3]
    out = []
    for ch, t in zip(("red", "green", "blue"), tint):
        ys = C.acescct_encode((C.acescct_decode(np.array(xs)) + amount * 0.18 * t) / (1 + amount))
        out.append({"op": "curve", "channel": ch, "points": [[x, round(float(y), 5)] for x, y in zip(xs, ys)]})
    return out


def matte_as_curves(black=0.15, white=4.6, knee=2.5, ink=(1.04, 1.0, 0.97), paper=(1.03, 1.0, 0.93)):
    """The matte op in ops the film-print route accepts: per-channel curves (ink black), a luma curve (paper white),
    per-channel curves (paper tint). Within ~0.7 dE00 of the op."""
    m = GREY + white / 17.52
    k = m - knee / 17.52
    xs = [0.0, k - 0.1, k - 0.03, k - 0.01, k] + [k + (1.6 - k) * t for t in (0.02, 0.05, 0.1, 0.17, 0.26, 0.38, 0.55,
                                                                           0.75, 1.0)]
    xs = [x for x in xs if x <= 1.5]
    ys = [x if x <= k else k + (m - k) * ((x - k) / (m - k)) / (1 + (x - k) / (m - k)) for x in xs]
    ceiling = {"op": "curve", "channel": "luma", "points": [[round(x, 5), round(y, 5)] for x, y in zip(xs, ys)]}

    def ss(e0, e1, x):
        t = min(max((x - e0) / (e1 - e0), 0.0), 1.0)
        return t * t * (3 - 2 * t)
    px = [0.0, GREY - 0.05, GREY - 0.01, GREY, GREY + 0.02, GREY + 0.04, GREY + 0.08, GREY + 0.12, GREY + 0.16,
          GREY + 0.2, GREY + 0.24, m, m + 0.3, 1.5]
    # the language's curve range is [-0.2, 1.5]: the paper tint's last point (x 1.5, red paper 1.03) can come out at
    # 1.50243; clamped here as the checker and the matte table already do
    tint = [{"op": "curve", "channel": ch,
             "points": [[round(x, 5), round(min(max(x + math.log2(p) / 17.52 * ss(GREY, m, x), -0.2), 1.5), 5)]
                        for x in px]}
            for ch, p in zip(("red", "green", "blue"), paper) if p != 1]
    return _veil_curves(black, ink) + [ceiling] + tint


def filmout_nodes(master_nodes, sky_desat=None):
    # Defaults from film-out proofs (film-out = stray light only): 15 grades landed with colour 0.79-0.97 of the
    # grade, whites +1..+5 L*, blacks +0..+5 L* (the scanner's 1 % stray light), so the lift is 0.025 (0.04 without
    # the scanner stage).
    base = [d for d in master_nodes if d["op"] != "matte"]
    sky = [{"op": "hue_vs_sat", "points": [[340, sky_desat, 90]]}] if sky_desat else []
    return base + sky + [{"op": "hue_vs_hue", "points": [[182, 4, 35], [335, 8, 60]]},
                         {"op": "contrast", "amount": 0.75, "pivot": 0.4135884},
                         {"op": "saturation", "amount": 0.9}, {"op": "wheels", "master_lift": 0.025}] + matte_as_curves()


# ---------------------------------------------------------------- the print-scan tail
# The product applies the film look to the FINISHED print as the lab scanner sees it, not to scene light recorded
# by a film recorder. The film-out tail above (contrast x0.75, saturation x0.9, lift, matte black 0.15) suits
# the recorder route, where the print adds its contrast back; on the print scan it takes the contrast out twice
# (blacks floored near L* 22, L* sd x0.6).
# print_tail="print_scan": the master's own nodes plus the light display matte (MATTE, black 0.05) as curves; no
# x0.75 / x0.9 / lift and no recorder sky check. Default "filmout".
PRINT_TAILS = ("filmout", "print_scan")


def print_scan_nodes(master_nodes):
    """The program for a grade applied to the print scan: the master without its matte op, then MATTE as curves."""
    base = [d for d in master_nodes if d["op"] != "matte"]
    return base + matte_as_curves(MATTE["black"], MATTE["white"], MATTE["knee"], MATTE["ink"], MATTE["paper"])


def print_finish(lin):
    """(3, H, W) display-linear print light -> sRGB code values (the product's display for a film look, without its
    soft clip near the gamut edge). The gates' finish when the host passes a print preview and no finish of its own."""
    x = np.clip(np.asarray(lin, np.float64), 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


# The colour ceiling (print route): the master's rich colour curves were written for ACES 2.0, which compresses
# saturated colour; on the print scan the strongest colours can go neon (a brick wall: CIELAB C p90 78.5, p99
# 92.7). The reference grades sit at C p90 13-63 and p99 17-70.5 (most 42-60). The ceiling is one sat_vs_sat
# roll-off (identity to a knee, then a soft limit CEIL_SOFT above it) with the knee set as HIGH as still reaches
# C p90 <= CEIL_P90 and p99 <= CEIL_P99 on the print: the knee is searched on the measured result, because
# opponent chroma maps to CIELAB chroma very differently by hue (a blue sky capped at the knee a mid-colour band
# suggested still read C 80).
CEIL_P90, CEIL_P99, CEIL_SOFT = 56.0, 65.0, 0.15


def _lab_chroma(code):
    """Per-pixel CIELAB chroma (H, W) of (3, H, W) sRGB display code values."""
    c = np.clip(np.asarray(code, np.float64), 0, 1)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = np.tensordot(m, lin, 1) / np.array([0.95047, 1.0, 1.08883])[:, None, None]
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return np.hypot(500 * (f[0] - f[1]), 200 * (f[1] - f[2]))


def _chroma_pct(code, qs):
    """CIELAB chroma percentiles of (3, H, W) sRGB display code values."""
    ch = _lab_chroma(code)
    return [float(np.percentile(ch, q)) for q in qs]


def _rolloff(k, lim, top=1.0):
    """sat_vs_sat points: identity to the knee k, then k + (lim - k) * tanh((c - k) / (lim - k)) (slope 1 at k)."""
    xs = [0.0, k] + [k + (top - k) * t for t in (0.04, 0.1, 0.2, 0.35, 0.55, 0.8, 1.0)] + ([1.0] if top < 1.0 else [])
    out = []
    for x in xs:   # x must rise strictly after rounding (a knee close to the top can make two equal x)
        pt = [round(x, 4), round(x if x <= k else k + (lim - k) * math.tanh((x - k) / (lim - k)), 4)]
        if not out or pt[0] > out[-1][0]:
            out.append(pt)
    return out


def colour_ceiling(master, print_small, p90_max=None, p99_max=None):
    """-> (nodes, record). The master with one sat_vs_sat roll-off before its matte when the graded print's strongest
    colours pass the ceiling (print route; needs _FINISH set to the print's finish), else the master unchanged."""
    from .engine import opponent
    P90, P99 = (CEIL_P90 if p90_max is None else p90_max), (CEIL_P99 if p99_max is None else p99_max)
    base = [d for d in master if d["op"] != "matte"]
    matte = [d for d in master if d["op"] == "matte"]
    p90, p99 = _chroma_pct(_display(master, print_small), (90, 99))
    rec = {"c_p90": round(p90, 1), "c_p99": round(p99, 1), "applied": False}
    if p90 <= P90 and p99 <= P99:
        return master, rec
    ch = np.asarray(opponent(_grade_working(base, print_small))[2]).ravel()
    top = min(1.0, max(float(ch.max()), 0.04))

    def at(k):
        nd = base + [{"op": "sat_vs_sat", "points": _rolloff(k, k * (1 + CEIL_SOFT), top)}] + matte
        a, b = _chroma_pct(_display(nd, print_small), (90, 99))
        return nd, a, b
    lo, hi = 0.02, top               # the knee: lower = stronger; the highest that meets both
    best = at(lo)
    for _ in range(12):
        mid = (lo + hi) / 2
        nd, a, b = at(mid)
        if a <= P90 and b <= P99:
            best, lo = (nd, a, b), mid
        else:
            hi = mid
    nd, a, b = best
    k = lo
    # an unreachable ceiling (even the strongest knee leaves p90 or p99 over) is reported, not hidden:
    # reached checks BOTH percentiles on the returned grade; the roll-off itself is unchanged
    rec.update(applied=nd != master, knee=round(k, 4), limit=round(k * (1 + CEIL_SOFT), 4), c_p90_after=round(a, 1),
               c_p99_after=round(b, 1), reached=bool(a <= P90 and b <= P99))
    return nd, rec


def _grade_working(nodes, lin_small, out="acescct"):
    from . import load
    from .engine import grade_working
    nd = [dict(d) for d in nodes]
    for d in nd:
        if d["op"] == "curve":
            d["points"] = [p for p in d["points"] if -0.2 <= p[0] <= 1.5 and -0.2 <= p[1] <= 1.5]
    prog = load(program_text(nd).replace("output aces2(display: srgb)", f"output {out}()"))
    return np.asarray(grade_working(np.asarray(C.to_working(lin_small.transpose(2, 0, 1))), prog))


def sky_red(nodes, lin_small):
    """p10 of the red channel (scene-linear Rec.709, after the grade) over the blue-sky pixels of the top third, or
    None when there is no blue sky."""
    g = _grade_working(nodes, lin_small)
    lin = np.asarray(C.from_working(g)).transpose(1, 2, 0)
    top = lin[:lin.shape[0] // 3].reshape(-1, 3)
    blue = top[(top[:, 2] > top[:, 0] * 1.3) & (top[:, 2] > 0.1)]
    if len(blue) < 0.2 * len(top):
        return None
    return float(np.percentile(blue[:, 0], 10))


# ---------------------------------------------------------------- the rules driver (no network)

def rules_grade(desc):
    """A deterministic grade from the description, following the same house style; the offline mode."""
    mav = desc.get("midtone_average") or {}
    magenta = 30 <= mav.get("hue", 0) <= 90 and mav.get("chroma", 0) > 0.012
    # Exposure is left to auto_exposure (its aim is relative to the plain picture); a cast gets only its fixed
    # hue_vs_sat pull-back, no tint.
    nodes = []
    if magenta:  # a camera cast (no wash, but casts come out)
        nodes.append({"op": "hue_vs_sat", "points": [[float(mav["hue"]), 0.5, 45]]})
    nodes += [{"op": "contrast", "amount": 1.1, "pivot": 0.4135884},
              {"op": "curve", "channel": "luma", "points": [[0, 0.02], [0.15, 0.15], [0.4136, 0.405], [0.62, 0.63],
                                                             [0.8, 0.8], [1, 0.94]]}]
    bins = sorted(desc["hue_bins"], key=lambda b: -b["share"])[:3]
    hs, hl, hh = [], [], []
    for b in bins:
        hue = b["hue_from"] + 7.5
        hs.append([hue, 1.25, 40])
        if 185 <= hue <= 230:
            hl.append([hue, -0.02, 45])          # foliage: set back
        if 160 <= hue < 185:
            hh.append([hue, 6, 35])              # yellow-green: toward green
        if 290 <= hue < 330:
            hh.append([hue, 10, 50])             # cyan sky: toward blue
    if hh:
        nodes.append({"op": "hue_vs_hue", "points": hh})
    if hl:
        nodes.append({"op": "hue_vs_lum", "points": hl})
    nodes.append({"op": "sat_vs_sat", "points": [[0, 0], [0.03, 0.058], [0.06, 0.114], [0.1, 0.18], [0.2, 0.325],
                                                 [0.7, 0.9]]})
    if hs:
        nodes.append({"op": "hue_vs_sat", "points": hs})
    return {"name": "Auto (rules)", "about": "house-style grade from the photo's numbers, no model", "nodes": nodes}


# ---------------------------------------------------------------- the generator

_FINISH = [None]   # set per call by generate(): the route's own finish(lin (3, H, W)) -> display code, or None (ACES 2.0)
_WHITE_FINISH = [None]   # the print's white finish (display code -> display code, .white / .knee), applied
                         # LAST by _display when set (gate_print only; None = none)
_PLAIN_FINISH = [None]   # film route: the UNGRADED film's own path (the plain table: yellow step on, no
                         # matte) as the reference the film-route holds measure moves from; None = empty program via _FINISH


class PreviewFinish:
    """A print-emulation preview used as the generator's finish (grade THROUGH the print, as a colourist does).
    preview(lin (3, H, W) linear Rec.709 graded scene light) -> display code; the matte is applied LAST, on the
    display picture, as the film renders do (a 33^3 table of the matte through ACES 2.0)."""
    matte_last = True

    def __init__(self, preview):
        self.preview = preview

    def __call__(self, lin):
        return self.preview(lin)


_MATTE_TABLES = {}


def _matte_display_table(matte):
    """33^3 display-code table of the matte (matte_as_curves, checker clamp) through ACES 2.0, r slowest; cached."""
    key = json.dumps({k: matte[k] for k in ("black", "white", "knee", "ink", "paper")}, sort_keys=True)
    if key not in _MATTE_TABLES:
        from . import load
        from .engine import grade_working
        n = 33
        g = np.linspace(0, 1, n)
        r, gg, b = np.meshgrid(g, g, g, indexing="ij")
        grid = np.stack([r, gg, b]).reshape(3, n * n, n)
        code = np.asarray(C.aces2_inverse(np.ascontiguousarray(grid)), dtype=np.float64)
        mn = matte_as_curves(matte["black"], matte["white"], matte["knee"], matte["ink"], matte["paper"])
        for d in mn:
            if d.get("op") == "curve":
                d["points"] = [[q[0], min(max(q[1], -0.2), 1.5)] for q in d["points"]]
        out = np.clip(np.asarray(C.aces2_display(grade_working(code, load(program_text(mn))))), 0, 1)
        _MATTE_TABLES[key] = out.reshape(3, n, n, n)
    return _MATTE_TABLES[key]


def _apply_display_table(tab, code):
    """Trilinear lookup of a (3, n, n, n) display table (r slowest) on (3, H, W) display code."""
    n = tab.shape[1]
    x = np.clip(code, 0, 1) * (n - 1)
    i0 = np.minimum(np.floor(x).astype(int), n - 2)
    f = x - i0
    out = 0
    for dr in (0, 1):
        for dg in (0, 1):
            for db in (0, 1):
                w = (f[0] if dr else 1 - f[0]) * (f[1] if dg else 1 - f[1]) * (f[2] if db else 1 - f[2])
                out = out + w * tab[:, i0[0] + dr, i0[1] + dg, i0[2] + db]
    return out


def _display(nodes, lin_small):
    """(3, H, W) display code values of the graded preview: through ACES 2.0, or through the route's finish; then the
    white finish when one is set (last, after the matte)."""
    code = _display_core(nodes, lin_small)
    if _WHITE_FINISH[0] is None:
        return code
    return np.clip(np.asarray(_WHITE_FINISH[0](code), np.float64), 0, 1)


def _display_core(nodes, lin_small):
    from . import load
    from .engine import render
    x = lin_small.transpose(2, 0, 1)
    if _FINISH[0] is None:
        return np.clip(np.asarray(render(load(program_text(nodes)), x)), 0, 1)
    nd = [d for d in nodes if d["op"] != "matte"]
    matte = next((d for d in nodes if d["op"] == "matte"), None)
    if getattr(_FINISH[0], "matte_last", False):     # print preview: grade -> preview -> the matte on the display
        lin = np.asarray(C.from_working(_grade_working(nd, lin_small)))
        code = np.clip(_call_finish(_FINISH[0], lin), 0, 1)
        return np.clip(_apply_display_table(_matte_display_table(matte), code), 0, 1) if matte else code
    if matte:
        nd = nd + matte_as_curves(matte["black"], matte["white"], matte["knee"], matte["ink"], matte["paper"])
    g = _grade_working(nd, lin_small)
    lin = np.asarray(C.from_working(g))
    return np.clip(_call_finish(_FINISH[0], lin), 0, 1)


class PlainImage:
    """The ungraded film picture itself (display code, (H, W, 3) uint8 or float 0..1) as the film route's plain
    reference: called like a finish, it returns the picture box-resized to the frame it is asked for (a stored render
    of the ungraded film, the exact start of the gate's moves)."""
    def __init__(self, img):
        a = np.asarray(img)
        self.img = a.astype(np.float64) / 255 if a.dtype == np.uint8 else np.asarray(a, np.float64)

    def __call__(self, lin):
        from PIL import Image
        h, w = np.asarray(lin).shape[-2:]
        im = Image.fromarray((np.clip(self.img, 0, 1) * 255 + 0.5).astype(np.uint8))
        if im.size != (w, h):
            im = im.resize((w, h), Image.BOX)
        return (np.asarray(im, np.float64) / 255).transpose(2, 0, 1)


def _plain_display(lin_small):
    """(3, H, W) display code of the UNGRADED picture as the film gate's reference sees it: the plain film path
    (_PLAIN_FINISH, no grade, no matte) when set on the film route, else the empty program through _display."""
    if _PLAIN_FINISH[0] is not None and getattr(_FINISH[0], "matte_last", False):
        return np.clip(_call_finish(_PLAIN_FINISH[0], np.clip(np.asarray(lin_small, np.float64), 0, None).transpose(2, 0, 1)), 0, 1)
    return _display([], lin_small)


def _call_finish(finish, lin):
    """Call the route's finish with numpy; if it wants torch, give it a float32
    tensor and bring the result back to numpy."""
    try:
        out = finish(lin)
    except (TypeError, AttributeError):
        import torch
        out = finish(torch.from_numpy(np.ascontiguousarray(lin, dtype=np.float32)))
    if hasattr(out, "detach"):
        out = out.detach().cpu().numpy()
    return np.asarray(out, dtype=np.float64)


def _damage(lin_small, nodes):
    from . import qc
    return qc.damage(_display([], lin_small), _display(nodes, lin_small))["flags"]


def _display_p50(lin_small, nodes, q=50):
    y = _display(nodes, lin_small)
    return float(np.percentile(0.2126 * y[0] + 0.7152 * y[1] + 0.0722 * y[2], q))


LIFT_OVER_PLAIN = 0.04   # the hand grades sat +0.01..+0.09 (median +0.04) above Plain print's display median


def auto_exposure(lin_small, nodes, lift=None):
    """Set the grade's exposure so its display median sits LIFT_OVER_PLAIN above Plain print's (the hand grades'
    habit; model and rules grades came out ~0.03 darker than plain). -> (nodes, stops added)."""
    # the lift is fixed
    if lift is None:
        lift = LIFT_OVER_PLAIN
    target = _display_p50(lin_small, [dict(MATTE)]) + lift
    base = [d for d in nodes if d["op"] != "exposure"]
    e0 = next((float(d["stops"]) for d in nodes if d["op"] == "exposure"), 0.0)
    lo, hi = max(-1.0, e0 - 0.3), min(1.0, e0 + 0.5)   # a nudge toward the hand habit, not a re-exposure
    e = min(max(e0, lo), hi)
    for _ in range(7):  # bisection on a monotone function, 256 px renders
        cur = _display_p50(lin_small, [{"op": "exposure", "stops": e}] + base + [dict(MATTE)])
        if abs(cur - target) < 0.004:
            break
        if cur < target:
            lo = e
        else:
            hi = e
        e = (lo + hi) / 2
    e = round(e, 3)
    return [{"op": "exposure", "stops": e}] + base, round(e - e0, 3)


MIDS_BELOW_MAX = 0.004     # the reference grades never move the display median below the plain picture by more


def hold_mids(master, small, matte, frame=None):
    """-> (master, record). Style v12 RAW: a grade whose display median sits more than MIDS_BELOW_MAX under the plain
    picture's (contrast / curves pulling the mids down; screen measure) gets just enough exposure to come back to
    it; the lift stops short of anything the damage gate would block. Never darkens."""
    meas = (lambda nd: _screen_p50(nd, frame)) if frame is not None else (lambda nd: _display_p50(small, nd))
    floor = meas([]) - MIDS_BELOW_MAX   # the plain picture without a matte
    now = meas(master)
    rec = {"p50": round(now, 4), "plain_minus": round(floor, 4), "applied": False}
    if now >= floor:
        return master, rec
    e0 = next((float(d["stops"]) for d in master if d["op"] == "exposure"), 0.0)

    def at(e):
        return [{"op": "exposure", "stops": round(e, 3)}] + [d for d in master if d["op"] != "exposure"]
    lo, hi = e0, e0 + 0.75
    if meas(at(hi)) < floor:
        lo = hi
    else:
        for _ in range(8):
            mid = (lo + hi) / 2
            if meas(at(mid)) < floor:
                lo = mid
            else:
                hi = mid
        lo = hi
    while lo > e0 and _blocking(_damage(small, at(lo))):
        lo = max(e0, lo - 0.05)
    out = at(lo)
    rec.update(applied=lo > e0, stops_added=round(lo - e0, 3), p50_after=round(meas(out), 4))
    return (out if lo > e0 else master), rec


MOVES_SPREAD_GAIN_MAX = 1.5   # the largest aimed hue_vs_sat boost of the v12 reference grades
MOVES_RICH_MAX = 1.3          # the rich curve's strength may rise to this when saturation is short
MOVES_MIN_WEIGHT = 0.02       # a colour family needs this share of the saturation weight to get a boost
SPREAD_ROT_MAX = 16.0      # the largest hue_vs_hue rotation of a family in the reference grades ([300, 16, 70])
SPREAD_ROT_MIN_W = 0.05    # a secondary family needs this share of the saturation weight
SPREAD_ROT_TOL = 0.002     # rotate only when the spread is short by more than this (reference grades sit on the target)


def _screen_moves(nodes, frame, plain=False):
    """(sat, hue_spread) of the display picture on the screen measure: 8-bit, BOX to SCREEN_PX; sat = mean HSV
    saturation over pixels with max > 0.05; hue_spread = 1 - |saturation-weighted mean hue vector|. Also the six
    sector weights R, Y, G, C, B, M."""
    from PIL import Image
    fr = np.clip(np.asarray(frame, np.float64), 0, None)
    d = np.clip(_plain_display(fr) if plain else _display(nodes, fr), 0, 1)
    q = (np.floor(d * 255 + 0.5)).astype(np.uint8).transpose(1, 2, 0)
    im = Image.fromarray(q)
    sc = SCREEN_PX / max(im.size)
    if sc < 1:
        im = im.resize((round(im.width * sc), round(im.height * sc)), Image.BOX)
    a = np.asarray(im, dtype=np.float64) / 255
    mx, mn = a.max(2), a.min(2)
    ok = mx > 0.05
    sat = np.where(ok, (mx - mn) / np.maximum(mx, 1e-6), 0.0)
    r, g, b = a[..., 0], a[..., 1], a[..., 2]
    h = np.arctan2(np.sqrt(3) * (g - b), 2 * r - g - b)
    w = sat * ok
    vec = np.hypot((w * np.cos(h)).sum(), (w * np.sin(h)).sum()) / max(w.sum(), 1e-9)
    sector = ((np.degrees(h) + 30) % 360 // 60).astype(int)
    weights = [float(w[sector == k].sum() / max(w.sum(), 1e-9)) for k in range(6)]
    return float(sat[ok].mean()) if ok.any() else 0.0, float(1 - vec), weights


def _family_opponent_hue(master, small, sector):
    """Cierra opponent hue (degrees) of the pixels whose DISPLAY hue falls in one of the six hue sectors."""
    from .engine import opponent
    d = np.clip(_display(master, small), 0, 1)
    r, g, b = d
    h = np.arctan2(np.sqrt(3) * (g - b), 2 * r - g - b)
    sec = ((np.degrees(h) + 30) % 360 // 60).astype(int)
    _, oh, ch = (np.asarray(v) for v in opponent(_grade_working([x for x in master if x["op"] != "matte"], small))[:3])
    m = (sec == sector) & (ch > 0.01)
    if m.sum() < 20:
        return None
    wt = ch[m]
    return float(np.degrees(np.arctan2((np.sin(np.radians(oh[m])) * wt).sum(), (np.cos(np.radians(oh[m])) * wt).sum())) % 360)


def hold_moves(master, small, frame, target):
    """-> (master, record). Film route only (a PreviewFinish is the finish): the grade's MOVES against the preview of the
    ungraded scene are brought up to `target` = {"sat": min move, "hue_spread": min move} when short. Saturation
    first: the rich curve's strength (up to MOVES_RICH_MAX). Then separation: aimed hue_vs_sat boosts on the colour
    families that sit FAR from the picture's mean hue (more than 90 deg; boosting families next to the dominant one
    pulls colours together), up to MOVES_SPREAD_GAIN_MAX. Only shortfalls are lifted; nothing is pulled back. The
    colour ceiling runs after this (generate)."""
    rec = {"applied": False}
    if target is None or not getattr(_FINISH[0], "matte_last", False):
        return master, rec
    s0, h0, _ = _screen_moves([], frame, plain=True)

    def moves(nodes):
        s1, h1, wts = _screen_moves(nodes, frame)
        return s1 - s0, h1 - h0, wts
    ds, dh, wts = moves(master)
    rec.update(sat_move=round(ds, 4), spread_move=round(dh, 4), target=target)
    out = master

    def is_rich(d):     # the rich curve lifts chroma (y >= x everywhere); a ceiling roll-off (y < x) is left alone
        return d["op"] == "sat_vs_sat" and all(y >= x - 1e-9 for x, y in d["points"])
    tol = SPREAD_ROT_TOL      # lift only a real shortfall: reference grades sit ON the targets
    if ds < target.get("sat", -9) - tol and any(is_rich(d) for d in out):
        base = out

        def richer(k):
            return [{**d, "points": [[x, round(min(max(x + (y - x) * k, x), 1.0), 4)] for x, y in d["points"]]} if is_rich(d) else d
                    for d in base]
        lo, hi = 1.0, MOVES_RICH_MAX
        if moves(richer(hi))[0] < target["sat"]:
            lo = hi
        else:
            for _ in range(7):
                mid = (lo + hi) / 2
                if moves(richer(mid))[0] >= target["sat"]:
                    hi = mid
                else:
                    lo = mid
            lo = hi
        out = richer(lo)
        rec["rich_strength"] = round(lo, 3)
    ds, dh, wts = moves(out)
    if dh < target.get("hue_spread", -9) - tol:
        centres = [k * 60.0 for k in range(6)]          # six sectors R, Y, G, C, B, M (display hue, 0 = red)
        mx = sum(w * np.cos(np.radians(c)) for w, c in zip(wts, centres))
        my = sum(w * np.sin(np.radians(c)) for w, c in zip(wts, centres))
        mean = float(np.degrees(np.arctan2(my, mx)) % 360)
        far = [k for k in range(6) if wts[k] >= MOVES_MIN_WEIGHT and abs((centres[k] - mean + 180) % 360 - 180) > 90]
        far = sorted(far, key=lambda k: -wts[k])[:2]
        hues = [(k, h) for k, h in ((k, _family_opponent_hue(out, small, k)) for k in far) if h is not None]
        rec["mean_display_hue"] = round(mean, 1)
        if hues:
            base = out
            i = next((k for k, d in enumerate(base) if d["op"] == "matte"), len(base))

            def boosted(gain):
                return base[:i] + [{"op": "hue_vs_sat", "points": [[round(h, 1), round(gain, 3), 45.0] for _, h in hues]}] + base[i:]
            lo, hi = 1.0, MOVES_SPREAD_GAIN_MAX
            if moves(boosted(hi))[1] < target["hue_spread"]:
                lo = hi
            else:
                for _ in range(7):
                    mid = (lo + hi) / 2
                    if moves(boosted(mid))[1] >= target["hue_spread"]:
                        hi = mid
                    else:
                        lo = mid
                lo = hi
            cand = boosted(lo)
            if moves(cand)[1] > dh:                     # keep it only if it really separates
                out = cand
                rec.update(spread_families=[["RYGCBM"[k], round(h, 1)] for k, h in hues], spread_gain=round(lo, 3))
            else:
                rec["spread_boost_rejected"] = True
        else:
            rec["spread_no_far_family"] = True
    ds2, dh2, _ = moves(out)
    rec.update(applied=out != master, sat_move_after=round(ds2, 4), spread_move_after=round(dh2, 4),
               reached=ds2 >= target.get("sat", -9) and dh2 >= target.get("hue_spread", -9))
    return out, rec




def hold_spread_rotate(master, small, frame, target):
    """-> (master, record). Film route only, after hold_moves: when the hue-spread move (hold_moves' measure) is still
    short of target["hue_spread"] by more than SPREAD_ROT_TOL, each secondary colour family (display sector weight >=
    SPREAD_ROT_MIN_W, not the dominant one, not already opposite it) gets one hue_vs_hue point rotating it AWAY from the
    dominant family, bisected up to SPREAD_ROT_MAX, width 35. Kept only when it REACHES the target: a rotation that
    cannot is a recolouring (sand turned yellow-green at 16 deg)."""
    rec = {"applied": False}
    if target is None or "hue_spread" not in target or not getattr(_FINISH[0], "matte_last", False):
        return master, rec
    tgt = target["hue_spread"]
    _, h0, _ = _screen_moves([], frame, plain=True)

    def sp(nodes):
        return _screen_moves(nodes, frame)[1] - h0
    _, h1, w = _screen_moves(master, frame)
    d0 = h1 - h0
    rec["spread_move"] = round(d0, 4)
    if d0 >= tgt - SPREAD_ROT_TOL:
        return master, rec
    dom = int(np.argmax(w))
    hd = _family_opponent_hue(master, small, dom)
    fams = []
    for k in range(6):
        if k == dom or w[k] < SPREAD_ROT_MIN_W or hd is None:
            continue
        hk = _family_opponent_hue(master, small, k)
        if hk is None:
            continue
        rel = (hk - hd + 180) % 360 - 180
        if abs(rel) > 150:
            continue
        fams.append((k, hk, 1.0 if rel >= 0 else -1.0))
    rec.update(dominant="RYGCBM"[dom], families=[["RYGCBM"[k], round(h, 1), int(g)] for k, h, g in fams])
    if not fams:
        return master, rec
    i = next((k for k, d in enumerate(master) if d["op"] == "matte"), len(master))

    def rot(t):
        return master[:i] + [{"op": "hue_vs_hue", "points": [[round(h, 1), round(g * t, 2), 35.0] for _, h, g in fams]}] + master[i:]
    if sp(rot(SPREAD_ROT_MAX)) < tgt:
        rec["not_reached"] = round(sp(rot(SPREAD_ROT_MAX)), 4)
        return master, rec
    lo, hi = 0.0, SPREAD_ROT_MAX
    for _ in range(7):
        mid = (lo + hi) / 2
        if sp(rot(mid)) >= tgt:
            hi = mid
        else:
            lo = mid
    out = rot(hi)
    rec.update(applied=True, shift=round(hi, 2), spread_move_after=round(sp(out), 4))
    return out, rec


SKY_DAY_P50 = 0.30   # day skies only (night skies are dark noise; the phone's is near black)
SKY_TOUCH_TOP = 0.5   # share of the sky mask in regions touching the picture's top edge (a real outdoor sky)
SKY_SMOOTH_L = 8.0    # median local (5 px) L* std inside the mask: sky is smooth (test skies <= 5.5; a bluish wall
                      # strip 13.4, a blue object 9.2 - neither is a sky)
SKY_MIN_FRAC = 0.04   # sky mask share of the FRAME (10 % of the top 40 %): an indoor bluish wall strip read 6-9 % of
                      # the top on the preview and 4.97 % on film; every real day sky of the test set is 48 %+


def _sky_mask_lab(code):
    """Sky pixels on a display picture (3, H, W): top 40 %, CIELAB hue 200-300, C > 8."""
    L, a, b = _lab(code)
    C = np.hypot(a, b)
    h = np.degrees(np.arctan2(b, a)) % 360
    m = (h > 200) & (h < 300) & (C > 8)
    m[int(m.shape[0] * 0.4):] = False
    return m


def _outdoor_sky(master, small, rec):
    """-> (mask, skip reason or None). The day sky on the GRADED preview (top 40 %, CIELAB hue 200-300, C > 8), kept
    only when it is a real outdoor sky: >= SKY_MIN_FRAC of the frame, >= SKY_TOUCH_TOP of it in regions that touch
    the top edge, median local L* std <= SKY_SMOOTH_L. Writes touch_top / sky_L_std into rec."""
    g = _display(master, small)
    m = _sky_mask_lab(g)
    if m.mean() >= SKY_MIN_FRAC:
        from scipy import ndimage
        lab_, _ = ndimage.label(m)
        top = np.unique(lab_[0][lab_[0] > 0])
        touch = float(np.isin(lab_, top).sum() / m.sum()) if top.size else 0.0
        Lg = _lab(g)[0]
        mu = ndimage.uniform_filter(Lg, 5)
        sd = np.sqrt(np.maximum(ndimage.uniform_filter(Lg * Lg, 5) - mu * mu, 0))
        smooth = float(np.median(sd[m]))
        rec.update(touch_top=round(touch, 3), sky_L_std=round(smooth, 2))
        if touch < SKY_TOUCH_TOP or smooth > SKY_SMOOTH_L:
            return m, "not an outdoor sky"
    if m.mean() < SKY_MIN_FRAC:
        return m, "no sky"
    return m, None


def hold_sky_hue(master, small, hue_max):
    """-> (master, record). Film route only (a PreviewFinish): a day sky whose display hue (CIELAB, mean colour) is more
    violet than `hue_max` (the most violet reference sky through the film) is rotated back with one hue_vs_hue point
    at the sky's own opponent hue (bisected). Only skies past the limit move; chroma is not added (it drifts violet).
    `hue_max` may be a pair (low, high), the least and most violet reference skies; a sky bluer-cyan than `low` is
    rotated up to it the same way. The sky mask is taken on the GRADED preview (the graded film is what is measured;
    a mask on the plain picture can miss the sky), once, before any rotation."""
    from .engine import opponent
    rec = {"applied": False}
    if hue_max is None or not getattr(_FINISH[0], "matte_last", False):
        return master, rec
    hue_min, hue_max = (float(hue_max[0]), float(hue_max[1])) if isinstance(hue_max, (list, tuple)) else (None, float(hue_max))
    pl = _plain_display(small)
    if float(np.percentile(0.2126 * pl[0] + 0.7152 * pl[1] + 0.0722 * pl[2], 50)) < SKY_DAY_P50:
        rec["skip"] = "night"
        return master, rec
    m, why = _outdoor_sky(master, small, rec)
    if why:
        rec["skip"] = why
        return master, rec

    def hue(nodes):
        L, a, b = _lab(_display(nodes, small))
        return float(np.degrees(np.arctan2(b[m].mean(), a[m].mean())) % 360)
    h0 = hue(master)
    rec["sky_hue"] = round(h0, 1)
    low = hue_min is not None and h0 < hue_min
    if h0 <= hue_max and not low:
        return master, rec
    lim = hue_min if low else hue_max
    _, oh, ch = (np.asarray(v) for v in opponent(_grade_working([d for d in master if d["op"] != "matte"], small))[:3])
    mm = m & (ch > 0.01)
    vy = float((np.sin(np.radians(oh[mm])) * ch[mm]).sum()) if mm.any() else 0.0
    vx = float((np.cos(np.radians(oh[mm])) * ch[mm]).sum()) if mm.any() else 0.0
    if not (np.isfinite(vx) and np.isfinite(vy)) or np.hypot(vx, vy) <= 1e-9:
        # a grey sky (its display blue comes from the finish, no working chroma) has no hue to
        # rotate; atan2(0, 0) = 0 deg would put the rotation on the REDS. Skip, fail closed.
        rec["skip"] = "grey sky: no chroma to rotate"
        return master, rec
    sh = float(np.degrees(np.arctan2(vy, vx)) % 360)
    i = next((k for k, d in enumerate(master) if d["op"] == "matte"), len(master))

    def rot(d):
        return master[:i] + [{"op": "hue_vs_hue", "points": [[round(sh, 1), round(d, 2), 35.0]]}] + master[i:]
    down = hue(rot(-5)) < h0                  # does a negative shift lower the display hue?
    sgn = (1.0 if down else -1.0) if low else (-1.0 if down else 1.0)
    lo, hi = 0.0, 25.0
    for _ in range(9):
        mid = (lo + hi) / 2
        hm = hue(rot(sgn * mid))
        if (hm < lim) if low else (hm > lim):
            lo = mid
        else:
            hi = mid
    out = rot(sgn * hi)
    after = hue(out)
    # the shift is capped at 25 deg; say whether the limit was reached, and "applied" only
    # when the program changed
    reached = (after >= lim - 0.05) if low else (after <= lim + 0.05)
    rec.update(applied=out != master, side="low" if low else "high", shift=round(sgn * hi, 2),
               sky_hue_after=round(after, 1), reached=bool(reached), capped=bool(hi >= 25.0 - 1e-9))
    return out, rec


# ---------------------------------------------------------------- olive hue floor, bright-sky light
OLIVE_HUE_FLOOR = 74.0   # CIELAB hue on the graded PREVIEW = ~70 on the graded film (the preview reads 0.6-4 deg above the
                         # film); foliage at 61.7 on film reads too orange, reference grades end at >= 75 on film
OLIVE_BAND = (68.0, 110.0)   # yellow-olive in the UNGRADED film (CIELAB hue), C* > 12, L* > 15; sand (< 68) is not in it
OLIVE_MIN_SHARE = 0.03   # of the frame
SKY_BRIGHT_L = 50.0      # a bright day sky: ungraded-film sky L* (mean, on the graded sky mask) at or above this
SKY_L_UNDER = 2.0        # the grade brings a bright sky's L* DOWN; aim this far under plain
SKY_L_WIDTH = 30.0       # hue width of the sky pull (40 gave blue shadows: black 0.083 -> 0.070)
SKY_L_SAT_MIN = 0.6       # the chroma make-up may scale the sky's Cb / Cr down to this (0.8 left +1.0 C*)
SKY_L_MAX_DY = 0.15      # the largest hue_vs_lum pull (ACEScct luma) the sky rule may use


def _hue_lab(code):
    L, a, b = _lab(code)
    return L, np.hypot(a, b), np.degrees(np.arctan2(b, a)) % 360


def _opp_hue_of(master, small, m):
    """Chroma-weighted circular mean opponent hue (working space) of the graded pixels in mask m, or None."""
    _, oh, ch = _opp(_grade_working([d for d in master if d["op"] != "matte"], small))
    mm = m & (ch > 0.01)
    if mm.sum() < 20:
        return None
    return float(np.degrees(np.arctan2((np.sin(np.radians(oh[mm])) * ch[mm]).sum(),
                                       (np.cos(np.radians(oh[mm])) * ch[mm]).sum())) % 360)


def _before_matte(master, node):
    i = next((k for k, d in enumerate(master) if d["op"] == "matte"), len(master))
    return master[:i] + [node] + master[i:]


def hold_olive_hue(master, small, floor=OLIVE_HUE_FLOOR):
    """-> (master, record). Film route only. Yellow-olive areas (OLIVE_BAND in the ungraded film, >= OLIVE_MIN_SHARE of
    the frame) whose graded median hue lands under `floor` (pushed toward orange by the warm lift) get one hue_vs_hue
    point at their own opponent hue rotating them back up to the floor, bisected. Chroma, sand and other hues: untouched."""
    rec = {"applied": False}
    if floor is None or not getattr(_FINISH[0], "matte_last", False):
        return master, rec
    Lu, Cu, hu = _hue_lab(_plain_display(small))
    m = (hu > OLIVE_BAND[0]) & (hu < OLIVE_BAND[1]) & (Cu > 12) & (Lu > 15)
    rec["share"] = round(float(m.mean()), 3)
    if m.mean() < OLIVE_MIN_SHARE:
        return master, rec

    def hue(nodes):
        return float(np.median(_hue_lab(_display(nodes, small))[2][m]))
    h0 = hue(master)
    rec["hue"] = round(h0, 1)
    if h0 >= floor:
        return master, rec
    oh = _opp_hue_of(master, small, m)
    if oh is None:
        rec["unresolved"] = "no opponent hue"
        return master, rec

    def rot(d):
        return _before_matte(master, {"op": "hue_vs_hue", "points": [[round(oh, 1), round(d, 2), 30.0]]})
    ends = {sg: hue(rot(sg * SPREAD_ROT_MAX)) for sg in (1.0, -1.0)}   # both directions (no one-probe sign)
    sgn = max(ends, key=ends.get)
    if ends[sgn] <= h0:
        rec["unresolved"] = "no rotation raises the hue"
        return master, rec
    if ends[sgn] < floor:
        out = rot(sgn * SPREAD_ROT_MAX)
        rec.update(applied=True, shift=sgn * SPREAD_ROT_MAX, hue_after=round(ends[sgn], 1), reached=False)
        return out, rec
    lo, hi = 0.0, SPREAD_ROT_MAX
    for _ in range(9):
        mid = (lo + hi) / 2
        if hue(rot(sgn * mid)) < floor:
            lo = mid
        else:
            hi = mid
    out = rot(sgn * hi)
    h1 = hue(out)                             # the rounded node, measured
    rec.update(applied=True, shift=round(sgn * hi, 2), hue_after=round(h1, 1), reached=h1 >= floor - 0.05)
    return out, rec


def hold_sky_light(master, small, aim_under=None, max_dy=None, region=None):
    """-> (master, record). Film route only, AUTO grade only (hand grades are never passed through it).
    A bright day sky (outdoor sky test; ungraded-film L* >= SKY_BRIGHT_L on the graded sky mask) may not end lighter
    than SKY_L_UNDER under the ungraded film: one hue_vs_lum pull at the sky's opponent hue, bisected. Hue and chroma
    are not targeted (reported)."""
    rec = {"applied": False}
    if not getattr(_FINISH[0], "matte_last", False):
        return master, rec
    pl = _plain_display(small)
    if region is not None:   # the frozen shared region (cierra.skymask); eligibility was decided there
        m = np.asarray(region, bool)
        if not m.any():
            rec["skip"] = "empty region"
            return master, rec
    else:
        if float(np.percentile(0.2126 * pl[0] + 0.7152 * pl[1] + 0.0722 * pl[2], 50)) < SKY_DAY_P50:
            rec["skip"] = "night"
            return master, rec
        m, why = _outdoor_sky(master, small, rec)
        if why:
            rec["skip"] = why
            return master, rec
    Lp = float(_lab(pl)[0][m].mean())
    rec["plain_L"] = round(Lp, 1)
    if region is None and Lp < SKY_BRIGHT_L:
        rec["skip"] = "not bright"
        return master, rec

    def light(nodes):
        L, a, b = _lab(_display(nodes, small))
        return (float(L[m].mean()), float(np.hypot(a[m], b[m]).mean()),
                float(np.degrees(np.arctan2(b[m].mean(), a[m].mean())) % 360))
    L0, C0, H0 = light(master)
    aim_under = SKY_L_UNDER if aim_under is None else float(aim_under)
    max_dy = SKY_L_MAX_DY if max_dy is None else float(max_dy)
    target = Lp - aim_under
    rec.update(sky_L=round(L0, 1), target=round(target, 1))
    if L0 <= target:
        return master, rec
    oh = _opp_hue_of(master, small, m)
    if oh is None:
        rec["unresolved"] = "no opponent hue"
        return master, rec

    def pull(dy, g=1.0):
        out = _before_matte(master, {"op": "hue_vs_lum", "points": [[round(oh, 1), round(-dy, 4), SKY_L_WIDTH]]})
        return out if g == 1.0 else _before_matte(out, {"op": "hue_vs_sat", "points": [[round(oh, 1), round(g, 4), SKY_L_WIDTH]]})
    if light(pull(max_dy))[0] > target:
        hi = max_dy
        rec["reached"] = False
    else:
        lo, hi = 0.0, max_dy
        for _ in range(9):
            mid = (lo + hi) / 2
            if light(pull(mid))[0] > target:
                lo = mid
            else:
                hi = mid
        rec["reached"] = True
    g = 1.0
    if light(pull(hi))[0] >= L0:
        rec["unresolved"] = "the pull does not darken the sky"
        return master, rec
    if light(pull(hi))[1] > C0 + 0.5:        # a darker sky at the same Cb / Cr reads richer: give the chroma back
        lo2, hi2 = SKY_L_SAT_MIN, 1.0
        for _ in range(7):
            mid = (lo2 + hi2) / 2
            if light(pull(hi, mid))[1] > C0:
                hi2 = mid
            else:
                lo2 = mid
        g = round(hi2, 4)
    out = pull(hi, g)
    L1, C1, H1 = light(out)
    rec.update(applied=True, pull=round(hi, 4), sat=g, sky_L_after=round(L1, 1), sky_C=round(C0, 1), sky_C_after=round(C1, 1),
               sky_hue=round(H0, 1), sky_hue_after=round(H1, 1), under_plain=L1 <= Lp)
    return out, rec


def _local_std(L, w=5):
    from scipy import ndimage
    mu = ndimage.uniform_filter(L, w)
    return np.sqrt(np.maximum(ndimage.uniform_filter(L * L, w) - mu * mu, 0))


def round11_audit(master, small, frame):
    """-> list of problem strings. After the olive and sky-light holds: the final master measured again on
    each rule (a later hold can move an earlier one's measure). Reports only; it does not repair."""
    out = []
    _, ol = hold_olive_hue(master, small)
    if ol.get("applied") or ol.get("unresolved"):
        out.append(f"round 11 audit: olive hue {ol.get('hue')} under the floor")
    _, sl = hold_sky_light(master, small)
    if sl.get("sky_L") is not None and sl.get("plain_L") is not None and sl["sky_L"] > sl["plain_L"]:
        out.append(f"round 11 audit: sky L* {sl['sky_L']} above plain {sl['plain_L']}")
    return out


SKY13_AIM = 4.25          # preview aim under plain = the -2 film aim + the largest test offset
                          # (film - preview sky with the pull off, +2.24)
SKY13_HALO_MAX = 0.05     # halo guard threshold, stops (halo_metrics, narrow band)
SKY13_HALO_MODE = "added"  # "added": the sky rule's own halo (graded vs the same program without the pull);
                           # "total": graded vs plain.
SKY13_LADDER = (1.0, 0.75, 0.5, 0.25)


def _lin1536(code):
    import cv2
    a = np.clip(np.asarray(code, np.float64), 0, 1).transpose(1, 2, 0)
    a = np.where(a <= 0.04045, a / 12.92, ((a + 0.055) / 1.055) ** 2.4).astype(np.float32)
    h, w = a.shape[:2]
    s_ = 1536 / max(h, w)
    return cv2.resize(a, (max(1, round(w * s_)), max(1, round(h * s_))), interpolation=cv2.INTER_AREA)


def _halo_stops(scene_code, ref_code):
    """Halo (stops) of `scene_code` against `ref_code`. The halo measure is not part of this package: here it raises,
    so the sky searches that use it fail closed (no sky change)."""
    raise RuntimeError("the halo measure is not included in this build")


def _scale_new_nodes(before, after, k):
    """The nodes `after` inserted before the matte (the sky rule's pull and chroma make-up), found by POSITION (not by
    equality: an identical pre-existing node is never touched), scaled toward identity by k; a new list, no mutation."""
    i = next((j for j, d in enumerate(before) if d["op"] == "matte"), len(before))
    n = len(after) - len(before)
    if n <= 0 or after[:i] != before[:i] or after[i + n:] != before[i:]:
        raise ValueError("the sky rule's nodes are not a plain insertion before the matte")
    return list(after[:i]) + scale_model_hue_nodes(after[i:i + n], k) + list(after[i + n:])


def sky_light_13(master, small, frame):
    """-> (master, record). hold_sky_light aimed SKY13_AIM under plain on the preview, then the halo guard on
    the WHOLE sky look (pull and chroma make-up together) on a fixed ladder of scales; if even the last fails, no sky
    change (logged as a sky miss). Fails closed (no sky change) when the halo measure can't run."""
    out, rec = hold_sky_light(master, small, aim_under=SKY13_AIM)
    if not rec.get("applied"):
        return out, rec
    if frame is None:   # no frame: the guard cannot measure, so no sky change (fail closed)
        rec.update(applied=False, halo_guard="no frame")
        return master, rec
    x = _small(np.clip(np.asarray(frame, np.float64), 0, None), px=1536)
    try:
        ref = _display(master, x) if SKY13_HALO_MODE == "added" else _plain_display(x)
        h = None
        for k in SKY13_LADDER:
            cand = out if k == 1.0 else _scale_new_nodes(master, out, k)
            h = _halo_stops(_display(cand, x), ref)
            if np.isfinite(h) and h <= SKY13_HALO_MAX:
                rec.update(halo=round(h, 4), halo_mode=SKY13_HALO_MODE, scale=k)
                if k != 1.0:   # the record describes what is returned, not the full-strength pull
                    m = _sky_mask_lab(_display(master, small))
                    Lk = _lab(_display(cand, small))[0]
                    rec.update(full_sky_L_after=rec.pop("sky_L_after", None),
                               sky_L_after=round(float(Lk[m].mean()), 1) if m.any() else None)
                return cand, rec
        rec.update(applied=False, halo_guard="no scale passes", halo=None if h is None or not np.isfinite(h) else round(h, 4),
                   halo_mode=SKY13_HALO_MODE)
        return master, rec
    except Exception as e:  # noqa: BLE001 (a guard that cannot run means no sky change)
        rec.update(applied=False, halo_guard=f"guard failed: {type(e).__name__}")
        return master, rec


# ---------------------------------------------------------------- spread hold on the model's own hue nodes
SPREAD13_WINDOW = (-0.0242, 0.1636)   # preview hue-spread move window: the film move range (-0.0602..+0.1702) minus
                                      # the median film - preview offset (-0.0147), narrowed INWARD by its MAD
                                      # (0.0213), fixed before use
SPREAD13_LADDER = (0.75, 0.5, 0.25, 0.0)
SPREAD13_TOL = 0.002
SPREAD13_MIN_GAIN = 0.005


def scale_model_hue_nodes(nodes, k):
    """The hue_vs_sat / hue_vs_hue / hue_vs_lum nodes toward identity by k (1 = as written, 0 = identity)."""
    out = []
    for d in nodes:
        if d["op"] == "hue_vs_sat":
            d = {**d, "points": [[q[0], round(1 + k * (q[1] - 1), 4), *q[2:]] for q in d["points"]]}
        elif d["op"] in ("hue_vs_hue", "hue_vs_lum"):
            d = {**d, "points": [[q[0], round(k * q[1], 4), *q[2:]] for q in d["points"]]}
        out.append(d)
    return out


def _spread_distance(m, window=None):
    lo, hi = SPREAD13_WINDOW if window is None else window
    return max(lo - SPREAD13_TOL - m, 0.0, m - hi - SPREAD13_TOL)


class _Fixed:
    """A driver that returns one stored reply (the spread-hold candidates re-run the same model reply)."""
    def __init__(self, text):
        self.text, self.last_usage = text, {"model": "replayed", "input_tokens": 0, "output_tokens": 0}

    def complete(self, system, user, temperature=None):
        return self.text


def spread_hold_13(r, args, frames, gen_kw=None):
    """-> r. Film route. The final program's preview hue-spread move M (plain = _PLAIN_FINISH) must sit in
    SPREAD13_WINDOW. When it doesn't, the model's own hue nodes are scaled toward identity on SPREAD13_LADDER: each
    candidate re-runs the WHOLE pipeline from the same parsed reply (every hold in its normal order) and is measured
    on its final program. The candidate with the smallest distance outside the window wins; ties go to the largest k;
    a change needs the distance to drop by SPREAD13_MIN_GAIN; a candidate that is not graded or that the damage gate
    blocks is rejected. Partial improvements are kept; the residual is logged. The rich curve, the matte and the other
    holds are never scaled (they re-run on each candidate)."""
    if r.get("status") != "graded" or not r.get("reply") or not isinstance(r["reply"], dict):
        return r
    if isinstance(frames, np.ndarray) and frames.ndim == 3:
        fr = frames
    else:
        fs = list(frames)
        if not fs:
            return r
        fr = fs[len(fs) // 2]
    x = np.clip(np.asarray(fr, np.float64), 0, None)
    _, h0, _ = _screen_moves([], x, plain=True)

    def move(master):
        return _screen_moves(master, x)[1] - h0
    m1 = move(r["master"])
    d1 = _spread_distance(m1)
    rec = {"applied": False, "move": round(m1, 4), "distance": round(d1, 4), "window": SPREAD13_WINDOW}
    if d1 <= 0:
        r.setdefault("problems", []).append(f"spread hold 13 {rec}")
        return r
    best, best_d, best_k, cands = r, d1, 1.0, []
    text = json.dumps(r["reply"])
    for k in SPREAD13_LADDER:
        a = list(args)
        a[2] = _Fixed(text)
        try:
            rk = _generate(*a, hue_scale=k, **(gen_kw or {"round13": True}))
            if rk.get("status") != "graded":
                cands.append({"k": k, "rejected": rk.get("reason") or "not graded"})
                continue
            if rk.get("damage") and _blocking(rk["damage"]):
                cands.append({"k": k, "rejected": "damage gate"})
                continue
            mk = move(rk["master"]); dk = _spread_distance(mk)
        except Exception as e:  # noqa: BLE001 (a failed candidate never loses the graded original)
            cands.append({"k": k, "rejected": f"failed: {type(e).__name__}"})
            continue
        cands.append({"k": k, "move": round(mk, 4), "distance": round(dk, 4)})
        if dk < best_d - 1e-12:
            best, best_d, best_k = rk, dk, k
        if best_d <= 0:
            break   # inside: smaller k can only remove more of the model's intent
    if d1 - best_d < SPREAD13_MIN_GAIN:
        best, best_d, best_k = r, d1, 1.0
    rec.update(candidates=cands, k=best_k, distance_after=round(best_d, 4), residual=best_d > 0, applied=best is not r)
    if best is not r:   # keep the first call's usage and reply (the candidates cost no model call)
        best = {**best, "usage": r.get("usage"), "reply": r.get("reply"), "driver": r.get("driver"),
                "seconds": r.get("seconds")}
    best.setdefault("problems", []).append(f"spread hold 13 {rec}")
    return best


# ---------------------------------------------------------------- the shared sky region + joint search
SKY14_AIM = SKY13_AIM          # 4.25 L* under plain on the preview
P50_14_WINDOW = (-0.0382, 0.0952)   # preview p50 move window: the film p50 move range (-0.020..+0.095, margin
                                    # 0.10 x width -> -0.0315..+0.1065 on film) minus the median film - preview
                                    # p50 offset (+0.009), narrowed INWARD by its MAD (0.0023), fixed before use
SKY14_HUE_LADDER = (1.0, 0.75, 0.5, 0.25, 0.0)
SKY14_PULL_LADDER = (1.0, 0.75, 0.5, 0.25)
SKY14_HALO_MAX = SKY13_HALO_MAX


def _rgb8(code):
    return (np.clip(np.asarray(code, np.float64), 0, 1).transpose(1, 2, 0) * 255 + 0.5).astype(np.uint8)


def _plain_rgb8_full(x):
    """The ungraded picture the shared region is computed from: the plain film picture itself when the plain reference
    is a PlainImage (the same file the gate reads), else the plain path rendered on the frame."""
    p = _PLAIN_FINISH[0]
    if isinstance(p, PlainImage):
        return (np.clip(p.img, 0, 1) * 255 + 0.5).astype(np.uint8)
    return _rgb8(_plain_display(x))


def _screen_p50_code(code):
    from PIL import Image
    q = np.floor(np.clip(code, 0, 1) * 255 + 0.5) / 255
    h, w = q.shape[1:]
    sc = SCREEN_PX / max(h, w)
    if sc < 1:
        size = (round(w * sc), round(h * sc))
        q = np.stack([np.asarray(Image.fromarray(np.ascontiguousarray(c, dtype=np.float32), "F").resize(size, Image.BOX))
                      for c in q])
    return float(np.percentile(0.2126 * q[0] + 0.7152 * q[1] + 0.0722 * q[2], 50))


def _spread13_choice(probs):
    """-> (k_A, distance after) from the spread-hold record; (1.0, 0.0) when there is none or it can't be read."""
    import ast
    for q in probs:
        if isinstance(q, str) and q.startswith("spread hold 13 "):
            try:
                d = ast.literal_eval(q[len("spread hold 13 "):])
                k = d.get("k") if d.get("applied") else 1.0
                k = 1.0 if k is None else float(k)
                dist = d.get("distance_after")
                dist = d.get("distance", 0.0) if dist is None else dist
                dist = 0.0 if dist is None else float(dist)
                if np.isfinite(k) and np.isfinite(dist):
                    return k, dist
            except (ValueError, SyntaxError, TypeError, AttributeError):
                pass
            break
    return 1.0, 0.0


def sky_14(r, args, frames, gen_kw, ev100, round16=False, ceil_fallback=False, keep_ranked=0, p50_window=None):
    """-> r. Sky step, after the spread hold chose the model-hue scale k_A.
    B1: the region and eligibility from cierra.skymask on the UNGRADED picture and ev100 (missing ev100 -> no sky step,
        logged). Not eligible -> nothing to do.
    B2 + B3: candidates k in SKY14_HUE_LADDER with k <= k_A (each re-runs the whole pipeline with the sky step off, and
        may not worsen the spread hold's distance), x pull scale s in SKY14_PULL_LADDER (the pull aimed SKY14_AIM on the
        frozen region, scaled as a whole). HARD: the pull's own added halo <= SKY14_HALO_MAX and the final preview p50
        move inside P50_14_WINDOW. Objective: the frozen-region sky change closest to -SKY14_AIM; ties -> larger k, then
        the SMALLER pull s. None feasible -> no pull (k_A's grade, logged "infeasible").
    round16: P50_16_WINDOW instead of P50_14_WINDOW, SKY16_PULL_LADDER instead of SKY14_PULL_LADDER, and the frozen-region
        sky change must also be <= SKY16_CEIL (the sky band's top carried to the preview).
    ceil_fallback: when no candidate meets the ceiling, the candidate CLOSEST to it (the smallest sky change) that still
        meets halo and p50 is taken, never no pull; ties -> larger k, then the smaller pull. No candidate meeting halo
        and p50 -> no pull.
    keep_ranked = N: also return out["film_candidates"], up to N graded dicts in the order a film-side selector should
        try them: the feasible candidates by the same key as the pick, then (with ceil_fallback) the ceiling-fallback
        ones by theirs. Element 0 is the pick itself; the pick is unchanged.
    p50_window: replaces the p50 window above when given."""
    from . import skymask as SM
    p50_win = p50_window if p50_window is not None else (P50_16_WINDOW if round16 else P50_14_WINDOW)   # an explicit window wins
    ladder = SKY16_PULL_LADDER if round16 else SKY14_PULL_LADDER
    sky_ceil = SKY16_CEIL if round16 else None
    if r.get("status") != "graded":
        return r
    probs = r.setdefault("problems", [])
    if isinstance(frames, np.ndarray) and frames.ndim == 3:
        fr = frames
    else:
        fs = list(frames)
        if not fs:
            probs.append("sky 14 {'applied': False, 'skip': 'no frame'}")
            return r
        fr = fs[len(fs) // 2]
    x = _small(np.clip(np.asarray(fr, np.float64), 0, None), px=1536)
    small = _small(np.clip(np.asarray(fr, np.float64), 0, None))
    rec = {"applied": False, **({"limits": {"p50": p50_win, "ladder": ladder, "sky_ceil": sky_ceil}} if round16 else {})}
    try:
        full_mask, reg = SM.region(_plain_rgb8_full(x), ev100)
    except ValueError as e:
        rec.update(skip=f"region: {e}")
        probs.append(f"sky 14 {rec}")
        return r
    rec["region"] = {k: reg.get(k) for k in ("eligible", "why_not", "share", "plain_L", "ev100")}
    if not reg["eligible"]:
        probs.append(f"sky 14 {rec}")
        return r
    mx, ms = SM.resize_mask(full_mask, x.shape[:2]), SM.resize_mask(full_mask, small.shape[:2])
    plain_x = _plain_display(x)
    plain8 = _rgb8(plain_x)
    p0 = _screen_p50_code(plain_x)
    k_a, d_a = _spread13_choice(probs)
    _, h0, _ = _screen_moves([], x, plain=True)
    text = json.dumps(r["reply"]) if isinstance(r.get("reply"), dict) else None
    cands, best, best_key = [], None, None
    fb, fb_key = None, None
    ranked_ok, ranked_fb = [], []
    ks = sorted({k_a} | {k for k in SKY14_HUE_LADDER if k <= k_a + 1e-9}, reverse=True)   # k_A itself is always a candidate
    for k in ks:
        try:
            if abs(k - k_a) < 1e-9:
                base = r
            elif text is None:
                cands.append({"k": k, "rejected": "no stored reply"})
                continue
            else:
                a = list(args)
                a[2] = _Fixed(text)
                base = _generate(*a, hue_scale=k, **gen_kw)
                if base.get("status") != "graded":
                    cands.append({"k": k, "rejected": "not graded"})
                    continue
                if _spread_distance(_screen_moves(base["master"], x)[1] - h0) > d_a + SPREAD13_TOL:
                    cands.append({"k": k, "rejected": "worsens the spread hold"})
                    continue
            bm = base["master"]
            full, prec = hold_sky_light(bm, small, aim_under=SKY14_AIM, region=ms)
            if not prec.get("applied"):
                cands.append({"k": k, "rejected": f"pull: {prec.get('skip') or 'not applied'}"})
                continue
            ref = _display(bm, x)
        except Exception as e:  # noqa: BLE001 (a failed candidate never loses the graded original)
            cands.append({"k": k, "rejected": f"failed: {type(e).__name__}: {str(e)[:60]}"})
            continue
        for sc in ladder:
            try:
                cand = full if sc == 1.0 else _scale_new_nodes(bm, full, sc)
                g = _display(cand, x)
                halo = float(_halo_stops(g, ref))
                p50m = _screen_p50_code(g) - p0
                dL = SM.sky_change(_rgb8(g), plain8, mx)
            except Exception as e:  # noqa: BLE001 (one scale's failure never ends the search)
                cands.append({"k": k, "s": sc, "rejected": f"failed: {type(e).__name__}: {str(e)[:60]}"})
                continue
            ok = (np.isfinite(halo) and halo <= SKY14_HALO_MAX and np.isfinite(p50m)
                  and p50_win[0] <= p50m <= p50_win[1] and dL is not None and np.isfinite(dL)
                  and (sky_ceil is None or dL <= sky_ceil))
            row = {"k": k, "s": sc, "halo": round(halo, 4) if np.isfinite(halo) else None, "p50": round(p50m, 4),
                   "dL": None if dL is None or not np.isfinite(dL) else round(dL, 2), "ok": bool(ok)}
            row["_meets_p50_halo"] = bool(np.isfinite(halo) and halo <= SKY14_HALO_MAX and np.isfinite(p50m)
                                          and p50_win[0] <= p50m <= p50_win[1] and dL is not None and np.isfinite(dL))
            cands.append(row)
            if ceil_fallback and not ok and row["_meets_p50_halo"]:
                fkey = (dL, -k, sc)
                if fb_key is None or fkey < fb_key:
                    fb_key, fb = fkey, (k, sc, cand, base, row)
                ranked_fb.append((fkey, (k, sc, cand, base, row)))
            if ok:
                key = (abs(dL - (-SKY14_AIM)), -k, sc)   # closest to the aim; ties -> larger k, then the SMALLER pull
                if best_key is None or key < best_key:
                    best_key, best = key, (k, sc, cand, base, row)
                ranked_ok.append((key, (k, sc, cand, base, row)))
    for c in cands:
        c.pop("_meets_p50_halo", None)
    rec["candidates"] = cands
    if best is None and fb is not None:
        best = fb
        rec["ceiling_fallback"] = True
    if best is None:
        rec.update(infeasible=True)
        probs.append(f"sky 14 {rec}")
        return r
    k, sc, cand, base, row = best
    rec.update(applied=True, k=k, s=sc, chosen=row)

    def build(entry, rank, why):
        k_, sc_, cand_, base_, row_ = entry
        rec_ = dict(rec) if rank == 0 else {**rec, "k": k_, "s": sc_, "chosen": row_, "film_rank": rank, "film_why": why}
        o = {**base_, "master": cand_, "usage": r.get("usage"), "reply": r.get("reply"), "driver": r.get("driver"),
             "seconds": r.get("seconds")}
        hist = list(probs) if base_ is r else list(base_.get("problems") or []) + [q for q in probs if q.startswith("spread hold 13 ")]
        o["problems"] = hist + [f"sky 14 {rec_}"]
        o["filmout"] = print_scan_nodes(cand_) if o.get("print_tail") == "print_scan" else filmout_nodes(cand_)
        return o
    out = build(best, 0, "pick")
    if keep_ranked:
        order = [(e, "feasible") for _, e in sorted(ranked_ok, key=lambda t: t[0])]
        if ceil_fallback:
            order += [(e, "ceiling fallback") for _, e in sorted(ranked_fb, key=lambda t: t[0])]
        seq, seen = [(best, "pick")], {json.dumps(best[2], sort_keys=True)}
        for e, w in order:   # one try per distinct program: different k can give the same nodes
            j = json.dumps(e[2], sort_keys=True)
            if j not in seen:
                seen.add(j)
                seq.append((e, w))
        out["film_candidates"] = [dict(out)] + [build(e, i, w) for i, (e, w) in enumerate(seq[1:keep_ranked], start=1)]
    return out


# ---------------------------------------------------------------- the sky search's re-based limits
P50_16_WINDOW = (-0.0344, 0.0952)   # bottom: the film p50 bottom (-0.0315) - the SMALLEST test offset
                                    # (film - preview p50 move, +0.0029, 20 points); top as P50_14_WINDOW
SKY16_CEIL = -2.41                  # preview sky change <= the sky band's top (-2.0) - the median test sky offset (+0.41)
# JPEG-route preview limits, by the same rules from the JPEG-route offsets only (34 model runs, no clip mask).
# P50 bottom: -0.0315 - the smallest JPEG p50 offset (0.00099); top as P50_16_WINDOW.
# Black: 0.1225 - the median JPEG black offset (0.0032) - the largest (0.0386).
P50_16E_J_WINDOW = (-0.0325, 0.0952)
BLACK16E_J_CEIL = 0.0807
SKY16_PULL_LADDER = (1.0, 0.875, 0.75, 0.625, 0.5, 0.375, 0.25)
FILM16C_MAX_TRIES = 4               # candidates a film-side selector may render per scene


# ---------------------------------------------------------------- the JPEG-route clip mask
CLIP_CAP_PCT = 99.9   # masked pixels are capped at this percentile of the UNMASKED pixels' luminance


def cap_masked_light(frames, mask):
    """(H, W, 3) or a list of them, scene-linear; mask (H, W) bool, True = light rebuilt from a clipped JPEG (the source
    JPEG's clip, dilated). -> the same with each masked pixel scaled down (hue kept) so its luminance is
    at most CLIP_CAP_PCT of the unmasked pixels' luminance. Unmasked pixels are untouched. The grade's statistics then
    never read the over-bright rebuild; the film still renders the real plate."""
    def one(x):
        x = np.asarray(x, np.float64)
        m = np.asarray(mask, bool)
        if m.shape != x.shape[:2]:
            raise ValueError(f"clip mask {m.shape} vs frame {x.shape[:2]}")
        if not m.any():
            return x
        lum = 0.2126 * x[..., 0] + 0.7152 * x[..., 1] + 0.0722 * x[..., 2]
        if m.all():
            raise ValueError("clip mask covers the whole frame")
        cap = float(np.percentile(lum[~m], CLIP_CAP_PCT))
        k = np.where(m & (lum > cap), cap / np.maximum(lum, 1e-12), 1.0)
        return x * k[..., None]
    if isinstance(frames, np.ndarray) and frames.ndim == 3:
        return one(frames)
    return [one(f) for f in frames]


# ---------------------------------------------------------------- black on a lift-in-preview
DEEP_LIFT_STOPS15, DEEP_LIFT_FULL15, DEEP_LIFT_ZERO15, METERED_GREY15 = 2.0 / 3.0, -2.5, -1.0, 0.18   # the film's
                                   # deep lift, copied
BLACK15_CEIL = 0.1089   # preview ceiling on the lift-in-preview: the film black top 0.1225 - the median test
                        # offset (film - lift-in-preview, +0.0028) - the LARGEST test offset (+0.0108) as an inward
                        # margin, fixed before use
BLACK15_FLOOR = 0.0555  # 0.0565 - 0.0028 + 0.0018
BLACK15_LADDER = (0.005, 0.01, 0.015, 0.02, 0.03)   # how far the deep-shadow luma point is lowered
BLACK15_ANCHORS = ([0.4136, 0.4136], [0.43, 0.43], [0.46, 0.46], [0.5, 0.5], [1, 1])   # identity above the pivot (no cubic bump into the mids)


def deep_lift_np(lin):
    """(3, H, W) graded scene light on the metered scale -> the same light after the film's deep lift (per pixel)."""
    lin = np.asarray(lin, np.float64)
    y = 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    u = np.log2(np.maximum(y, 1e-12) / METERED_GREY15)
    t = np.clip((DEEP_LIFT_ZERO15 - u) / (DEEP_LIFT_ZERO15 - DEEP_LIFT_FULL15), 0.0, 1.0)
    return lin * (2.0 ** (DEEP_LIFT_STOPS15 * t * t * (3.0 - 2.0 * t)))[None]


class LiftFinish:
    """A film-route finish with the deep lift applied first (for the black measure only)."""
    matte_last = True

    def __init__(self, inner):
        self.inner = inner

    def __call__(self, lin):
        a = lin.detach().cpu().numpy() if hasattr(lin, "detach") else np.asarray(lin)
        return _call_finish(self.inner, deep_lift_np(a))


def black_15(r, frames, p50_win=None, black_ceil=None):
    """-> r. The final program's black (screen p0.1) measured on the LIFT-IN-PREVIEW. Above BLACK15_CEIL:
    one deep-shadow luma point (at the graded scene's working-luma p2, kept in 0.02..0.38) lowered on BLACK15_LADDER,
    before the matte; the smallest step that lands the black in BLACK15_FLOOR..BLACK15_CEIL wins, provided the preview
    p50 move stays in P50_14_WINDOW, the median is not more than MIDS_BELOW_MAX under the no-matte plain (the mids
    hold's rule). None passing -> unchanged, logged. A starting black below the floor is logged only.
    p50_win / black_ceil replace P50_14_WINDOW / BLACK15_CEIL when given."""
    if r.get("status") != "graded" or not getattr(_FINISH[0], "matte_last", False):
        return r
    p50_win = P50_14_WINDOW if p50_win is None else p50_win   # a caller may pass its own window
    ceil = BLACK15_CEIL if black_ceil is None else black_ceil   # the JPEG route passes its own ceiling
    probs = r.setdefault("problems", [])
    rec = {"applied": False, **({"ceil": ceil} if black_ceil is not None else {})}   # the ceiling used, when one was passed
    inner = _FINISH[0]

    def lift_black(nodes, x):
        _FINISH[0] = LiftFinish(inner)
        try:
            return _screen_black(nodes, x)
        finally:
            _FINISH[0] = inner
    try:
        if isinstance(frames, np.ndarray) and frames.ndim == 3:
            fr = frames
        else:
            fs = frames if isinstance(frames, (list, tuple)) else list(frames)
            if not len(fs):
                raise ValueError("no frame")
            fr = fs[len(fs) // 2]
        x = np.clip(np.asarray(fr, np.float64), 0, None)
        if x.size == 0 or not np.isfinite(x).all():
            raise ValueError("frame empty or not finite")
        master = r["master"]
        b0 = lift_black(master, x)
        if not np.isfinite(b0):
            raise ValueError("black not finite")
        rec["black"] = round(b0, 4)
        if b0 < BLACK15_FLOOR:
            rec["below_floor"] = True
        if b0 <= ceil:
            probs.append(f"black 15 {rec}")
            return r
        x15 = _small(x, px=1536)
        plain_p50 = _screen_p50_code(_plain_display(x15))
        mids_floor = _screen_p50([], x) - MIDS_BELOW_MAX
        y = np.asarray(_opp(_grade_working([d for d in master if d["op"] != "matte"], _small(x)))[0])
        xp = float(min(max(np.percentile(y, 2), 0.02), 0.38))   # strictly between 0 and the pivot (checker: x rises)
        rec["at"] = round(xp, 4)
        cands, chosen = [], None
        for dlt in BLACK15_LADDER:
            nd = _before_matte(master, {"op": "curve", "channel": "luma",
                                        "points": [[0, 0], [round(xp, 4), round(max(xp - dlt, 0.001), 4)], *BLACK15_ANCHORS]})
            b = lift_black(nd, x)
            row = {"d": dlt, "black": round(b, 4) if np.isfinite(b) else None}
            if not (np.isfinite(b) and BLACK15_FLOOR <= b <= ceil):   # the cheap check first
                row["ok"] = False
                cands.append(row)
                continue
            p50m = _screen_p50_code(_display(nd, x15)) - plain_p50
            mids_ok = _screen_p50(nd, x) >= mids_floor
            ok = bool(np.isfinite(p50m) and p50_win[0] <= p50m <= p50_win[1] and mids_ok)
            row.update(p50=round(p50m, 4), mids_ok=bool(mids_ok), ok=ok)
            cands.append(row)
            if ok:
                chosen = (dlt, b, nd)
                break
        rec["candidates"] = cands
        if chosen is None:
            rec["infeasible"] = True
            probs.append(f"black 15 {rec}")
            return r
        dlt, b, nd = chosen
        out = {**r, "master": nd}
        out["filmout"] = print_scan_nodes(nd) if out.get("print_tail") == "print_scan" else filmout_nodes(nd)
        rec.update(applied=True, d=dlt, black_after=round(b, 4))
        out["problems"] = list(probs) + [f"black 15 {rec}"]   # logged only once the new grade is complete
        return out
    except Exception as e:  # noqa: BLE001 (the black step never loses the graded original)
        rec.update(skip=f"failed: {type(e).__name__}: {str(e)[:80]}")
        probs.append(f"black 15 {rec}")
        return r


def _clip_by_colour(master, small):
    """-> (master, record). Clipping that a capped exposure step could not clear: scale the saturation boosts
    (hue_vs_sat gains above 1, the rich sat_vs_sat curve's excess) toward identity, least first, until the damage gate
    no longer blocks on clipping. Tone is left alone (the clipping is channels in saturated highlights)."""
    def scaled(k):
        out = []
        for d in master:
            if d["op"] == "sat_vs_sat":
                d = {**d, "points": [[x, round(x + (y - x) * k, 4)] for x, y in d["points"]]}
            elif d["op"] == "hue_vs_sat":
                d = {**d, "points": [[q[0], round(1 + (q[1] - 1) * k, 3) if q[1] > 1 else q[1], *q[2:]] for q in d["points"]]}
            out.append(d)
        return out
    if _blocking(_damage(small, scaled(0.0))):
        return master, {"applied": False, "reason": "clips even without saturation boosts"}
    lo, hi = 0.0, 1.0
    for _ in range(7):
        mid = (lo + hi) / 2
        if _blocking(_damage(small, scaled(mid))):
            hi = mid
        else:
            lo = mid
    return scaled(lo), {"applied": True, "strength": round(lo, 3)}


def _exposure_gates(small, nodes, matte, lift=None, nudge=True, keep_mids=False, notes=None):
    """The exposure nudge (nudge=False: none), then the damage gates, then the clipping steps (a quarter stop at a
    time, up to -1.25) on the preview `small` through the current finish. -> (master ending with the matte, stops
    added, flags)."""
    lifted, ex_added = auto_exposure(small, nodes, lift=lift) if nudge else (list(nodes), 0.0)
    master = lifted + [dict(matte)]
    flags = _damage(small, master)
    if _blocking(flags):                       # the exposure nudge caused it: keep the grade's own exposure
        master, ex_added = nodes + [dict(matte)], 0.0
        flags = _damage(small, master)
    step = 0
    floor_p50 = _display_p50(small, [dict(matte)]) if keep_mids else None
    while _blocking(flags) and step < 5 and all(f.startswith("clipped") for f in _blocking(flags)):
        # clipping: bring the whole grade down a quarter stop at a time (a bright scene, e.g. a sunlit sea), keep
        # its colour work; up to -1.25 stop before giving up to Plain print
        e = next((d["stops"] for d in master if d["op"] == "exposure"), 0.0) - 0.25
        trial = [{"op": "exposure", "stops": round(e, 3)}] + [d for d in master if d["op"] != "exposure"]
        if keep_mids and _display_p50(small, trial) < floor_p50:
            break   # style v12 RAW: never darken the mids below the plain picture to clear clipping
        step += 1
        master, ex_added = trial, round(ex_added - 0.25, 3)
        flags = _damage(small, master)
    if keep_mids and _blocking(flags) and all(f.startswith("clipped") for f in _blocking(flags)):
        master, _ce = colour_ceiling(master, small, RAW_CEIL_P90, RAW_CEIL_P99)   # one trim: the reference colour range first
        flags = _damage(small, master)
        if notes is not None and _ce.get("applied"):
            notes.append(f"colour ceiling before clipping {_ce}")
    if keep_mids and _blocking(flags) and all(f.startswith("clipped") for f in _blocking(flags)):
        master, _cc = _clip_by_colour(master, small)
        flags = _damage(small, master)
        if notes is not None:
            notes.append(f"clipping colour scale-back {_cc}")
    return master, ex_added, flags


def gate_print(nodes, print_preview, ceiling=True, route="print", finish=None, white_finish=None, pre_gate=None):
    """The local gates alone, no model call (they run INSIDE the render on the light the look grades,
    stray_light(print) at ~256 px, so lens, framing, shift and fill are all in). nodes: the pre-gate list
    from autograde(..., gates="defer") (out["nodes"]); print_preview: (H, W, 3) display-linear print light.
    -> the dict generate() returns for print_tail "print_scan": status graded / plain, reason, master, filmout
    (= print_scan_nodes(master), the program to render), damage, exposure_added, colour_ceiling. Never raises for
    a bad grade (status "plain" with the reason).
    pre_gate (style "v12"): autograde(..., gates="defer")'s out["pre_gate"], passed through unchanged, so the
    in-render gate runs v12 + jpeg's own steps on the print (_gate_print_core). None = the default gates, byte
    for byte. Anything but None or a dict is a bad grade (Plain), never an exception."""
    if pre_gate is not None and not isinstance(pre_gate, dict):
        return {"status": "plain", "reason": "pre_gate is not a record", "master": None, "filmout": None,
                "colour_ceiling": None}
    return _gate_print_core(nodes, print_preview, ceiling=ceiling, route=route, finish=finish, white_finish=white_finish,
                            pre_gate=pre_gate)


# ---------------------------------------------------------------- v12 joint solve
# The six v12 holds (yellow, whites, shade, black, colour ceiling, green family ceiling) as ONE search: every
# setting is applied to the grade AS GENERATED in a fixed order (no setting reads another's output); each
# candidate is the complete program, rendered once and tested pass / fail against every fixed limit at once;
# the pick is the least total ladder index among the feasible candidates (ties: fewer settings changed, then
# the fixed enumeration order); then ONE joint refinement round at the fixed half-step points of every changed
# setting together, picked by the same rule (one round, not per hold).
JOINT_YELLOW = tuple(float(i) for i in range(17))                   # hue_vs_hue shift at YELLOW_NODE, 0..16 degrees
JOINT_SCALE = tuple(round(1 - 0.05 * i, 2) for i in range(21))       # whites / shade: gains > 1 toward 1, 1 .. 0
JOINT_BLACK_STEP = 0.01                                             # matte black: the grade's own, then + this, to 0.3
JOINT_KNEE = (None,) + tuple(round(1 - 0.05 * i, 2) for i in range(1, 20))   # colour ceiling: none, knee = top x 0.95 .. 0.05
JOINT_FAMILY = tuple(round(1 - 0.05 * i, 2) for i in range(11))      # green family: a hue_vs_sat cut at 1 .. 0.5


def _joint_setup(master, small, intent, p90, p99, black_limit, frame):
    """The populations (fixed tests on the ungraded / generated picture, the same skip tests as each hold) and the
    ladders."""
    from .engine import opponent
    nd = [dict(d) for d in master]
    mi = next((j for j, d in enumerate(nd) if d["op"] == "matte"), None)
    _, oh, oc = (np.asarray(a) for a in opponent(_grade_working([], small))[:3])
    holds = {}
    ym = (oh >= YELLOW_FAMILY[0]) & (oh <= YELLOW_FAMILY[1]) & (oc > 0.02)
    if ym.mean() >= 0.01:
        target = _family_lab_hue(_display([dict(MATTE)], small), ym) - YELLOW_HOLD_DEG + max(0.0, float(intent))
        holds["yellow"] = {"ladder": JOINT_YELLOW, "mask": ym, "target": target}
    if any(d["op"] == "hue_vs_sat" and any(p[1] > 1 for p in d["points"]) for d in nd):
        holds["whites"] = {"ladder": JOINT_SCALE}
    L, a, b = _lab(_display([], small))
    C = np.hypot(a, b)
    h = np.degrees(np.arctan2(b, a)) % 360
    sm = (h > SHADE_HUE[0]) & (h < SHADE_HUE[1]) & (C > 3) & (C < 20) & (L > 25) & (L < 80)
    sm[: int(sm.shape[0] * SHADE_LOW)] = False
    if sm.mean() >= SHADE_SHARE:
        sh = float(np.degrees(np.arctan2(np.sin(np.radians(oh[sm])).mean(), np.cos(np.radians(oh[sm])).mean())) % 360)
        holds["shade"] = {"ladder": JOINT_SCALE, "mask": sm, "c0": max(float(C[sm].mean()), 1e-6), "hue": sh}
    if mi is not None and float(nd[mi].get("black", 0.0)) < 0.3:
        b0 = float(nd[mi].get("black", 0.0))
        lad = [b0] + [round(b0 + JOINT_BLACK_STEP * i, 4) for i in range(1, 100) if b0 + JOINT_BLACK_STEP * i <= 0.3 + 1e-9]
        holds["black"] = {"ladder": tuple(lad), "limit": BLACK_MIN if black_limit is None else black_limit}
    base = [d for d in nd if d["op"] != "matte"]
    ch = np.asarray(opponent(_grade_working(base, small))[2]).ravel()
    holds["ceiling"] = {"ladder": JOINT_KNEE, "top": min(1.0, max(float(ch.max()), 0.04)), "p90": p90, "p99": p99}
    for name, ((lo, hi), cmax) in FAMILY_CEIL.items():
        fm = (oh >= lo) & (oh <= hi) & (oc > 0.015)
        if fm.mean() >= 0.02:
            holds["family_" + name] = {"ladder": JOINT_FAMILY, "mask": fm, "cmax": cmax,
                                       "centre": (lo + hi) / 2, "width": hi - lo + 10}
    return nd, mi, holds


def _joint_program(nd, mi, holds, vals):
    """The complete program for one candidate: every setting applied to the grade as generated, in a fixed order."""
    out, done = [], False
    kw, ks = vals.get("whites", 1.0), vals.get("shade", 1.0)
    sh = holds.get("shade", {}).get("hue")

    def near(x):
        return sh is not None and abs((x - sh + 180) % 360 - 180) <= 40
    for d in nd:
        if d["op"] == "matte":
            continue
        if d["op"] == "hue_vs_hue" and vals.get("yellow") and not done:   # 0: the model's own node untouched
            d = {**d, "points": [p for p in d["points"] if abs(p[0] - YELLOW_NODE[0]) > 1] +
                 [[YELLOW_NODE[0], round(vals["yellow"], 2), YELLOW_NODE[1]]]}
            done = True
        elif d["op"] == "sat_vs_sat" and ks != 1.0:
            d = {**d, "points": [[x, round(x + (y - x) * ks, 4)] for x, y in d["points"]]}
        elif d["op"] == "hue_vs_sat" and (kw != 1.0 or ks != 1.0):
            d = {**d, "points": [[p[0], round(1 + (p[1] - 1) * kw * (ks if near(p[0]) else 1.0), 3)
                                  if p[1] > 1 else p[1], *p[2:]] for p in d["points"]]}
        out.append(d)
    if vals.get("yellow") and not done:   # no hue node yet: in front of the colour nodes
        i = next((j for j, d in enumerate(out) if d["op"] in ("hue_vs_lum", "sat_vs_sat", "hue_vs_sat")), len(out))
        out = out[:i] + [{"op": "hue_vs_hue", "points": [[YELLOW_NODE[0], round(vals["yellow"], 2), YELLOW_NODE[1]]]}] + out[i:]
    f = vals.get("ceiling")
    if f is not None:
        k = max(0.02, holds["ceiling"]["top"] * f)
        out.append({"op": "sat_vs_sat", "points": _rolloff(k, k * (1 + CEIL_SOFT), holds["ceiling"]["top"])})
    for name, hd in holds.items():
        if name.startswith("family_") and vals.get(name, 1.0) != 1.0:
            out.append({"op": "hue_vs_sat", "points": [[hd["centre"], round(vals[name], 3), hd["width"]]]})
    if mi is not None:
        m = dict(nd[mi])
        if "black" in vals:
            m["black"] = round(vals["black"], 4)
        out.append(m)
    return out


def _joint_limits(prog, holds, small, frame, cheap_only=False, only=None):
    """-> {limit: (value, passed)} on the candidate's own final render. Pass / fail only. only: the limits to test
    (a screen tests its own hold's limit); cheap_only: the black measure (a full-frame render) only when every other
    tested limit passes (a candidate failing one is infeasible anyway)."""
    want = (lambda n: only is None or n in only)
    code = _display(prog, small)
    res = {}
    if "yellow" in holds and want("yellow"):
        v = _family_lab_hue(code, holds["yellow"]["mask"])
        res["yellow"] = (round(v, 2), v >= holds["yellow"]["target"])
    if "whites" in holds and want("whites"):   # as hold_whites: no gains above 1, nothing to hold
        v = _white_pct(code)
        res["whites"] = (round(v, 3), v <= WHITE_HOLD_PCT)
    if "shade" in holds and want("shade"):
        hd = holds["shade"]
        v = float(_lab_chroma(code)[hd["mask"]].mean()) / hd["c0"]
        res["shade"] = (round(v, 3), v <= SHADE_RATIO_MAX)
    if want("ceiling"):
        c = holds["ceiling"]
        a, b = _chroma_pct(code, (90, 99))
        res["ceiling"] = ([round(a, 2), round(b, 2)], a <= c["p90"] and b <= c["p99"])
    for name, hd in holds.items():
        if name.startswith("family_") and want(name):
            v = float(np.percentile(_lab_chroma(code)[hd["mask"]], 90))
            res[name] = (round(v, 2), v <= hd["cmax"])
    if "black" in holds and want("black") and not (cheap_only and not all(ok for _, ok in res.values())):
        v = _screen_black(prog, small if frame is None else frame)
        res["black"] = (round(v, 4), v >= holds["black"]["limit"])
    return res


def _joint_candidates(holds, max_total):   # the exhaustive form's order (kept for its test; not used by v12_joint)
    """Index vectors over the laddered holds in increasing total index (ties: fewer settings changed, then lexicographic)."""
    names = list(holds)
    sizes = [len(holds[n]["ladder"]) for n in names]

    def parts(total, k):   # every bounded split of total over the holds k.. (a composition, never the full product)
        if k == len(sizes):
            if total == 0:
                yield ()
            return
        for i in range(min(total, sizes[k] - 1) + 1):
            for rest in parts(total - i, k + 1):
                yield (i,) + rest
    for total in range(0, min(max_total, sum(s - 1 for s in sizes)) + 1):
        level = sorted(parts(total, 0), key=lambda t: (sum(1 for i in t if i), t))
        for idx in level:
            yield dict(zip(names, idx))


JOINT_MAX_EVAL = 400   # renders per solve at most (θ0 + screens + joint + refinement), fixed (all six holds
                       # binding is 5^6 = 15,625 candidates; the most seen on test grades is 318)
JOINT_WINDOW = 2   # (B): each binding hold in floor - this .. floor + this (fixed; two holds that
                   # both cut chroma, the ceiling and the green cut, each need less together than screened alone)


def v12_joint(master, small, frame=None, intent=0.0, p90=None, p99=None, black_limit=None, hold_order=None):
    """-> (master, record). The v12 holds as one joint solve, screened form:
    θ0: the grade as generated, every limit tested on its final render; a hold whose limit passes there stays at
        identity (its limit is still tested on every candidate).
    (A) screens, side by side: each binding hold's own ladder with EVERY other setting at identity, each candidate the
        complete program judged pass / fail on that hold's limit; the first passing index is its floor (none: the
        ladder's end). No screen sees another hold's floor or value.
    (B) the joint pick: every combination with each binding hold in floor ± JOINT_WINDOW, each the complete
        program judged against ALL limits at once; least total ladder index (ties: fewer changed, then the holds'
        fixed alphabetical order); none feasible -> the count-based infeasible pick, recorded.
    (C) one joint refinement round: every changed setting at its pick or the fixed half step toward identity, together.
    A floor never ships as a setting by itself. hold_order (tests only) permutes the setup order; the result does not
    depend on it. The record: round count, floors, window, pick indices, values, limits."""
    import itertools
    P90 = CEIL_P90 if p90 is None else p90
    P99 = CEIL_P99 if p99 is None else p99
    nd, mi, holds = _joint_setup(master, small, intent, P90, P99, black_limit, frame)
    if hold_order is not None:
        holds = {k: holds[k] for k in hold_order if k in holds} | {k: v for k, v in holds.items() if k not in hold_order}
    names = sorted(holds)                                  # the fixed order of every tie-break
    ident = {n: 0 for n in names}

    def values(idx, half=None):
        out = {}
        for n in names:
            lad, i = holds[n]["ladder"], idx[n]
            if half and half.get(n):   # the fixed midpoint between ladder points i - 1 and i
                a, b = lad[i - 1], lad[i]
                out[n] = (1.0 + b) / 2 if a is None else (a + b) / 2   # ceiling: between no roll-off (1.0) and b
            else:
                out[n] = lad[i]
        return out

    def prog_of(idx, half=None):
        return _joint_program(nd, mi, holds, values(idx, half))
    want_all = _joint_limit_names(holds)
    rec = {"form": "joint, screened", "laddered": names, "window": JOINT_WINDOW, "refine_rounds": 1}
    p0 = prog_of(ident)
    r0 = _joint_limits(p0, holds, small, frame)
    rec["theta0"] = _lim_rec(r0)
    binding = [n for n in names if n in r0 and not r0[n][1]]
    rec["binding"] = binding
    if not binding:
        rec.update(feasible=True, floors={}, pick=dict(ident), values=_rounded(values(ident)), limits=_lim_rec(r0),
                   missed=[], evaluated=1)
        return p0, rec
    n_eval = 1
    floors = {}
    for n in binding:                                      # (A): side by side, each from θ0
        lad = holds[n]["ladder"]
        lo, hi = 0, len(lad) - 1                           # θ0 (index 0) fails; bisection over the FIXED ladder points,
        while hi - lo > 1:                                 # pass / fail only: the first passing point when the limit is
            mid = (lo + hi) // 2                           # monotone in the hold's own setting (none: the ladder's end)
            n_eval += 1
            if _joint_limits(prog_of({**ident, n: mid}), holds, small, frame, only={n})[n][1]:
                hi = mid
            else:
                lo = mid
        floors[n] = hi
    rec["floors"] = dict(floors)
    ranges = [range(max(0, floors[n] - JOINT_WINDOW), min(floors[n] + JOINT_WINDOW, len(holds[n]["ladder"]) - 1) + 1)
              for n in binding]
    cands = []
    for combo in itertools.product(*ranges):
        idx = {**ident, **dict(zip(binding, combo))}
        cands.append(((sum(idx.values()), sum(1 for v in idx.values() if v), tuple(idx[n] for n in names)), idx))
    cands.sort(key=lambda c: c[0])
    best = infeasible = infeasible_key = None
    capped = False
    for key, idx in cands:                                 # (B)
        if n_eval >= JOINT_MAX_EVAL:
            capped = True
            break
        n_eval += 1
        prog = prog_of(idx)
        res = _joint_limits(prog, holds, small, frame, cheap_only=True)
        if len(res) == len(want_all) and all(ok for _, ok in res.values()):
            best = (idx, prog, res)
            break
        k2 = (-sum(1 for _, ok in res.values() if ok),) + key
        if infeasible_key is None or k2 < infeasible_key:
            infeasible, infeasible_key = (idx, prog, res), k2
    rec["capped"] = capped
    if best is None:
        if infeasible is None:                             # capped before any joint candidate: θ0, recorded
            idx, prog, res = dict(ident), p0, r0
        else:
            idx, prog, res = infeasible
        rec.update(feasible=False, pick=dict(idx), values=_rounded(values(idx)), limits=_lim_rec(res), evaluated=n_eval,
                   missed=sorted(k for k in want_all if k in res and not res[k][1]),
                   not_measured=sorted(k for k in want_all if k not in res))
        return prog, rec
    idx, prog, res = best
    changed = [n for n in names if idx[n] > 0]
    pick, pick_key = (idx, None, prog, res), (2 * sum(idx.values()), len(changed), ())
    for combo in itertools.product((False, True), repeat=len(changed)):   # (C): one joint round
        if not any(combo):
            continue
        if n_eval >= JOINT_MAX_EVAL:                       # the pick from (B) stands
            rec["capped"] = True
            break
        half = dict(zip(changed, combo))
        n_eval += 1
        p2 = prog_of(idx, half)
        r2 = _joint_limits(p2, holds, small, frame, cheap_only=True)
        if len(r2) == len(want_all) and all(ok for _, ok in r2.values()):
            key = (2 * sum(idx.values()) - sum(combo), len(changed), tuple(not c for c in combo))
            if key < pick_key:
                pick, pick_key = (idx, half, p2, r2), key
    idx, half, prog, res = pick
    rec.update(feasible=True, pick={n: (idx[n] - 0.5 if half and half.get(n) else idx[n]) for n in names},
               values=_rounded(values(idx, half)), limits=_lim_rec(res), missed=[], evaluated=n_eval)
    return prog, rec


def _joint_limit_names(holds):
    return {"ceiling"} | ({"yellow", "whites", "shade", "black"} & set(holds)) | {n for n in holds if n.startswith("family_")}


def _rounded(vals):
    return {k: (None if v is None else round(float(v), 4)) for k, v in vals.items()}


def _lim_rec(res):
    return {k: {"value": v, "ok": bool(ok)} for k, (v, ok) in res.items()}




def _gate_print_core(nodes, print_preview, ceiling=True, route="print", finish=None, pre_gate=None,
                     white_finish=None):
    """gate_print's body. pre_gate: generate(gates="defer")'s out["pre_gate"] for style v12 (None = the default
    gates, byte-for-byte, plus the final damage block). v12 + jpeg runs, ON THE PRINT, what the "now" branch runs on
    the display master after its rich-curve scaling: the matte knee, no lift over a bright plain, the measured cast
    tint, the yellow / white / shade holds, the JPEG black hold (on the print preview itself when it is >= BLACK_PX on
    its long side: the host hands the full preview for JPEG), the colour and family ceilings; then the final damage
    gate. v12 + raw: not in the render yet (refused -> Plain; the backend keeps it in the generator). white_finish
    (default None = none): the print's white finish, a callable on (3, H, W) display code with .white / .knee (passed
    in by the host); every measure in the gate then sees it last, and the output records it."""
    if route != "print":
        raise ValueError("gate_print: the print route only (the lab-scan route gates on its own scan)")
    plain = lambda reason, **kw: {"status": "plain", "reason": reason, "master": None, "filmout": None,  # noqa: E731
                                  "colour_ceiling": None, **kw}
    nodes = [dict(n) for n in (nodes or [])]
    if not valid_nodes(nodes):
        return plain("no usable node")
    v12 = bool(pre_gate) and pre_gate.get("style") == "v12"
    if v12 and pre_gate.get("input_kind") != "jpeg":
        return plain("v12 raw: its holds do not run in the render yet")
    wf_rec = None
    if white_finish is not None:   # white / knee: finite numbers of any numeric type
        try:
            wf_rec = {"white": float(white_finish.white), "knee": float(white_finish.knee)}
        except (AttributeError, TypeError, ValueError):
            return plain("white finish without its white / knee")
        if not all(np.isfinite(v) for v in wf_rec.values()):
            return plain("white finish with a non-finite white / knee")
        if isinstance(getattr(white_finish, "params", None), dict):
            import copy
            wf_rec["params"] = copy.deepcopy(white_finish.params)   # a snapshot, not the caller's dict
    keep, keep_w = _FINISH[0], _WHITE_FINISH[0]
    try:
        _FINISH[0] = finish or print_finish
        _WHITE_FINISH[0] = white_finish
        full = np.clip(np.asarray(print_preview, np.float64), 0, None)
        small = _small(full)
        problems = []
        matte = {**MATTE, "knee": V12_MATTE_KNEE} if v12 else MATTE
        nudge = True
        if v12:   # no lift over an already bright plain picture, measured on the print
            pl = _display([dict(matte)], small)
            nudge = float(np.percentile(0.2126 * pl[0] + 0.7152 * pl[1] + 0.0722 * pl[2], 50)) <= JPEG_BRIGHT_P50
        master, ex_added, flags = (_exposure_gates(small, nodes, matte, nudge=nudge) if v12
                                   else _exposure_gates(small, nodes, MATTE))
        if _blocking(flags):
            return plain("damage gate", damage=flags)
        ceil = None
        if v12:
            intent = max([p[1] for d in master if d["op"] == "hue_vs_hue" for p in d["points"]
                          if YELLOW_FAMILY[0] <= p[0] <= YELLOW_FAMILY[1]] + [0.0])
            tint = float(pre_gate.get("cast_tint") or 0.0)
            if tint:
                master = [{"op": "white_balance", "temperature": 0.0, "tint": tint}] + \
                    [d for d in master if d["op"] != "white_balance"]
            frame = full if max(full.shape[:2]) >= BLACK_PX else None
            problems = []
            master, joint_rec = v12_joint(master, small, frame=frame, intent=intent)   # one joint solve on the final render
            ceil = {"joint": joint_rec["limits"].get("ceiling")}
            problems += [f"v12 joint solve {joint_rec}"]
            problems += [f"jpeg black hold measured on {'the print preview' if frame is not None else 'the 256 px preview'}"]
            flags = _damage(small, master)
        elif ceiling:
            master, ceil = colour_ceiling(master, small)
            flags = _damage(small, master)
        if _blocking(flags):   # the final picture, after every change
            return plain("damage gate (after the holds)" if v12 else "damage gate (after the ceiling)", damage=flags)
        out = {"status": "graded", "reason": "", "master": master, "filmout": print_scan_nodes(master),
               "print_tail": "print_scan", "gates_on": "print", "colour_ceiling": ceil, "damage": flags,
               "exposure_added": ex_added}
        if wf_rec is not None:
            out["white_finish"] = wf_rec
        if v12:
            out["problems"] = problems
            out["v12_holds"] = {"lemon_intent": float(intent), "form": "joint", "joint": joint_rec}
        return out
    except Exception as e:  # noqa: BLE001 (a failed gate is Plain print, never a failed render)
        return plain(f"gate failed: {type(e).__name__}")
    finally:
        _FINISH[0], _WHITE_FINISH[0] = keep, keep_w


def valid_nodes(nodes):
    """A pre-gate node list the checker accepts (with the matte appended)."""
    if not isinstance(nodes, list) or not nodes or not all(isinstance(n, dict) and n.get("op") in ALLOWED
                                                           for n in nodes):
        return False
    try:
        from . import load
        load(program_text(nodes + [dict(MATTE)]))
        return True
    except Exception:  # noqa: BLE001
        return False


def near_grey_cast(frame):
    """Mean CIELAB a* / b* of the near-grey mid-tone pixels of the plain picture (ACES 2.0 preview) and their share:
    numbers only. A green camera cast shows as a* below ~-2.5 on grey surfaces."""
    x = _small(np.clip(np.asarray(frame, np.float64), 0, None))
    keep = _FINISH[0]
    try:
        _FINISH[0] = None
        code = _display([dict(MATTE)], x)
    finally:
        _FINISH[0] = keep
    c = np.clip(code, 0, 1)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = np.tensordot(m, lin, 1) / np.array([0.95047, 1.0, 1.08883])[:, None, None]
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    L, a, b = 116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])
    neu = (np.hypot(a, b) < 10) & (L > 25) & (L < 85)
    if neu.mean() < 0.05:
        return {"share": round(float(neu.mean()), 2), "a": None, "b": None}
    return {"share": round(float(neu.mean()), 2), "a": round(float(a[neu].mean()), 1), "b": round(float(b[neu].mean()), 1)}


CAST_A_MAX = -2.5        # near-grey a* at or below this (green) ...
CAST_DOMINANT_MIN = 0.05 # ... while the picture has a real dominant colour (share of pixels with C >= 15) ...
CAST_LEAN_MIN = 90.0     # ... and the grey pixels lean at least this far (CIELAB hue degrees) from that colour
MODEL_EXPOSURE_STEP = 0.3   # the prompt's one exposure step (median luma below 0.40), snapped in expand()
CAST_TEMPERATURE = 0.10  # the model's warm / blue cast correction, one fixed value when it sets one
CAST_TINT = 0.10         # ... then this one tint (one constant when the test fires)


def measured_cast(frame):
    """-> (tint, record). A green camera cast measured, not guessed: the near-grey mid-tones lean green (a*
    <= CAST_A_MAX) AND away from the picture's own dominant colour (>= CAST_LEAN_MIN degrees), so the lean is not that
    colour spilling into the greys (a green wall, a sunflower field). Then tint = CAST_TINT, one constant. On a set of
    16 reference photos it fires on one, the one whose reference grade corrects a cast."""
    x = _small(np.clip(np.asarray(frame, np.float64), 0, None))
    keep = _FINISH[0]
    try:
        _FINISH[0] = None
        code = _display([dict(MATTE)], x)
    finally:
        _FINISH[0] = keep
    c = np.clip(code, 0, 1)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = np.tensordot(m, lin, 1) / np.array([0.95047, 1.0, 1.08883])[:, None, None]
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    L, a, b = 116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])
    C = np.hypot(a, b)
    neu, col = (C < 10) & (L > 25) & (L < 85), C >= 15
    rec = {"grey_share": round(float(neu.mean()), 2), "colour_share": round(float(col.mean()), 2), "tint": 0.0}
    if neu.mean() < 0.05 or col.mean() < CAST_DOMINANT_MIN:
        return 0.0, rec
    ga, gb = float(a[neu].mean()), float(b[neu].mean())
    lean = abs((np.degrees(np.arctan2(gb, ga)) - np.degrees(np.arctan2(b[col].mean(), a[col].mean())) + 180) % 360 - 180)
    rec.update(grey_a=round(ga, 1), grey_b=round(gb, 1), lean_deg=round(float(lean), 0))
    if ga <= CAST_A_MAX and lean >= CAST_LEAN_MIN:
        rec["tint"] = CAST_TINT
    return rec["tint"], rec


def _blocking(flags):
    """Damage that refuses a grade: crushed blacks or clipping beyond 6 %. Banding and posterisation are recorded,
    not blocking: on a 256 px preview they fire on ordinary photos (empty 8-bit levels in a few thousand pixels)."""
    bad = []
    for f in flags:
        if f.startswith("crushed"):
            bad.append(f)
        m = re.match(r"clipped highlights: ([0-9.]+) %", f)
        if m and float(m.group(1)) > 6.0:
            bad.append(f)
    return bad


# ---------------------------------------------------------------- the lab-scan route
# negative -> lab scan (no print) -> the grade AFTER the scan. The input is the scan's own SCENE LIGHT
# (linear Rec.709, grey 0.18, the per-frame scan adjustment applied), the grade is written in ACEScct on it,
# and the route sends the result back through its own scan finish (not ACES 2.0); previews and damage gates
# here use that finish when the caller passes it (`finish`), so an empty grade gives the scan back.
# The scan already carries contrast, colour and the operator's density: lighter bounds, no brightness nudge, a
# lighter matte, no film-out version.
SCAN_MATTE = {"op": "matte", "black": 0.03, "white": 6.0, "knee": 2.5, "ink": [1.0, 1.0, 1.0], "paper": [1.02, 1.0, 0.96]}
SCAN_BOUNDS = {"contrast": 1.1, "saturation": 1.25, "hue_sat_gain": 1.5}
SCAN_NOTE = """
THIS PICTURE IS A LAB SCAN of a colour negative: its contrast, colour and density are already rendered by the scan.
Grade lighter than usual: contrast 1.0-1.08, exposure 0, richness 0.3-0.6, object sat
1.05-1.3; keep the scan's character, only separate the colours and clean a cast."""


# ---------------------------------------------------------------- the lab workflow node
# The field list comes in as `workflow_spec` (passed by the worker; not copied
# here). Defaults: only the LIVE keys (density, C, M, Y; |key| <= KEYS_DEFAULT_MAX) unless the user's note
# asks for a re-develop field (exposure, stock, light + filter, push), so a normal job is one render.
KEYS_DEFAULT_MAX = 8
KEY_LOG = 0.025   # log density per key (as the film render records it)


def workflow_prompt(spec):
    lines = ["", "LAB WORKFLOW (the lab operator's controls; put them in \"workflow\"):"]
    for f in spec:
        rng = f.get("enum") or f.get("range")
        lines.append(f"- {f['name']}: {f['type']} {f.get('unit') or ''} {rng} default {f['default']} "
                     f"({'live' if f['live'] else 're-develop'})")
    lines.append("Keys: +1 density = darker; +1 y = more yellow, +1 m = more magenta, +1 c = more cyan (0.025 log "
                 "density each). Use only the live keys, |key| <= 8, unless the note asks for exposure, stock, light "
                 "+ filter or push; filter_mired needs light other than as-shot.")
    return "\n".join(lines)


def clean_workflow(w, spec, note=""):
    """-> (workflow dict with only spec'd fields, problems). Re-develop fields only when there is a note; keys
    clamped to the default limit; enums checked; filter only with a declared light."""
    problems, out = [], {}
    fields = {f["name"]: f for f in spec}
    if not isinstance(w, dict):
        return {}, ([] if w is None else ["workflow is not an object"])
    for k, v in w.items():
        f = fields.get(k)
        if f is None:
            problems.append(f"workflow.{k}: unknown, dropped")
            continue
        if not f["live"] and not (note or "").strip():
            if v not in (None, f["default"]):
                problems.append(f"workflow.{k}: re-develop field without a note, dropped")
            continue
        try:
            if f["type"] == "enum":
                if v is None or v in f["enum"]:
                    out[k] = v
                else:
                    problems.append(f"workflow.{k}: {v!r} not in the list, dropped")
                continue
            lo, hi = f["range"][0], f["range"][-1]
            if f["type"] == "int":
                v = int(round(float(v)))
                if f["live"]:
                    lo, hi = max(lo, -KEYS_DEFAULT_MAX), min(hi, KEYS_DEFAULT_MAX)
                if "range" in f and len(f["range"]) > 2:     # a listed set of ints (push_stops)
                    v = min(f["range"], key=lambda a: abs(a - v))
                else:
                    v = int(min(max(v, lo), hi))
            else:
                v = float(min(max(float(v), lo), hi))
            if v != f["default"]:
                out[k] = v
        except (TypeError, ValueError):
            problems.append(f"workflow.{k}: bad value, dropped")
    if "filter_mired" in out and out.get("light") in (None, "as-shot"):
        out.pop("filter_mired")
        problems.append("workflow.filter_mired without a declared light, dropped")
    return out, problems


def apply_keys(lin_hw3, w):
    """The LIVE keys on scene light (H, W, 3), as the film workflow applies them on (3, H, W): a per-channel
    multiplier 10**(-0.025 * (density + c|m|y)) for red / green / blue."""
    d = float(w.get("density_keys", 0) or 0)
    shift = -KEY_LOG * np.array([d + (w.get("c_keys") or 0), d + (w.get("m_keys") or 0), d + (w.get("y_keys") or 0)])
    return lin_hw3 * (10.0 ** shift)


def _scan_bounds(nodes):
    out = []
    for d in nodes:
        d = dict(d)
        if d["op"] == "contrast":
            d["amount"] = min(d["amount"], SCAN_BOUNDS["contrast"])
        if d["op"] == "saturation":
            d["amount"] = min(d["amount"], SCAN_BOUNDS["saturation"])
        if d["op"] == "hue_vs_sat":
            d["points"] = [[p[0], min(p[1], SCAN_BOUNDS["hue_sat_gain"])] + list(p[2:]) for p in d["points"]]
        out.append(d)
    return out


def generate(frames, note="", driver="model", model=None, timeout=TIMEOUT_S, api_key=None, retries=1,
             workspace_id=None, route="print", finish=None, workflow_spec=None, print_tail="filmout",
             print_preview=None, colour_ceiling=False, hue_guard=False, gates="now", style="today", cast_hint=False,
             cast_rule=True, input_kind="raw", moves_target=None, sky_hue_max=None, film_black=None, plain_ref=None,
             round11=False, round13=False, round14=False, ev100=None, round15=False, round16=False, round16b=False,
             round16c=False, round16d=False, clip_mask=None, round16e=False):
    """Options (film route, off by default unless said):
    round15: round14, then black_15 (the black measured on a lift-in-preview, a deep-shadow lever).
    round14: round13's spread hold, then the sky step (sky_14): the frozen shared sky region (cierra.skymask, from the
    UNGRADED picture and the plate's EV100), a joint search of model-hue-node scale x sky-pull scale with the pull's
    added halo and the final preview p50 as hard constraints. ev100 is required for it.
    round13: round11's holds plus the spread hold on the model's own hue nodes (spread_hold_13).
    round11: after the moves, the yellow-olive hue floor (hold_olive_hue), the bright-sky lightness rule
    (hold_sky_light, auto grade only).
    plain_ref (film route): the ungraded film picture's path as a finish (the plain table) or PlainImage(a stored
    ungraded render) - the start the film-route holds measure moves from; None = the empty program.
    print_tail (route "print"): "filmout" (default, the recorder route's tail) or "print_scan" (print_scan_nodes).
    print_preview (route "print", print_tail "print_scan"): the print's display-linear light (H, W, 3) as the product
    will grade it; when given, exposure and damage gates run on it through `finish` (default print_finish) instead of
    the display master through ACES 2.0, so a lit night scene is not pulled down for clipping the print does not have.
    colour_ceiling (route "print" with print_preview, or route "scan" through its finish): the strongest colours rolled
    off to the reference grades' range on the print (colour_ceiling()). hue_guard: the strict sky / man-made colour
    note in the prompt and guard_hue_moves() on the reply. gates="off" / False (route "scan" only): no exposure nudge,
    damage gates or clipping steps, the program as the model wrote it (sanitize, scan bounds and the checker still
    run). gates="defer" (route "print"): return the checker-loaded pre-gate nodes as r["nodes"] with no gates; the
    host runs gate_print() on the real print later. The model still sees only numbers about the scene light."""
    if input_kind not in ("raw", "jpeg"):
        raise ValueError(f"input_kind {input_kind!r}: 'raw' or 'jpeg'")
    if round16e:   # 16d with the JPEG-route limits; no clip mask
        if clip_mask is not None:
            raise ValueError("round16e runs without a clip mask")
        if round16b or round16c:
            raise ValueError("round16e excludes round16b / round16c")
        round16d = True
    jw, jc = (P50_16E_J_WINDOW, BLACK16E_J_CEIL) if round16e else (P50_16_WINDOW, None)
    if round16d and (round16b or round16c):   # 16d means NO ceiling fallback; refuse a mix that re-enables it
        raise ValueError("round16d excludes round16b / round16c")
    if clip_mask is not None:   # rebuilt JPEG highlights out of every grade statistic
        frames = cap_masked_light(frames, clip_mask)
    if style not in ("today", "v12"):
        raise ValueError(f"style {style!r}: 'today' or 'v12'")
    gates = {True: "now", False: "off"}.get(gates, gates) if isinstance(gates, bool) else gates
    if gates not in ("now", "defer", "off"):
        raise ValueError(f"gates {gates!r}: 'now', 'defer' or 'off'")
    if gates == "defer" and route != "print":
        raise ValueError("gates='defer' is for the print route")
    if gates == "off" and route != "scan":
        raise ValueError("gates='off' is for the lab-scan route (optional there, EZUL_LABSCAN_AUTOGRADE_GATES)")
    if print_tail not in PRINT_TAILS:
        raise ValueError(f"print_tail {print_tail!r}: one of {PRINT_TAILS}")
    on_print = route == "print" and print_tail == "print_scan" and print_preview is not None
    _FINISH[0] = finish if route == "scan" else ((finish or print_finish) if on_print else finish)   # finish on print: a PreviewFinish
    _PLAIN_FINISH[0] = plain_ref
    try:
        args = (frames, note, driver, model, timeout, api_key, retries, workspace_id, route,
                workflow_spec if route == "scan" else None, print_tail if route == "print" else "filmout",
                print_preview if on_print else None, colour_ceiling and (on_print or route == "scan"), hue_guard,
                gates, style, cast_hint, cast_rule, input_kind, moves_target, sky_hue_max, film_black,
                round11 or round13 or round14 or round15 or round16 or round16b or round16c or round16d)   # the report-only audit for every option with the olive / sky / texture holds
        film = getattr(_FINISH[0], "matte_last", False)
        if (round14 or round15 or round16 or round16b or round16c or round16d) and film:
            kw = {"round13": False, "no_sky": True}
            r16 = round16 or round16b or round16c or round16d
            r = _generate(*args, **kw)
            r = spread_hold_13(r, args, frames, kw)
            # 16d: 16c's film candidates WITHOUT the ceiling fallback, so a
            # sky no pull can bring under the ceiling gets no pull; element 0 = the pick without the fallback
            r = sky_14(r, args, frames, kw, ev100, round16=r16, ceil_fallback=round16b or round16c,
                       keep_ranked=FILM16C_MAX_TRIES if (round16c or round16d) else 0,
                       **({"p50_window": P50_16E_J_WINDOW} if round16e else {}))   # 16d's call unchanged
            if round16c or round16d:   # every film candidate gets the black step on its own; element 0 = the pick
                fc = r.pop("film_candidates", None) or [r]
                bk = {"black_ceil": jc} if jc is not None else {}   # 16d's call stays exactly as before
                done = [black_15(c, frames, jw, **bk) for c in fc]
                for i, c in enumerate(done):
                    c.pop("film_candidates", None)
                    c["film_rank"] = i
                out = dict(done[0])
                out["film_candidates"] = done
                return out
            return (black_15(r, frames, jw if r16 else None, **({"black_ceil": jc} if jc is not None else {}))
                    if (round15 or r16) else r)
        r = _generate(*args, round13=round13)
        if round13 and film:
            r = spread_hold_13(r, args, frames)
        return r
    finally:
        _FINISH[0] = None
        _PLAIN_FINISH[0] = None


def _generate(frames, note, driver, model, timeout, api_key, retries, workspace_id, route, workflow_spec=None,
              print_tail="filmout", print_preview=None, ceiling=False, hue_guard=False, gates="now", style="today",
              cast_hint=False, cast_rule=True, input_kind="raw", moves_target=None, sky_hue_max=None, film_black=None,
              round11=False, hue_scale=1.0, round13=False, no_sky=False):
    """-> dict(status, reason, name, about, master, filmout, problems, damage, usage, seconds, driver). Never raises
    for a bad or failed grade: that is status "plain" with the reason (error TYPE only, no bodies)."""
    t0 = time.monotonic()
    plain = lambda reason, **kw: {"status": "plain", "reason": reason, "master": None, "filmout": None,  # noqa: E731
                                  "seconds": round(time.monotonic() - t0, 2), "driver": str(driver), **kw}
    desc = describe(frames)
    if style == "v12" and cast_hint:   # near-grey cast, a number the model judges (off: it read a green wall as a cast)
        desc["near_grey_cast"] = near_grey_cast(frames if isinstance(frames, np.ndarray) and frames.ndim == 3
                                                else list(frames)[len(list(frames)) // 2])
    first = frames if isinstance(frames, np.ndarray) and frames.ndim == 3 else list(frames)[len(list(frames)) // 2]
    usage = {}
    try:
        if driver == "rules":
            g = rules_grade(desc)
        else:
            if driver == "model":
                import anthropic
                from .llm import AnthropicProvider
                prov = AnthropicProvider(model=model or MODEL, effort="medium", max_tokens=6000)
                kw = {"api_key": api_key} if api_key else {}
                if workspace_id:  # keys not scoped to a workspace need the header
                    kw["default_headers"] = {"anthropic-workspace-id": workspace_id}
                prov.client = anthropic.Anthropic(timeout=timeout, max_retries=retries, **kw)
            elif driver == "small":
                from .llm import OpenWeightProvider
                prov = OpenWeightProvider()
            else:
                prov = driver
            system = SYSTEM + (HUE_GUARD_NOTE if hue_guard else "") + (V12_NOTE if style == "v12" else "") + \
                (V12_CAST_NOTE if style == "v12" and cast_hint else "") + \
                (SCAN_NOTE if route == "scan" else "")
            if workflow_spec:
                system += workflow_prompt(workflow_spec) + (V12_SCAN_KEYS_NOTE if style == "v12" else "")
            text = prov.complete(system, build_user(desc, note))
            usage = dict(getattr(prov, "last_usage", {}) or {})
            g = parse_reply(text)
    except Exception as e:  # noqa: BLE001  (fallback to Plain print is the contract)
        return plain(f"driver failed: {type(e).__name__}", usage=usage)
    if driver != "rules" and isinstance(g, dict) and "nodes" in g:
        # a model / provider answers in the compact schema only, so every value goes
        # through expand()'s snaps; a node list would skip them (sanitize only clamps)
        return plain("the model answered a node list, not the compact schema", usage=usage,
                     problems=["model reply with 'nodes' refused (compact schema only)"])
    nodes, problems = sanitize(g.get("nodes") if "nodes" in g else expand(g, style))
    workflow = {}
    if workflow_spec:
        workflow, wp = clean_workflow(g.get("workflow"), workflow_spec, note)
        problems += wp
    # previews and gates see the scene light with the live keys applied (re-develop fields cannot be previewed here)
    base_frame = np.clip(np.asarray(first, np.float64), 0, None)
    small = _small(apply_keys(base_frame, workflow) if workflow else base_frame)
    if hue_guard:   # on the scene light: where the colour families are in the frame
        nodes, hp = guard_hue_moves(nodes, small)
        problems += hp
    if style == "v12":   # the v12 hue moves only; an already rich sky not pushed further
        nodes, hp = v12_hue_policy(nodes, small)
        problems += hp
        nodes, hp = cap_rich_sky(nodes, small, chroma_min=0.0 if input_kind == "jpeg" else None)
        problems += hp
    if hue_scale != 1.0:   # spread hold: the model's own hue nodes toward identity, before any hold
        nodes = scale_model_hue_nodes(nodes, hue_scale)
    if print_preview is not None:   # print_tail "print_scan" with the print: the gates see the print (generate())
        small = _small(np.clip(np.asarray(print_preview, np.float64), 0, None))
    if route == "scan":
        nodes = _scan_bounds(nodes)
    matte = SCAN_MATTE if route == "scan" and style != "v12" else MATTE   # v12: the v12 matte on every route
    if style == "v12":   # the v12 matte's highlight roll-off is 0.75 stop wide
        matte = {**matte, "knee": V12_MATTE_KNEE}
    if not nodes:
        return plain("no usable node", problems=problems, usage=usage)
    try:
        from . import load
        load(program_text(nodes + [dict(matte)]))
    except Exception as e:  # noqa: BLE001
        return plain(f"checker rejected the grade: {type(e).__name__}", problems=problems, usage=usage)
    if gates == "defer":   # the gates run later, on the real print (gate_print, inside the render)
        pre = None
        if style == "v12":   # the v12 pre-gate steps travel with the deferred nodes
            if input_kind == "jpeg":   # the same rich-curve scaling the "now" branch applies before its gates
                nodes = [{**d, "points": [[x, round(x + (y - x) * JPEG_RICHNESS, 4)] for x, y in d["points"]]}
                         if d["op"] == "sat_vs_sat" else d for d in nodes]
            tint = measured_cast(base_frame)[0] if (cast_rule and route == "print") else 0.0
            pre = {"style": "v12", "input_kind": input_kind, "cast_tint": float(tint or 0.0)}   # tint: applied after the gates, as "now"
        return {"status": "graded", "reason": "", "name": str(g.get("name", ""))[:60],
                "about": str(g.get("about", ""))[:200], "nodes": nodes, "master": None, "filmout": None,
                "problems": problems, "gates": "deferred", "reply": g if driver != "rules" else None, "usage": usage,
                "seconds": round(time.monotonic() - t0, 2),
                "driver": "rules" if driver == "rules" else (usage.get("model") or str(driver)),
                **({"pre_gate": pre} if pre is not None else {})}
    if gates == "off":     # lab-scan route with its gates switched off: the grade as written, plus the matte
        master, ex_added, flags = nodes + [dict(matte)], 0.0, None
    else:
        nudge = True
        if style == "v12" and input_kind == "jpeg":
            nodes = [{**d, "points": [[x, round(x + (y - x) * JPEG_RICHNESS, 4)] for x, y in d["points"]]}
                     if d["op"] == "sat_vs_sat" else d for d in nodes]
        if style == "v12":   # no lift over an already bright plain picture (JPEG and RAW: bright phone plates
            # sat at plain p50 0.43-0.54 and the lift took the grade to 0.52-0.57). It only withholds the lift.
            pl = _display([dict(matte)], small)
            nudge = float(np.percentile(0.2126 * pl[0] + 0.7152 * pl[1] + 0.0722 * pl[2], 50)) <= JPEG_BRIGHT_P50
        _gn = []
        master, ex_added, flags = _exposure_gates(small, nodes, matte, 0.0 if route == "scan" else None, nudge=nudge,
                                                  keep_mids=style == "v12" and input_kind == "raw", notes=_gn)
        problems += _gn
    if flags and _blocking(flags):
        return plain("damage gate", damage=flags, problems=problems, usage=usage)
    yellow = whites = None
    if style == "v12":   # every object keeps its own hue: yellow not turned orange by the rich curve; matte whites
        intent = max([p[1] for d in master if d["op"] == "hue_vs_hue" for p in d["points"]
                      if YELLOW_FAMILY[0] <= p[0] <= YELLOW_FAMILY[1]] + [0.0])
        if cast_rule and route == "print":   # a measured green camera cast (measured_cast), never the model's guess
            tint, cast = measured_cast(base_frame)
            if tint:
                master = [{"op": "white_balance", "temperature": 0.0, "tint": tint}] + \
                    [d for d in master if d["op"] != "white_balance"]
        if input_kind == "jpeg":   # the six JPEG holds as one joint solve on the final render
            master, _jr = v12_joint(master, small, frame=base_frame if print_preview is None else None, intent=intent)
            problems += [f"v12 joint solve {_jr}"]
            yellow = {"joint": _jr["limits"].get("yellow")}
            whites = {"joint": _jr["limits"].get("whites")}
        else:
            master, yellow = hold_yellow(master, small, lemon_intent=intent)
            master, whites = hold_whites(master, small)
            master, _sh = hold_shade(master, small)
            problems += [f"shade hold {_sh}"] if _sh.get("applied") else []
        if input_kind != "jpeg":   # the reference green range on RAW too (test greens reached C p90 64 / 75)
            master, _rf = family_ceiling(master, small)
            problems += [f"family ceiling {_rf}"] if any(v.get("applied") for v in _rf.values()) else []
            master, _ng = night_rich_guard(master, small, matte)
            problems += [f"night rich guard {_ng}"] if _ng.get("applied") else []
            master, _cr = colour_ceiling(master, small, RAW_CEIL_P90, RAW_CEIL_P99)   # the reference colour range on RAW's display grade too
            problems += [f"colour ceiling {_cr}"] if _cr.get("applied") else []
            master, _mh = hold_mids(master, small, matte, frame=base_frame if print_preview is None else None)
            problems += [f"mids hold {_mh}"] if _mh.get("applied") else []
            # the reference black range on RAW too (the matte's veil alone gives 0.007 on a true black, 0.10+ on lifted phone shadows)
            film = getattr(_FINISH[0], "matte_last", False)
            if film and sky_hue_max is not None:      # film route, before the moves (it also lifts the spread)
                master, _sk = hold_sky_hue(master, small, sky_hue_max)
                problems += [f"sky hue hold {_sk}"] if _sk.get("applied") else []
            fb = film_black if (film and film_black is not None) else (None, None)
            master, _rb = hold_black(master, small, frame=base_frame if print_preview is None else None, limit=fb[0])
            problems += [f"black floor hold {_rb}"] if _rb.get("applied") else []
            master, _rc = hold_black_ceiling(master, small, frame=base_frame if print_preview is None else None, limit=fb[1])
            problems += [f"black ceiling hold {_rc}"] if _rc.get("applied") else []
            if moves_target is not None and getattr(_FINISH[0], "matte_last", False):   # film route
                master, _mv = hold_moves(master, small, base_frame, moves_target)
                problems += [f"moves hold {_mv}"] if _mv.get("applied") else []
                master, _sr = hold_spread_rotate(master, small, base_frame, moves_target)
                problems += [f"spread rotation {_sr}"] if _sr.get("applied") else []
                if _mv.get("applied") or _sr.get("applied"):
                    master, _cr2 = colour_ceiling(master, small, RAW_CEIL_P90, RAW_CEIL_P99)
                    problems += [f"colour ceiling after moves {_cr2}"] if _cr2.get("applied") else []
            if round11 and getattr(_FINISH[0], "matte_last", False):   # film route: olive floor, bright-sky light
                master, _ol = hold_olive_hue(master, small)
                problems += [f"olive hue floor {_ol}"] if _ol.get("applied") else []
                master, _sl = ((master, {"applied": False, "skip": "round 14: sky after the joint search"}) if no_sky else
                               sky_light_13(master, small, base_frame) if round13 else hold_sky_light(master, small))
                problems += [f"sky lightness {_sl}"] if _sl.get("applied") else []
                problems += [f"round 11 unresolved {k}: {r['unresolved']}" for k, r in
                             (("olive", _ol), ("sky", _sl)) if r.get("unresolved")]
                problems += round11_audit(master, small, base_frame)
        flags = _damage(small, master) if flags is not None else None
        if flags and _blocking(flags):   # the holds can add blocking damage after the gates
            return plain("damage gate (after the holds)", damage=flags, problems=problems, usage=usage)
    if route == "scan":
        ceil = None
        if ceiling:   # the same knee ceiling, measured through the scan's own finish (default off)
            master, ceil = colour_ceiling(master, small)
            flags = _damage(small, master) if flags is not None else None
            if flags and _blocking(flags):   # the final damage check
                return plain("damage gate (after the ceiling)", damage=flags, problems=problems, usage=usage)
        base = [d for d in master if d["op"] != "matte"]
        program = {"finish": "scan", "workflow": workflow,
                   "nodes": base + matte_as_curves(matte["black"], matte["white"], matte["knee"], matte["ink"],
                                                   matte["paper"])}
        return {"status": "graded", "reason": "", "name": str(g.get("name", ""))[:60],
                "about": str(g.get("about", ""))[:200], "master": master, "filmout": None, "scan_program": program, "colour_ceiling": ceil,
                "problems": problems, "damage": flags, "exposure_added": ex_added, "yellow_hold": yellow,
                "reply": g if driver != "rules" else None, "usage": usage, "seconds": round(time.monotonic() - t0, 2),
                "driver": "rules" if driver == "rules" else (usage.get("model") or str(driver))}
    ceil = None
    if print_tail == "print_scan" and ceiling:
        master, ceil = colour_ceiling(master, small)
        flags = _damage(small, master)
        if flags and _blocking(flags):   # the final damage check
            return plain("damage gate (after the ceiling)", damage=flags, problems=problems, usage=usage)
    if print_tail == "print_scan":
        return {"status": "graded", "reason": "", "name": str(g.get("name", ""))[:60],
                "about": str(g.get("about", ""))[:200], "master": master, "filmout": print_scan_nodes(master),
                "print_tail": "print_scan", "gates_on": "print" if print_preview is not None else "display master", "colour_ceiling": ceil,
                "problems": problems, "damage": flags, "exposure_added": ex_added, "yellow_hold": yellow,
                "reply": g if driver != "rules" else None, "usage": usage, "seconds": round(time.monotonic() - t0, 2),
                "driver": "rules" if driver == "rules" else (usage.get("model") or str(driver))}
    desat, red = None, None
    fo = filmout_nodes(master)
    red = sky_red(fo, small)
    for dv in (0.8, 0.65, 0.5):
        if red is None or red >= SKY_RED_MIN:
            break
        desat = dv
        fo = filmout_nodes(master, dv)
        red = sky_red(fo, small)
    return {"status": "graded", "reason": "", "name": str(g.get("name", ""))[:60], "about": str(g.get("about", ""))[:200],
            "master": master, "filmout": fo, "problems": problems, "damage": flags,
            "filmout_sky_red_p10": None if red is None else round(red, 3), "filmout_sky_desat": desat,
            "exposure_added": ex_added, "yellow_hold": yellow, "reply": g if driver != "rules" else None,
            "usage": usage, "seconds": round(time.monotonic() - t0, 2), "driver": "rules" if driver == "rules" else
            (usage.get("model") or str(driver))}


def autograde(scene_light_linear, stock=None, note=None, mode="model", api_key=None, timeout_s=TIMEOUT_S, retries=1,
              workspace_id=None, route="print", finish=None, workflow_spec=None, print_tail="filmout",
              print_preview=None, colour_ceiling=False, hue_guard=False, gates="now", style="today",
              cast_hint=False, cast_rule=True, input_kind="raw"):
    """The worker's interface. scene_light_linear: one (H, W, 3) scene-linear Rec.709 array, or a list of
    frames for a clip (ONE grade for the whole clip). mode: "model" | "rules" | "small". The key comes in as
    `api_key` (never read from disk here). `stock` is accepted for the interface and not used yet (the film-out
    defaults are the default print's). Returns used / program (the film-out node list) / plain / why / model / tokens /
    seconds, plus master (the display grade) for previews."""
    r = generate(scene_light_linear, note=note or "", driver=mode, timeout=timeout_s, api_key=api_key, retries=retries,
                 workspace_id=workspace_id, route=route, finish=finish, workflow_spec=workflow_spec,
                 print_tail=print_tail, print_preview=print_preview, colour_ceiling=colour_ceiling, hue_guard=hue_guard,
                 gates=gates, style=style, cast_hint=cast_hint, cast_rule=cast_rule, input_kind=input_kind)
    u = r.get("usage") or {}
    # route "scan": the input is the scan's scene light (linear Rec.709, grey 0.18) and
    # `program` is {"finish": "scan", "nodes": [...]}: apply the nodes in ACEScct to that scene light, then the route's
    # own scan finish. Pass `finish` (lin (3, H, W) -> display code) so previews and gates see what the user will.
    # route "print": print_tail "print_scan" gives the program for the print scan (print_scan_nodes); with
    # print_preview (the print's display-linear light) the gates run on the print. gates="defer": "program" is None and
    # "nodes" holds the pre-gate list; the host renders gate_print(nodes, <print at ~256 px>)["filmout"].
    prog = r.get("scan_program") if route == "scan" else r.get("filmout")
    return {"used": r["status"] == "graded", "program": prog, "master": r.get("master"),
            "plain": r["status"] != "graded", "why": r.get("reason", ""), "model": u.get("model") or mode,
            "tokens_in": int(u.get("input_tokens", 0)) + int(u.get("cache_read_tokens", 0)) + int(u.get("cache_write_tokens", 0)),
            "tokens_out": int(u.get("output_tokens", 0)), "seconds": r.get("seconds"), "name": r.get("name"),
            "about": r.get("about"), "damage": r.get("damage"), "nodes": r.get("nodes"),
            "colour_ceiling": r.get("colour_ceiling"), "gates": r.get("gates", "done" if r["status"] == "graded" else None),
            **({"pre_gate": r["pre_gate"]} if r.get("pre_gate") else {})}   # v12's deferred pre-gate steps (absent otherwise)

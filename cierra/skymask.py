"""The sky region used by Cierra's sky rule and by the check that measures it.

The region and the eligibility are computed ONCE per scene from the UNGRADED plain film picture and frozen; every
candidate grade, the rule and the check use that region. Pure numpy + scipy.ndimage; no project imports, and a test pins
the file's sha256 so the rule and the check always run the same bytes.

Definition (all on the plain picture, sRGB 8-bit display code, CIELAB D65 by the explicit sRGB formula below):
  mask      hue 200 < h < 300 degrees (open interval), chroma C* > 8, rows above floor(0.40 * height) only
  share     mask share of the whole frame >= 0.04
  outdoor   >= 0.5 of the mask in connected regions (4-connected) touching the top row, AND the median local (5 x 5,
            reflected borders) L* std inside the mask <= 8.0
  bright    mean plain L* on the mask >= 50
  day       EV100 >= 8 (from the scene record, passed in)
  eligible  = share and outdoor and bright and day
Measuring: graded and plain must be on ONE grid (same size); a picture on another grid gets the mask through
resize_mask (area coverage >= 0.5), and BOTH pictures of a comparison must be on that same grid.
"""
import numpy as np

HUE_LO, HUE_HI, CHROMA_MIN, TOP = 200.0, 300.0, 8.0, 0.40
MIN_SHARE, TOUCH_TOP, SMOOTH_L, PLAIN_L_MIN, EV100_MIN = 0.04, 0.5, 8.0, 50.0, 8.0


def lab(rgb8):
    """(H, W, 3) uint8 sRGB -> L*, a*, b* (H, W) each, D65."""
    c = np.asarray(rgb8, np.float64) / 255.0
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
    xyz = (lin @ m.T) / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
    return 116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])


def region(plain_rgb8, ev100):
    """-> (mask (H, W) bool, record dict). The frozen region and its eligibility, from the plain picture."""
    from scipy import ndimage
    rgb = np.asarray(plain_rgb8)
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
        raise ValueError("plain picture must be (H, W, 3) uint8")
    if ev100 is None or not np.isfinite(float(ev100)):
        raise ValueError("ev100 missing")
    L, a, b = lab(rgb)
    h = np.degrees(np.arctan2(b, a)) % 360
    m = (h > HUE_LO) & (h < HUE_HI) & (np.hypot(a, b) > CHROMA_MIN)
    m[int(np.floor(m.shape[0] * TOP)):] = False
    share = float(m.mean())
    rec = {"share": share, "ev100": float(ev100)}
    touch = smooth = plain_L = None
    if m.any():
        lab_, _ = ndimage.label(m)
        top = np.unique(lab_[0][lab_[0] > 0])
        touch = float(np.isin(lab_, top).sum() / m.sum()) if top.size else 0.0
        mu = ndimage.uniform_filter(L, 5)
        sd = np.sqrt(np.maximum(ndimage.uniform_filter(L * L, 5) - mu * mu, 0))
        smooth = float(np.median(sd[m]))
        plain_L = float(L[m].mean())
    rec.update(touch_top=touch, sky_L_std=smooth, plain_L=plain_L)
    why = []
    if share < MIN_SHARE:
        why.append("share")
    if touch is None or touch < TOUCH_TOP:
        why.append("not touching the top")
    if smooth is None or smooth > SMOOTH_L:
        why.append("not smooth")
    if plain_L is None or plain_L < PLAIN_L_MIN:
        why.append("not bright")
    if float(ev100) < EV100_MIN:
        why.append("not day")
    rec["eligible"] = not why
    rec["why_not"] = why
    return m, rec


def _check_mask(mask):
    m = np.asarray(mask)
    if m.ndim != 2 or m.dtype != bool or 0 in m.shape:
        raise ValueError("mask must be a non-empty 2-D bool array")
    return m


def resize_mask(mask, shape):
    """The frozen mask on another grid (H, W) of the SAME framing: a target pixel is in the region when >= half of its
    footprint is (area coverage, exact box integration). Refuses an aspect-ratio change of more than 1 %."""
    m = _check_mask(mask)
    H, W = m.shape
    h, w = (int(x) for x in shape)
    if h <= 0 or w <= 0:
        raise ValueError("bad target shape")
    if (h, w) == (H, W):
        return m.copy()
    if abs((W / H) / (w / h) - 1) > 0.01:
        raise ValueError("aspect ratio differs: not the same framing")
    c = np.zeros((H + 1, W + 1))
    c[1:, 1:] = np.cumsum(np.cumsum(m.astype(np.float64), 0), 1)

    def cum(y, x):   # integral of the mask over [0, y) x [0, x), y and x real
        y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int)
        y1, x1 = np.minimum(y0 + 1, H), np.minimum(x0 + 1, W)
        fy, fx = y - y0, x - x0
        a, b = c[y0][:, x0], c[y0][:, x1]
        d, e = c[y1][:, x0], c[y1][:, x1]
        return (a * (1 - fy)[:, None] * (1 - fx)[None] + b * (1 - fy)[:, None] * fx[None]
                + d * fy[:, None] * (1 - fx)[None] + e * fy[:, None] * fx[None])
    ys, xs = np.arange(h + 1) * H / h, np.arange(w + 1) * W / w
    I = cum(ys, xs)
    cover = (I[1:, 1:] - I[:-1, 1:] - I[1:, :-1] + I[:-1, :-1]) / ((H / h) * (W / w))
    return cover >= 0.5


def sky_change(graded_rgb8, plain_rgb8, mask):
    """Mean L* (graded) - mean L* (plain) on the frozen mask, both pictures and the mask on ONE grid (same H, W).
    None if the mask is empty."""
    g, p, m = np.asarray(graded_rgb8), np.asarray(plain_rgb8), _check_mask(mask)
    for x in (g, p):
        if x.ndim != 3 or x.shape[2] != 3 or x.dtype != np.uint8:
            raise ValueError("pictures must be (H, W, 3) uint8")
    if g.shape != p.shape or m.shape != g.shape[:2]:
        raise ValueError("graded, plain and mask must be on one grid")
    if not m.any():
        return None
    return float(lab(g)[0][m].mean() - lab(p)[0][m].mean())

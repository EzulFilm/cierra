"""cierra.autograde: the description carries no pixels, the compact schema expands and clamps, every bad or failed
grade falls back to Plain print, a clip gets one grade, and the film-out route only uses film-print ops."""

import json

import numpy as np
import pytest

from cierra import autograde as A


@pytest.fixture(scope="module")
def frame():
    rng = np.random.default_rng(0)
    h, w = 120, 160
    x = np.zeros((h, w, 3))
    x[: h // 3] = [0.25, 0.45, 0.9]                       # a blue sky
    x[h // 3:] = [0.12, 0.2, 0.06]                         # foliage
    x[2 * h // 3:, w // 3: 2 * w // 3] = [0.5, 0.25, 0.08]  # a warm object
    return x * (1 + 0.05 * rng.standard_normal((h, w, 1)))


class Reply:
    def __init__(self, text):
        self.text, self.last_usage = text, {"model": "fake", "input_tokens": 1000, "output_tokens": 100}

    def complete(self, system, user):
        assert "Numbers about the photo" in user and "pixels" not in user.lower()
        return self.text


GOOD = {"name": "Test", "about": "t", "exposure": 0.3, "contrast": 1.12, "shadow_lift": 0.02, "density": 0.01,
        "richness": 0.8, "objects": [{"hue": 340, "sat": 1.2, "shift": 6, "lum": 0}, {"hue": 200, "sat": 1.1, "lum": -0.03}]}


def test_description_is_small_numbers_only(frame):
    d = A.describe(frame)
    s = json.dumps(d)
    assert len(s) < 3000 and set(d) >= {"luma_acescct_percentiles", "hue_bins", "grid", "skin_tone_range_share"}
    assert all(isinstance(g["luma"], float) for g in d["grid"]) and len(d["grid"]) == 9


def test_compact_schema_expands_and_clamps():
    nodes = A.expand({**GOOD, "contrast": 3.0, "exposure": -9, "objects": GOOD["objects"] * 3})
    c = next(n for n in nodes if n["op"] == "contrast")
    # the exposure is snapped to {0, MODEL_EXPOSURE_STEP}, so a -9 gives no exposure node
    assert c["amount"] == 1.2 and not any(n["op"] == "exposure" for n in nodes)
    assert len(next(n for n in nodes if n["op"] == "hue_vs_sat")["points"]) == 4
    assert {n["op"] for n in nodes} <= A.ALLOWED


def test_good_reply_gives_a_grade_and_a_filmout_in_film_print_ops(frame):
    r = A.generate(frame, driver=Reply(json.dumps(GOOD)))
    assert r["status"] == "graded" and r["master"][-1]["op"] == "matte"
    assert {n["op"] for n in r["filmout"]} <= A.ALLOWED          # the matte became curves
    a = A.autograde(frame, mode=Reply(json.dumps(GOOD)))
    assert a["used"] and not a["plain"] and a["tokens_out"] == 100


@pytest.mark.parametrize("text", ["no json here", "{\"nodes\": [{\"op\": \"lut\", \"path\": \"/etc/passwd\"}]}",
                                  "{\"nodes\": [{\"op\": \"exposure\", \"stops\": 0.2, \"mask\": \"face\"}, "
                                  "{\"op\": \"glow\"}]}"])
def test_bad_replies_fall_back_or_are_cleaned(frame, text):
    r = A.generate(frame, driver=Reply(text))
    if r["status"] == "graded":                                   # masks dropped, unknown ops dropped
        assert all("mask" not in n for n in r["master"]) and all(n["op"] != "glow" for n in r["master"])
    else:
        assert r["master"] is None and r["reason"]


def test_failing_driver_is_plain_print_with_the_error_type_only(frame):
    class Boom:
        def complete(self, s, u):
            raise TimeoutError("secret body that must not travel")
    r = A.generate(frame, driver=Boom())
    assert r["status"] == "plain" and r["reason"] == "driver failed: TimeoutError" and "secret" not in json.dumps(r)


def test_a_clip_gets_one_description_pooled_over_frames(frame):
    clip = [frame * k for k in np.linspace(0.8, 1.2, 20)]
    assert A.describe(clip)["frames_pooled"] == 9
    assert A.autograde(clip, mode="rules")["used"]


def test_rules_driver_needs_no_network(frame):
    a = A.autograde(frame, mode="rules")
    assert a["used"] and a["model"] == "rules" and a["tokens_in"] == 0


def test_a_bright_scene_is_brought_down_not_dropped_to_plain():
    """A frame already near white: the clipping gate first lowers the grade's exposure (a quarter stop at a time),
    and only gives up to Plain print if that does not help."""
    x = np.full((90, 120, 3), 0.9)
    x[:30] = [1.6, 1.7, 1.9]                              # a very bright sky
    x[60:] = [0.3, 0.35, 0.25]
    r = A.generate(x, driver="rules")
    assert r["status"] == "graded" or r["reason"] == "damage gate"
    if r["status"] == "graded":
        assert not any(f.startswith("crushed") for f in r["damage"])


def test_scan_route_takes_scene_light_and_the_routes_finish(frame):
    """route "scan": scene light in, the route's own finish for previews and gates, a node list out to apply
    before that finish; lighter bounds; an empty grade's preview is the finish itself."""
    calls = []

    def finish(lin):                      # a stand-in scan finish (not ACES 2.0): a plain log-ish curve
        calls.append(lin.shape)
        y = np.log2(np.clip(lin, 1e-6, None) / 0.18) / 10 + 0.46
        return np.clip(y, 0, 1)
    A._FINISH[0] = finish
    try:
        same = A._display([], A._small(frame))
        assert np.allclose(same, finish(np.asarray(A.C.from_working(A._grade_working([], A._small(frame))))))
    finally:
        A._FINISH[0] = None
    a = A.autograde(frame, mode=Reply(json.dumps({**GOOD, "contrast": 1.2})), route="scan", finish=finish)
    assert a["used"] and a["program"]["finish"] == "scan" and calls
    c = next(n for n in a["program"]["nodes"] if n["op"] == "contrast")
    assert c["amount"] <= 1.1 and {n["op"] for n in a["program"]["nodes"]} <= A.ALLOWED
    assert A._FINISH[0] is None


SPEC = [  # the shape of the workflow spec; the worker passes the real one
    {"name": "exposure_stops", "type": "float", "unit": "stops", "range": [-3, 3], "default": 0, "live": False},
    {"name": "stock", "type": "enum", "unit": None, "enum": ["daylight-50", "daylight-250", "tungsten-500"],
     "default": None, "live": False},
    {"name": "light", "type": "enum", "unit": None, "enum": ["as-shot", "daylight", "tungsten", "fluorescent"],
     "default": "as-shot", "live": False},
    {"name": "filter_mired", "type": "float", "unit": "mired", "range": [-150, 150], "default": 0, "live": False},
    {"name": "push_stops", "type": "int", "unit": "stops", "range": [-1, 0, 1, 2], "default": 0, "live": False},
    {"name": "density_keys", "type": "int", "unit": "keys", "range": [-20, 20], "default": 0, "live": True},
    {"name": "c_keys", "type": "int", "unit": "keys", "range": [-20, 20], "default": 0, "live": True},
    {"name": "m_keys", "type": "int", "unit": "keys", "range": [-20, 20], "default": 0, "live": True},
    {"name": "y_keys", "type": "int", "unit": "keys", "range": [-20, 20], "default": 0, "live": True}]


def test_workflow_keys_only_without_a_note_and_clamped(frame):
    reply = {**GOOD, "workflow": {"density_keys": 3, "y_keys": -15, "push_stops": 2, "stock": "tungsten-500",
                                  "bogus": 1, "filter_mired": 40}}
    a = A.autograde(frame, mode=Reply(json.dumps(reply)), route="scan", workflow_spec=SPEC)
    w = a["program"]["workflow"]
    assert a["used"] and w == {"density_keys": 3, "y_keys": -8}          # re-develop fields need a note


def test_workflow_redevelop_fields_with_a_note(frame):
    reply = {**GOOD, "workflow": {"push_stops": 2, "light": "tungsten", "filter_mired": 40, "exposure_stops": 9}}
    a = A.autograde(frame, note="push it, daylight film under tungsten", mode=Reply(json.dumps(reply)),
                    route="scan", workflow_spec=SPEC)
    assert a["program"]["workflow"] == {"push_stops": 2, "light": "tungsten", "filter_mired": 40.0,
                                        "exposure_stops": 3.0}


def test_keys_follow_the_lab_signs():
    x = np.ones((2, 2, 3))
    y = A.apply_keys(x, {"density_keys": 1, "y_keys": 1})
    assert y[0, 0, 0] == pytest.approx(10 ** -0.025) and y[0, 0, 2] == pytest.approx(10 ** -0.05)   # blue down: yellower


# ---------------------------------------------------------------- print-scan tail

def test_print_tail_default_is_todays_filmout(frame):
    a = A.generate(frame, driver=Reply(json.dumps(GOOD)))
    b = A.generate(frame, driver=Reply(json.dumps(GOOD)), print_tail="filmout")
    assert a["filmout"] == b["filmout"] and any(n.get("amount") == 0.75 for n in a["filmout"])


def test_print_scan_tail_is_master_plus_light_matte(frame):
    r = A.generate(frame, driver=Reply(json.dumps(GOOD)), print_tail="print_scan")
    fo = r["filmout"]
    base = [d for d in r["master"] if d["op"] != "matte"]
    assert r["status"] == "graded" and r["print_tail"] == "print_scan" and r["gates_on"] == "display master"
    assert fo[:len(base)] == base and {n["op"] for n in fo} <= A.ALLOWED
    assert fo[len(base):] == A.matte_as_curves(0.05, 5.0, 2.5, (1.04, 1.0, 0.97), (1.03, 1.0, 0.93))
    assert not any(n["op"] in ("contrast", "saturation", "wheels") and n not in base for n in fo)   # no x0.75 / x0.9 / lift
    a = A.autograde(frame, mode=Reply(json.dumps(GOOD)), print_tail="print_scan")
    assert a["used"] and a["program"] == fo


def test_print_scan_gates_on_the_print_preview(frame):
    pr = np.clip(frame * 0.8, 0, 1)
    r = A.generate(frame, driver=Reply(json.dumps(GOOD)), print_tail="print_scan", print_preview=pr)
    assert r["status"] == "graded" and r["gates_on"] == "print"
    assert A._FINISH[0] is None                                            # reset after the call
    seen = []
    A.generate(frame, driver=Reply(json.dumps(GOOD)), print_tail="print_scan", print_preview=pr,
               finish=lambda lin: (seen.append(lin.shape), A.print_finish(lin))[1])
    assert seen and seen[0][0] == 3                                         # the host's finish is used for the gates
    with pytest.raises(ValueError):
        A.generate(frame, driver=Reply(json.dumps(GOOD)), print_tail="bogus")



def test_colour_ceiling_rolls_off_only_strong_colour(frame):
    pr = np.clip(frame * 0.8, 0, 1)
    pr[: 40, :, :] = [0.35, 0.02, 0.015]                                   # a saturated red wall on the print
    r = A.generate(frame, driver=Reply(json.dumps(GOOD)), print_tail="print_scan", print_preview=pr,
                   colour_ceiling=True)
    c = r["colour_ceiling"]
    assert r["status"] == "graded" and c["applied"] and c["c_p99_after"] < c["c_p99"]
    roll = [n for n in r["master"] if n["op"] == "sat_vs_sat"][-1]["points"]
    assert all(abs(o - i) < 1e-4 for i, o in roll if i <= c["knee"])      # nothing below the knee moves
    assert all(b[1] >= a[1] for a, b in zip(roll, roll[1:]))              # monotone
    assert {n["op"] for n in r["filmout"]} <= A.ALLOWED and A._FINISH[0] is None
    calm = A.generate(frame, driver=Reply(json.dumps(GOOD)), print_tail="print_scan",
                      print_preview=np.full_like(frame, 0.18), colour_ceiling=True)
    assert calm["colour_ceiling"]["applied"] is False                       # a grey print: nothing to roll off
    off = A.generate(frame, driver=Reply(json.dumps(GOOD)), print_tail="print_scan", colour_ceiling=True)
    assert off["colour_ceiling"] is None                                     # no print preview: no ceiling


# ---------------------------------------------------------------- hue guard

def _opp_hue(x):
    from cierra.engine import opponent
    y, h, c = (np.asarray(a) for a in opponent(A._grade_working([], A._small(x)))[:3])
    return float(np.median(h[c > 0.015]))


def test_hue_guard_limits_a_man_made_family_but_keeps_small_shifts():
    x = np.full((90, 120, 3), 0.18)
    x[60:, 30:90] = [0.05, 0.18, 0.25]                      # a teal object in the bottom third
    hue = _opp_hue(x)
    nodes = [{"op": "hue_vs_hue", "points": [[hue, 12.0, 40.0], [(hue + 180) % 360, 4.0, 40.0]]}]
    out, probs = A.guard_hue_moves(nodes, x)
    assert out[0]["points"][0][1] == A.HUE_MOVE_MAX and out[0]["points"][1][1] == 4.0
    assert len(probs) == 1 and "not a sky" in probs[0]


def test_hue_guard_lets_a_grey_sky_move_but_keeps_a_clear_blue_one():
    grey = np.full((90, 120, 3), 0.1)
    grey[:30] = [0.28, 0.45, 0.66]                           # a pale grey-cyan sky: bright, top third, chroma ~0.02
    h = _opp_hue(grey)
    out, probs = A.guard_hue_moves([{"op": "hue_vs_hue", "points": [[h, 12.0, 40.0]]}], grey)
    assert out[0]["points"][0][1] == 12.0 and not probs
    clear = np.full((90, 120, 3), 0.1)
    clear[:30] = [0.09, 0.36, 1.3]                           # a clear blue sky (chroma ~0.06, bright)
    h = _opp_hue(clear)
    out, probs = A.guard_hue_moves([{"op": "hue_vs_hue", "points": [[h, 12.0, 40.0]]}], clear)
    assert out[0]["points"][0][1] == A.HUE_MOVE_MAX and "clear blue sky" in probs[0]


def test_hue_guard_is_off_by_default_and_adds_the_prompt_note(frame):
    seen = {}

    class Spy(Reply):
        def complete(self, system, user):
            seen["system"] = system
            return super().complete(system, user)
    A.generate(frame, driver=Spy(json.dumps(GOOD)))
    assert A.HUE_GUARD_NOTE not in seen["system"]
    r = A.generate(frame, driver=Spy(json.dumps(GOOD)), hue_guard=True)
    assert A.HUE_GUARD_NOTE in seen["system"] and r["status"] == "graded"


# ---------------------------------------------------------------- gates in the render

def test_defer_then_gate_print_equals_gating_now(frame):
    pr = np.clip(frame * 0.8, 0, 1)
    now = A.generate(frame, driver=Reply(json.dumps(GOOD)), print_tail="print_scan", print_preview=pr,
                     colour_ceiling=True)
    d = A.autograde(frame, mode=Reply(json.dumps(GOOD)), print_tail="print_scan", gates="defer")
    assert d["used"] and d["program"] is None and d["gates"] == "deferred" and d["nodes"]
    g = A.gate_print(d["nodes"], pr, ceiling=True)
    assert g["status"] == "graded" and g["filmout"] == now["filmout"]
    assert g["exposure_added"] == now["exposure_added"] and g["colour_ceiling"] == now["colour_ceiling"]
    assert A._FINISH[0] is None


def test_gate_print_falls_back_to_plain_never_raises(frame):
    assert A.gate_print([], frame)["status"] == "plain"
    assert A.gate_print([{"op": "lut", "path": "/etc/passwd"}], frame)["status"] == "plain"
    assert A.gate_print([{"op": "exposure", "stops": 0.1}], "not an array")["status"] == "plain"
    with pytest.raises(ValueError):
        A.gate_print([{"op": "exposure", "stops": 0.1}], frame, route="scan")
    with pytest.raises(ValueError):
        A.generate(frame, driver=Reply(json.dumps(GOOD)), route="scan", gates="defer")


def test_defer_still_refuses_a_bad_grade_before_the_render(frame):
    d = A.autograde(frame, mode=Reply("{\"nodes\": [{\"op\": \"lut\", \"path\": \"/x\"}]}"), gates="defer")
    assert not d["used"] and d["plain"] and d["nodes"] is None


# ---------------------------------------------------------------- lab-scan gates optional

def _scan_finish(lin):
    y = np.log2(np.clip(lin, 1e-6, None) / 0.18) / 10 + 0.46
    return np.clip(y, 0, 1)


def test_scan_route_gates_off_returns_the_grade_as_written(frame):
    reply = json.dumps({**GOOD, "exposure": 0.3})
    on = A.autograde(frame, mode=Reply(reply), route="scan", finish=_scan_finish)
    off = A.autograde(frame, mode=Reply(reply), route="scan", finish=_scan_finish, gates=False)
    assert on["used"] and off["used"] and off["program"]["finish"] == "scan"
    e_off = next(n["stops"] for n in off["program"]["nodes"] if n["op"] == "exposure")
    assert e_off == 0.3                                                   # no nudge, no clipping steps
    assert {n["op"] for n in off["program"]["nodes"]} <= A.ALLOWED and off["damage"] is None
    c = next(n for n in A.autograde(frame, mode=Reply(json.dumps({**GOOD, "contrast": 1.2})), route="scan",
                                    finish=_scan_finish, gates="off")["program"]["nodes"] if n["op"] == "contrast")
    assert c["amount"] <= 1.1                                             # the scan bounds still apply
    bad = A.autograde(frame, mode=Reply("{\"nodes\": [{\"op\": \"lut\", \"path\": \"/x\"}]}"), route="scan",
                      finish=_scan_finish, gates=False)
    assert bad["plain"] and not bad["used"]                               # the checker still refuses
    assert A._FINISH[0] is None


def test_gates_off_is_for_the_scan_route_only(frame):
    with pytest.raises(ValueError):
        A.generate(frame, driver=Reply(json.dumps(GOOD)), gates="off")
    with pytest.raises(ValueError):
        A.generate(frame, driver=Reply(json.dumps(GOOD)), gates="maybe")


# ---------------------------------------------------------------- the worker's contract (the backend's run_scan relies on it)

def test_a_bad_gates_value_raises_before_any_model_call(frame):
    calls = []

    class Count(Reply):
        def complete(self, system, user):
            calls.append(1)
            return super().complete(system, user)
    for kw in ({"route": "print", "gates": "off"}, {"route": "scan", "gates": "defer"}, {"gates": "maybe"}):
        with pytest.raises(ValueError):
            A.autograde(frame, mode=Count(json.dumps(GOOD)), **kw)
    assert not calls


def test_a_refusal_reads_damage_gate_exactly_and_keeps_flags_out_of_why(frame, monkeypatch):
    monkeypatch.setattr(A, "_damage", lambda small, nodes: ["clipped highlights: 9.0 % of pixels at white (test)"])
    r = A.autograde(frame, mode=Reply(json.dumps(GOOD)))
    assert r["plain"] and not r["used"] and r["why"] == "damage gate" and r["damage"][0].startswith("clipped")
    g = A.gate_print([{"op": "exposure", "stops": 0.1}], frame)
    assert g["status"] == "plain" and g["reason"] == "damage gate"


def test_scan_route_colour_ceiling_is_off_by_default_and_rolls_off_strong_colour(frame):
    hot = frame.copy()
    hot[:40] = [0.3, 0.01, 0.005]                                         # a saturated red area in the scan's light
    rich = json.dumps({**GOOD, "richness": 1.0, "objects": [{"hue": 123, "sat": 1.8, "shift": 0, "lum": 0}]})
    off = A.autograde(hot, mode=Reply(rich), route="scan", finish=_scan_finish, gates=False)   # the ceiling alone
    assert off["used"] and off["colour_ceiling"] is None
    on = A.autograde(hot, mode=Reply(rich), route="scan", finish=_scan_finish, colour_ceiling=True, gates=False)
    c = on["colour_ceiling"]
    assert on["used"] and c is not None and A._FINISH[0] is None
    assert c["applied"] and c["c_p90_after"] <= A.CEIL_P90 + 0.5 and c["c_p99_after"] < c["c_p99"]
    assert len([n for n in on["program"]["nodes"] if n["op"] == "sat_vs_sat"]) == \
        len([n for n in off["program"]["nodes"] if n["op"] == "sat_vs_sat"]) + 1      # one roll-off node more
    assert {n["op"] for n in on["program"]["nodes"]} <= A.ALLOWED


# ---------------------------------------------------------------- style="v12"

V12_REPLY = {"name": "T", "about": "t", "exposure": 0.3, "contrast": 1.12, "shadow_lift": 0.012, "density": 0.008,
             "objects": [{"hue": 206, "sat": 1.0, "lum": 0, "shift": 0, "width": 60, "role": "background"},
                         {"hue": 150, "sat": 1.45, "lum": 0.02, "shift": 0, "width": 35, "role": "subject"},
                         {"hue": 300, "sat": 1.0, "lum": 0, "shift": 0, "width": 45, "role": "other"}]}


def test_v12_expand_aims_few_objects_with_their_own_width():
    n = A.expand(V12_REPLY, "v12")
    hs = next(x for x in n if x["op"] == "hue_vs_sat")["points"]
    hl = next(x for x in n if x["op"] == "hue_vs_lum")["points"]
    assert hs == [[150.0, 1.45, 35.0]]                                    # idle families get no node
    assert [206.0, -0.035, 60.0] in hl and [150.0, 0.02, 35.0] in hl      # background set back by default
    assert next(x for x in n if x["op"] == "sat_vs_sat")["points"][1] == [0.03, 0.058]   # the full rich curve
    assert not any(x["op"] == "hue_vs_hue" for x in n)
    today = A.expand(V12_REPLY)                                           # the default schema is unchanged
    assert len(next(x for x in today if x["op"] == "hue_vs_sat")["points"]) == 3


def test_v12_style_adds_its_note_and_the_v12_matte_on_the_scan_route(frame):
    seen = {}

    class Spy(Reply):
        def complete(self, system, user):
            seen["s"] = system
            return super().complete(system, user)
    r = A.autograde(frame, mode=Spy(json.dumps(V12_REPLY)), route="scan", finish=_scan_finish, style="v12",
                    workflow_spec=SPEC)
    assert A.V12_NOTE in seen["s"] and A.V12_SCAN_KEYS_NOTE in seen["s"]
    M = {**A.MATTE, "knee": A.V12_MATTE_KNEE}   # the v12 matte: the 0.75-stop roll-off
    assert r["used"] and r["program"]["nodes"][-len(A.matte_as_curves(M["black"], M["white"], M["knee"], M["ink"],
                                                                      M["paper"])):] == \
        A.matte_as_curves(M["black"], M["white"], M["knee"], M["ink"], M["paper"])
    A.autograde(frame, mode=Spy(json.dumps(V12_REPLY)))
    assert A.V12_NOTE not in seen["s"]
    with pytest.raises(ValueError):
        A.generate(frame, driver=Reply(json.dumps(V12_REPLY)), style="v13")


def test_v12_hue_policy_keeps_lemon_and_grey_cyan_sky_only():
    x = np.full((90, 120, 3), 0.1)
    x[:30] = [0.3, 0.5, 0.55]                                             # a grey-cyan sky (Cierra hue ~302)
    x[60:, :60] = [0.5, 0.4, 0.05]                                        # a yellow object
    nodes = [{"op": "hue_vs_hue", "points": [[302.0, 12.0, 40.0], [171.0, 8.0, 35.0], [60.0, 9.0, 40.0]]}]   # measured hues
    out, probs = A.v12_hue_policy(nodes, x)
    pts = out[0]["points"]
    assert pts[0][1] == 12.0 and pts[1][1] == 8.0 and pts[2][1] == A.V12_SHIFT_OTHER and len(probs) == 1


def test_white_hold_scales_saturation_back_until_matte(frame):
    bright = np.clip(frame * 3.0, 0, None)
    master = [{"op": "exposure", "stops": 0.8}, {"op": "hue_vs_sat", "points": [[340, 1.8, 60], [200, 1.6, 45]]},
              dict(A.MATTE)]
    out, rec = A.hold_whites(master, A._small(bright))
    if rec["applied"]:
        g = next(d for d in out if d["op"] == "hue_vs_sat")["points"]
        assert all(p[1] < q[1] for p, q in zip(g, master[1]["points"])) and rec["white_pct_after"] <= rec["white_pct"]


def test_cast_hint_is_off_by_default(frame):
    seen = {}

    class Spy(Reply):
        def complete(self, system, user):
            seen["s"], seen["u"] = system, user
            return super().complete(system, user)
    A.generate(frame, driver=Spy(json.dumps(V12_REPLY)), style="v12")
    assert "near_grey_cast" not in seen["u"] and A.V12_CAST_NOTE not in seen["s"]
    A.generate(frame, driver=Spy(json.dumps(V12_REPLY)), style="v12", cast_hint=True)
    assert "near_grey_cast" in seen["u"] and A.V12_CAST_NOTE in seen["s"]


def test_measured_cast_fires_on_a_green_cast_not_on_a_green_object():
    cast = np.full((90, 120, 3), [0.15, 0.19, 0.2])                       # grey surfaces leaning blue-green ...
    cast[30:60, 40:80] = [0.45, 0.25, 0.04]                               # ... behind a warm subject
    t, rec = A.measured_cast(cast)
    assert t > 0.05 and rec["lean_deg"] >= A.CAST_LEAN_MIN
    wall = np.full((90, 120, 3), [0.12, 0.2, 0.15])                       # a green wall: the green IS the object
    t2, rec2 = A.measured_cast(wall)
    assert t2 == 0.0
    grey = np.full((90, 120, 3), 0.18)
    assert A.measured_cast(grey)[0] == 0.0


def test_lemon_intent_raises_the_yellow_target(frame):
    x = np.full((90, 120, 3), 0.1)
    x[20:80, 20:100] = [0.5, 0.38, 0.05]                                  # a big yellow-orange object
    master = [{"op": "exposure", "stops": 0.2}, {"op": "sat_vs_sat", "points": [[0, 0], [0.03, 0.058], [0.06, 0.114],
              [0.1, 0.18], [0.2, 0.325], [0.7, 0.9]]}, dict(A.MATTE)]
    _, r0 = A.hold_yellow(master, A._small(x))
    _, r1 = A.hold_yellow(master, A._small(x), lemon_intent=6.0)
    assert r1["target_hue"] == pytest.approx(r0["target_hue"] + 6.0, abs=0.11)


def test_jpeg_input_scales_the_rich_curve_and_skips_the_nudge_on_a_bright_picture():
    bright = np.full((90, 120, 3), 0.6)
    bright[60:, :60] = [0.5, 0.3, 0.1]
    rep = {**V12_REPLY, "exposure": 0.0}
    raw = A.generate(bright, driver=Reply(json.dumps(rep)), style="v12")
    jpg = A.generate(bright, driver=Reply(json.dumps(rep)), style="v12", input_kind="jpeg")
    rich = lambda r: next(d for d in r["master"] if d["op"] == "sat_vs_sat")["points"][1][1]
    assert rich(raw) == 0.058 and rich(jpg) == pytest.approx(0.03 + 0.028 * A.JPEG_RICHNESS, abs=1e-3)
    assert jpg["exposure_added"] == 0.0
    with pytest.raises(ValueError):
        A.generate(bright, driver=Reply(json.dumps(rep)), input_kind="tiff")


def test_hold_black_lifts_only_a_floor_below_the_matte():
    deep = np.full((90, 120, 3), 0.2)
    deep[:, :20] = 0.0                                                     # true black areas
    master = [{"op": "exposure", "stops": 0.0}, dict(A.MATTE)]
    out, rec = A.hold_black(master, A._small(deep))
    assert rec["applied"] and rec["black_after"] >= A.BLACK_MIN - 1e-3
    assert next(d for d in out if d["op"] == "matte")["black"] > A.MATTE["black"]
    flat = np.full((90, 120, 3), 0.2)
    out2, rec2 = A.hold_black(master, A._small(flat))
    assert not rec2["applied"] and out2 == master


def test_family_ceiling_brings_a_green_back_to_the_reference_range_only_when_past_it():
    leaf = np.full((90, 120, 3), [0.08, 0.2, 0.06])                        # a big green family
    hot = [{"op": "exposure", "stops": 0.2}, {"op": "hue_vs_sat", "points": [[205, 1.4, 60]]},
           {"op": "sat_vs_sat", "points": [[0, 0], [0.03, 0.058], [0.06, 0.114], [0.1, 0.18], [0.2, 0.325], [0.7, 0.9]]},
           dict(A.MATTE)]
    out, rec = A.family_ceiling(hot, A._small(leaf))
    assert rec["green"]["applied"] and rec["green"]["c_p90_after"] < rec["green"]["c_p90"] - 10
    assert rec["green"]["c_p90_after"] <= A.FAMILY_CEIL["green"][1] + 2.5   # near the reference range (gain floor 0.5: never washed out)
    calm = [{"op": "exposure", "stops": 0.0}, dict(A.MATTE)]
    out2, rec2 = A.family_ceiling(calm, A._small(np.full((90, 120, 3), [0.15, 0.18, 0.14])))
    assert out2 == calm and not any(v.get("applied") for v in rec2.values())


def test_hold_shade_scales_back_a_lavender_ground_only_past_the_ratio():
    snow = np.full((90, 120, 3), [0.55, 0.58, 0.62])                       # top: a pale sky-ish band
    snow[40:] = [0.30, 0.32, 0.37]                                         # ground: snow in shade, faintly blue
    rich = {"op": "sat_vs_sat", "points": [[0, 0], [0.03, 0.058], [0.06, 0.114], [0.1, 0.18], [0.2, 0.325], [0.7, 0.9]]}
    hot = [{"op": "exposure", "stops": 0.0}, rich, {"op": "hue_vs_sat", "points": [[335, 1.6, 60]]}, dict(A.MATTE)]
    out, rec = A.hold_shade(hot, A._small(snow))
    assert rec["share"] >= A.SHADE_SHARE
    if rec.get("ratio", 0) > A.SHADE_RATIO_MAX:
        assert rec["applied"] and rec["ratio_after"] <= A.SHADE_RATIO_MAX + 0.05 and out != hot
    calm = [{"op": "exposure", "stops": 0.0}, dict(A.MATTE)]
    out2, rec2 = A.hold_shade(calm, A._small(snow))
    assert out2 == calm and not rec2["applied"]
    grass = np.full((90, 120, 3), [0.08, 0.2, 0.06])                       # no blue ground: never fires
    out3, rec3 = A.hold_shade(hot, A._small(grass))
    assert out3 == hot and rec3["share"] < A.SHADE_SHARE


def test_hold_black_ceiling_lowers_only_the_veil_and_only_past_the_range():
    lifted = np.full((90, 120, 3), 0.2)
    lifted[:, :20] = 0.03                                                  # shadows the camera already lifted
    master = [{"op": "exposure", "stops": 0.0}, {**A.MATTE, "black": 0.15}]
    out, rec = A.hold_black_ceiling(master, A._small(lifted))
    if rec["black"] > A.BLACK_MAX:
        assert rec["applied"] and out[0] == master[0]                      # exposure untouched
        m = next(d for d in out if d["op"] == "matte")
        assert m["black"] < 0.15 and {k: v for k, v in m.items() if k != "black"} == {k: v for k, v in master[1].items() if k != "black"}
        if rec["reached"]:
            assert rec["black_after"] <= A.BLACK_MAX + 1e-3
    calm = [{"op": "exposure", "stops": 0.0}, dict(A.MATTE)]
    out2, rec2 = A.hold_black_ceiling(calm, A._small(np.full((90, 120, 3), 0.2) * np.linspace(0.05, 1, 120)[None, :, None]))
    if rec2["black"] <= A.BLACK_MAX:
        assert out2 == calm and not rec2["applied"]


def test_exposure_gates_keep_mids_never_darkens_below_plain():
    hot = np.full((90, 120, 3), [0.9, 0.35, 0.05])                         # a saturated orange highlight field
    hot[45:] = [0.12, 0.12, 0.12]
    nodes = [{"op": "exposure", "stops": 1.2}, {"op": "hue_vs_sat", "points": [[150, 1.5, 60]]},
             {"op": "sat_vs_sat", "points": [[0, 0], [0.03, 0.058], [0.06, 0.114], [0.1, 0.18], [0.2, 0.325], [0.7, 0.9]]}]
    s = A._small(hot)
    plain = A._display_p50(s, [dict(A.MATTE)])
    m, add, fl = A._exposure_gates(s, nodes, A.MATTE, None, nudge=False, keep_mids=True)
    assert A._display_p50(s, m) >= plain - 0.01
    calm = [{"op": "exposure", "stops": 0.0}]
    flat = A._small(np.full((90, 120, 3), 0.18))
    assert A._exposure_gates(flat, calm, A.MATTE, None, nudge=False, keep_mids=True)[0] == \
        A._exposure_gates(flat, calm, A.MATTE, None, nudge=False, keep_mids=False)[0]


def test_hold_mids_lifts_only_mids_pulled_under_the_plain():
    x = np.full((90, 120, 3), 0.18) * np.linspace(0.3, 2.0, 120)[None, :, None]
    s = A._small(x)
    dark = [{"op": "exposure", "stops": -0.4}, {"op": "contrast", "amount": 1.12, "pivot": 0.4135884}]
    out, rec = A.hold_mids(dark, s, A.MATTE)
    assert rec["applied"] and rec["stops_added"] > 0
    assert A._display_p50(s, out) >= A._display_p50(s, [dict(A.MATTE)]) - A.MIDS_BELOW_MAX - 0.003
    fine = [{"op": "exposure", "stops": 0.2}]
    out2, rec2 = A.hold_mids(fine, s, A.MATTE)
    assert out2 == fine and not rec2["applied"]


def test_night_rich_guard_holds_saturation_only_in_dark_areas_on_dark_scenes():
    rich = {"op": "sat_vs_sat", "points": [[0, 0], [0.03, 0.058], [0.06, 0.114], [0.1, 0.18], [0.2, 0.325], [0.7, 0.9]]}
    nodes = [{"op": "exposure", "stops": 0.0}, rich, dict(A.MATTE)]
    night = A._small(np.full((90, 120, 3), 0.01))
    out, rec = A.night_rich_guard(nodes, night, A.MATTE)
    assert rec["applied"] and rich in out
    lv = next(d for d in out if d["op"] == "lum_vs_sat")
    assert out.index(lv) == len(out) - 2 and lv["points"][0][1] == A.NIGHT_DARK_GAIN and lv["points"][-1] == [1.0, 1.0]
    day = A._small(np.full((90, 120, 3), 0.25))
    out2, rec2 = A.night_rich_guard(nodes, day, A.MATTE)
    assert out2 == nodes and not rec2["applied"]

def test_preview_finish_applies_the_matte_last_on_the_display():
    from cierra import colour as C
    x = A._small(np.full((60, 80, 3), 0.18) * np.linspace(0.05, 6.0, 80)[None, :, None])
    nodes = [{"op": "exposure", "stops": 0.2}, {**A.MATTE, "knee": 0.75}]
    plain = A._display(nodes, x)                                          # ACES 2.0, matte in the grade
    aces = A.PreviewFinish(lambda lin: C.aces2_display(C.to_working(np.asarray(lin))))
    keep = A._FINISH[0]
    try:
        A._FINISH[0] = aces
        via = A._display(nodes, x)                                        # same display, matte as a display table last
        bare = A._display([nodes[0]], x)
    finally:
        A._FINISH[0] = keep
    assert np.abs(via - plain).max() < 0.03                               # table interpolation only
    assert np.abs(via - bare).max() > 0.005                               # the matte really acts


def _aces_finish():
    from cierra import colour as C
    return A.PreviewFinish(lambda lin: C.aces2_display(C.to_working(np.asarray(lin))))


def _sky_scene():
    x = np.full((90, 120, 3), 0.45)
    x[:30] = [0.10, 0.28, 0.60]                                           # a blue sky over a bright grey ground
    x[60:, :40] = [0.50, 0.20, 0.10]                                      # a red and a green family
    x[60:, 80:] = [0.15, 0.40, 0.12]
    return x


def test_spread_rotation_only_on_a_real_shortfall_and_only_when_it_reaches():
    x = _sky_scene(); s = A._small(x)
    nodes = [{"op": "exposure", "stops": 0.0}, {**A.MATTE, "knee": 0.75}]
    out, rec = A.hold_spread_rotate(nodes, s, x, {"hue_spread": 0.5})
    assert out == nodes and not rec["applied"]                            # no film preview: off
    keep = A._FINISH[0]
    try:
        A._FINISH[0] = _aces_finish()
        _, h0, _ = A._screen_moves([], x); _, h1, _ = A._screen_moves(nodes, x)
        out, rec = A.hold_spread_rotate(nodes, s, x, {"hue_spread": (h1 - h0) + A.SPREAD_ROT_TOL * 0.9})
        assert out == nodes and not rec["applied"]                        # a tie is not a shortfall
        out, rec = A.hold_spread_rotate(nodes, s, x, {"hue_spread": 0.9})
        assert out == nodes and not rec["applied"]                        # unreachable within 16 deg: no recolouring
    finally:
        A._FINISH[0] = keep


def test_sky_hold_lifts_a_sky_under_the_low_limit_up_to_it():
    x = _sky_scene(); s = A._small(x)
    nodes = [{"op": "exposure", "stops": 0.0}, {**A.MATTE, "knee": 0.75}]
    keep = A._FINISH[0]
    try:
        A._FINISH[0] = _aces_finish()
        same, rec = A.hold_sky_hue(nodes, s, 999.0)
        assert same == nodes and rec.get("sky_hue") is not None
        h = rec["sky_hue"]
        same, rec = A.hold_sky_hue(nodes, s, (h - 1.0, h + 1.0))
        assert same == nodes and not rec["applied"]                       # inside the pair: untouched
        out, rec = A.hold_sky_hue(nodes, s, (h + 4.0, 999.0))
        assert rec["applied"] and rec["side"] == "low" and rec["sky_hue_after"] >= h + 3.5
        out, rec = A.hold_sky_hue(nodes, s, (0.0, h - 4.0))
        assert rec["applied"] and rec["side"] == "high" and rec["sky_hue_after"] <= h - 3.5
    finally:
        A._FINISH[0] = keep


# ---------------------------------------------------------------- olive floor, bright-sky light

class _Plain:
    """The plain reference as the ungraded picture through the same ACES finish (no grade, no matte)."""
    def __call__(self, lin):
        from cierra import colour as C
        return np.clip(np.asarray(C.aces2_display(C.to_working(np.asarray(lin)))), 0, 1)


def _with_film(fn):
    keep, keep_p = A._FINISH[0], A._PLAIN_FINISH[0]
    try:
        A._FINISH[0] = _aces_finish(); A._PLAIN_FINISH[0] = _Plain()
        return fn()
    finally:
        A._FINISH[0], A._PLAIN_FINISH[0] = keep, keep_p


def _olive_scene():
    x = np.full((90, 120, 3), 0.20)
    x[30:, :] = [0.30, 0.26, 0.06]                                        # yellow-olive foliage over most of the frame
    return x


def test_round11_holds_are_off_without_the_film_preview():
    x = _olive_scene(); s = A._small(x); nodes = [{"op": "exposure", "stops": 0.0}, {**A.MATTE, "knee": 0.75}]
    assert A.hold_olive_hue(nodes, s)[0] == nodes
    assert A.hold_sky_light(nodes, s)[0] == nodes


def test_olive_floor_turns_orange_foliage_back_to_the_floor_only():
    x = _olive_scene(); s = A._small(x)
    warm = [{"op": "hue_vs_hue", "points": [[A._opp_hue_of([], s, np.ones(s.shape[:2], bool)) or 0.0, -14.0, 40.0]]},
            {**A.MATTE, "knee": 0.75}]

    def run():
        _, r0 = A.hold_olive_hue([{**A.MATTE, "knee": 0.75}], s)
        out, r = A.hold_olive_hue(warm, s, floor=r0["hue"] - 1.0)
        return r0, out, r
    r0, out, r = _with_film(run)
    assert not r0["applied"]                                              # at its own hue: nothing to do
    assert r["applied"] and r["reached"] and abs(r["hue_after"] - (r0["hue"] - 1.0)) < 0.6
    assert [d for d in out if d not in warm][0]["op"] == "hue_vs_hue"     # one rotation, nothing else touched


def test_sky_light_brings_a_bright_sky_under_plain_and_keeps_its_chroma():
    x = _sky_scene(); x[:30] *= 1.6; s = A._small(x)
    lift = [{"op": "hue_vs_lum", "points": [[A._opp_hue_of([], s, A._sky_mask_lab(A._display([], s))), 0.06, 40.0]]},
            {**A.MATTE, "knee": 0.75}]
    out, r = _with_film(lambda: A.hold_sky_light(lift, s))
    assert r["applied"] and r["reached"] and r["sky_L_after"] <= r["target"] + 0.3
    assert abs(r["sky_C_after"] - r["sky_C"]) <= 1.0


# ---------------------------------------------------------------- spread hold on the model's hue nodes

HUEY = {"name": "T", "about": "t", "exposure": 0.0, "contrast": 1.05, "shadow_lift": 0.0, "density": 0.0, "richness": 0.5,
        "objects": [{"hue": 30, "sat": 1.6, "shift": 12, "lum": 0.02}, {"hue": 220, "sat": 1.5, "shift": -10, "lum": 0}]}


def test_scale_model_hue_nodes_goes_to_identity():
    nodes = [{"op": "hue_vs_sat", "points": [[30.0, 1.6, 40.0]]}, {"op": "hue_vs_hue", "points": [[30.0, 12.0, 40.0]]},
             {"op": "hue_vs_lum", "points": [[30.0, 0.02, 40.0]]}, {"op": "sat_vs_sat", "points": [[0, 0], [0.5, 0.7]]}]
    assert A.scale_model_hue_nodes(nodes, 1.0) == nodes
    z = A.scale_model_hue_nodes(nodes, 0.0)
    assert z[0]["points"][0][1] == 1.0 and z[1]["points"][0][1] == 0.0 and z[2]["points"][0][1] == 0.0
    assert z[3] == nodes[3]                                               # the rich curve is never scaled
    assert A.scale_model_hue_nodes(nodes, 0.5)[0]["points"][0][1] == 1.3


def _gen13(frame, monkeypatch, window):
    monkeypatch.setattr(A, "SPREAD13_WINDOW", window)
    return _with_film(lambda: A.generate(frame, driver=Reply(json.dumps(HUEY)), style="v12", round13=True,
                                         finish=A._FINISH[0], plain_ref=A._PLAIN_FINISH[0]))


def _rec13(r):
    import ast
    p = [q for q in r["problems"] if q.startswith("spread hold 13 ")]
    assert len(p) == 1
    return ast.literal_eval(p[0][len("spread hold 13 "):])


def test_spread_hold_13_leaves_a_grade_inside_the_window(frame, monkeypatch):
    r = _gen13(frame, monkeypatch, (-9.0, 9.0))
    rec = _rec13(r)
    assert r["status"] == "graded" and not rec["applied"] and rec["distance"] == 0


def test_spread_hold_13_moves_toward_the_window_and_logs_a_residual(frame, monkeypatch):
    r0 = _gen13(frame, monkeypatch, (-9.0, 9.0))
    m = _rec13(r0)["move"]
    r = _gen13(frame, monkeypatch, (m + 5.0, m + 6.0))                    # unreachable, far above: improve only
    rec = _rec13(r)
    ds = [c["distance"] for c in rec["candidates"] if "distance" in c]
    assert len({c["move"] for c in rec["candidates"] if "move" in c} | {rec["move"]}) > 1   # the scaling really acts
    if min(ds) < rec["distance"] - A.SPREAD13_MIN_GAIN:
        assert rec["applied"] and rec["residual"] and rec["distance_after"] == min(ds)
    else:
        assert not rec["applied"] and rec["k"] == 1.0                     # below the minimum gain: no change
    assert r["usage"] == r0["usage"]                                      # candidates cost no model call


def test_spread_hold_13_is_off_without_the_switch(frame):
    r = _with_film(lambda: A.generate(frame, driver=Reply(json.dumps(HUEY)), style="v12", round11=True,
                                      finish=A._FINISH[0], plain_ref=A._PLAIN_FINISH[0]))
    assert not any(q.startswith("spread hold 13") for q in r.get("problems") or [])


def test_sky_light_13_guard_scales_the_whole_sky_look_and_fails_closed(monkeypatch):
    x = _sky_scene(); x[:30] *= 1.6; s = A._small(x)
    lift = [{"op": "hue_vs_lum", "points": [[A._opp_hue_of([], s, A._sky_mask_lab(A._display([], s))), 0.06, 40.0]]},
            {**A.MATTE, "knee": 0.75}]
    vals = iter([0.20, 0.12, 0.04])                                        # halo at k = 1, 0.75, 0.5
    monkeypatch.setattr(A, "_halo_stops", lambda a, b: next(vals))
    out, r = _with_film(lambda: A.sky_light_13(lift, s, x))
    assert r["applied"] and r["scale"] == 0.5 and out != lift
    new = [d for d in out if d not in lift]
    assert new and all(d["op"] in ("hue_vs_lum", "hue_vs_sat") for d in new)   # only the sky rule's own nodes, scaled

    def boom(a, b):
        raise RuntimeError("no measure")
    monkeypatch.setattr(A, "_halo_stops", boom)
    out, r = _with_film(lambda: A.sky_light_13(lift, s, x))
    assert out == lift and not r["applied"] and "guard failed" in r["halo_guard"]
    monkeypatch.setattr(A, "_halo_stops", lambda a, b: 0.5)
    out, r = _with_film(lambda: A.sky_light_13(lift, s, x))
    assert out == lift and not r["applied"] and r["halo_guard"] == "no scale passes"


def test_sky_light_13_fails_closed_without_a_frame_and_on_nan(monkeypatch):
    x = _sky_scene(); x[:30] *= 1.6; s = A._small(x)
    lift = [{"op": "hue_vs_lum", "points": [[A._opp_hue_of([], s, A._sky_mask_lab(A._display([], s))), 0.06, 40.0]]},
            {**A.MATTE, "knee": 0.75}]
    out, r = _with_film(lambda: A.sky_light_13(lift, s, None))
    assert out == lift and r.get("halo_guard") == "no frame"
    monkeypatch.setattr(A, "_halo_stops", lambda a, b: float("nan"))
    out, r = _with_film(lambda: A.sky_light_13(lift, s, x))
    assert out == lift and r["halo_guard"] == "no scale passes"


def test_scale_new_nodes_by_position_not_equality():
    m = {**A.MATTE, "knee": 0.75}
    pull = {"op": "hue_vs_lum", "points": [[330.0, -0.04, 30.0]]}
    before = [dict(pull), m]                                              # an identical node already in the grade
    after = [dict(pull), dict(pull), m]
    got = A._scale_new_nodes(before, after, 0.5)
    assert got[0] == pull and got[1]["points"][0][1] == -0.02 and got[2] == m
    assert after[1] == pull                                               # no mutation


# ---------------------------------------------------------------- shared sky region + joint search

def _sky14_scene():
    x = np.full((120, 160, 3), 0.35)
    x[:45] = [0.30, 0.55, 1.1]                                            # a bright smooth blue sky touching the top
    x[80:, :60] = [0.5, 0.25, 0.1]
    return x


def _gen14(x, monkeypatch, ev100, halo=0.0, window=(-9.0, 9.0)):
    monkeypatch.setattr(A, "_halo_stops", lambda a, b: halo)
    monkeypatch.setattr(A, "P50_14_WINDOW", window)
    return _with_film(lambda: A.generate(x, driver=Reply(json.dumps(HUEY)), style="v12", round14=True, ev100=ev100,
                                         finish=A._FINISH[0], plain_ref=A._PLAIN_FINISH[0]))


def _rec14(r):
    import ast
    p = [q for q in r["problems"] if q.startswith("sky 14 ")]
    assert len(p) == 1
    return ast.literal_eval(p[0][len("sky 14 "):])


def test_sky_14_needs_ev100_and_fails_closed(monkeypatch):
    r = _gen14(_sky14_scene(), monkeypatch, None)
    rec = _rec14(r)
    assert r["status"] == "graded" and not rec["applied"] and "ev100" in rec["skip"]


def test_sky_14_night_scene_is_not_eligible(monkeypatch):
    r = _gen14(_sky14_scene(), monkeypatch, 4.0)
    rec = _rec14(r)
    assert not rec["applied"] and "not day" in rec["region"]["why_not"]


def test_sky_14_pulls_when_feasible_and_not_when_halo_blocks(monkeypatch):
    x = _sky14_scene()
    r = _gen14(x, monkeypatch, 12.0)
    rec = _rec14(r)
    if not rec["region"]["eligible"]:
        pytest.skip(f"synthetic sky not eligible: {rec['region']}")
    assert rec["applied"] and rec["chosen"]["ok"] and rec["chosen"]["dL"] < 0
    r2 = _gen14(x, monkeypatch, 12.0, halo=0.5)                           # every pull adds too much halo
    rec2 = _rec14(r2)
    assert not rec2["applied"] and rec2.get("infeasible")


def test_sky_14_p50_window_is_hard(monkeypatch):
    x = _sky14_scene()
    r = _gen14(x, monkeypatch, 12.0, window=(5.0, 6.0))                   # unreachable p50 window
    rec = _rec14(r)
    if not rec["region"]["eligible"]:
        pytest.skip("synthetic sky not eligible")
    assert not rec["applied"] and rec.get("infeasible")


def test_spread13_choice_reads_k_zero_and_bad_records():
    assert A._spread13_choice(["spread hold 13 {'applied': True, 'k': 0.0, 'distance_after': 0.1}"]) == (0.0, 0.1)
    assert A._spread13_choice(["spread hold 13 {'applied': False, 'distance': 0.0}"]) == (1.0, 0.0)
    assert A._spread13_choice(["spread hold 13 {broken"]) == (1.0, 0.0)
    assert A._spread13_choice(["spread hold 13 {'applied': True, 'k': 0.5, 'distance_after': None, 'distance': 0.2}"]) == (0.5, 0.2)


def test_rolloff_x_rises_strictly_even_with_the_knee_at_the_top():
    for k, top in ((0.0615, 0.0616), (0.05, 0.0500001), (0.02, 1.0), (0.3, 0.9)):
        pts = A._rolloff(k, k * (1 + A.CEIL_SOFT), top)
        xs = [p[0] for p in pts]
        assert all(b > a for a, b in zip(xs, xs[1:])), (k, top, xs)
    from cierra import load
    load(A.program_text([{"op": "sat_vs_sat", "points": A._rolloff(0.0615, 0.0615 * (1 + A.CEIL_SOFT), 0.0616)}]))


# ---------------------------------------------------------------- black on a lift-in-preview

def test_deep_lift_np_matches_film_prints_formula():
    lin = np.zeros((3, 1, 4))
    for i, stops in enumerate((-4.0, -2.5, -1.75, 0.0)):
        lin[:, 0, i] = 0.18 * 2 ** stops
    out = A.deep_lift_np(lin)
    g = out[0, 0] / lin[0, 0]
    assert abs(g[0] - 2 ** (2 / 3)) < 1e-9 and abs(g[1] - 2 ** (2 / 3)) < 1e-9   # full lift at <= 2.5 stops under
    assert 1.0 < g[2] < 2 ** (2 / 3) and abs(g[3] - 1.0) < 1e-12                 # partial, then none above 1 under


def test_black_15_lowers_only_a_black_over_the_ceiling(monkeypatch):
    x = _sky14_scene()
    calls = {"n": 0}
    real = A._screen_black

    def fake(nodes, frame):
        calls["n"] += 1
        has_pt = any(d["op"] == "curve" and d.get("points", [[0]])[0] == [0, 0] and len(d["points"]) == 2 + len(A.BLACK15_ANCHORS) for d in nodes)
        return 0.10 if has_pt else 0.12                                   # over the ceiling until the lever is in
    monkeypatch.setattr(A, "_screen_black", fake)
    monkeypatch.setattr(A, "P50_14_WINDOW", (-9.0, 9.0))
    monkeypatch.setattr(A, "MIDS_BELOW_MAX", 9.0)
    r = _with_film(lambda: A.generate(x, driver=Reply(json.dumps(HUEY)), style="v12", round15=True, ev100=12.0,
                                      finish=A._FINISH[0], plain_ref=A._PLAIN_FINISH[0]))
    import ast
    rec = ast.literal_eval([q for q in r["problems"] if q.startswith("black 15 ")][0][len("black 15 "):])
    assert rec["applied"], rec
    assert rec["d"] == A.BLACK15_LADDER[0] and rec["black_after"] <= A.BLACK15_CEIL
    monkeypatch.setattr(A, "_screen_black", lambda nodes, frame: 0.08)       # under the ceiling: nothing to do
    r2 = _with_film(lambda: A.generate(x, driver=Reply(json.dumps(HUEY)), style="v12", round15=True, ev100=12.0,
                                       finish=A._FINISH[0], plain_ref=A._PLAIN_FINISH[0]))
    rec2 = ast.literal_eval([q for q in r2["problems"] if q.startswith("black 15 ")][0][len("black 15 "):])
    assert not rec2["applied"] and rec2["black"] == 0.08


def test_black_15_curve_stays_on_identity_above_the_pivot():
    from cierra.engine import monotone_curve
    x = np.linspace(0, 1, 2001)
    for xp in (0.02, 0.2, 0.38):
        for d in A.BLACK15_LADDER:
            y = monotone_curve(x, [[0, 0], [xp, max(xp - d, 0.001)], *A.BLACK15_ANCHORS]) - x
            assert y[x >= 0.4136].max() <= 0.0015      # at most ~1/700 above identity, at the highest xp
            assert y[x <= xp].min() < 0


# ---------------------------------------------------------------- the sky search's limits re-based

def _gen16(x, monkeypatch, ev100, window=(-9.0, 9.0), ceil=9.0):
    monkeypatch.setattr(A, "_halo_stops", lambda a, b: 0.0)
    monkeypatch.setattr(A, "P50_16_WINDOW", window)
    monkeypatch.setattr(A, "P50_14_WINDOW", (5.0, 6.0))                   # the window must come from P50_16_WINDOW, not P50_14_WINDOW
    monkeypatch.setattr(A, "SKY16_CEIL", ceil)
    return _with_film(lambda: A.generate(x, driver=Reply(json.dumps(HUEY)), style="v12", round16=True, ev100=ev100,
                                         finish=A._FINISH[0], plain_ref=A._PLAIN_FINISH[0]))


def test_sky_16_uses_its_own_window_ladder_and_runs_the_black_step(monkeypatch):
    r = _gen16(_sky14_scene(), monkeypatch, 12.0)
    rec = _rec14(r)
    if not rec["region"]["eligible"]:
        pytest.skip("synthetic sky not eligible")
    assert rec["limits"]["sky_ceil"] == 9.0 and tuple(rec["limits"]["ladder"]) == A.SKY16_PULL_LADDER and rec["applied"]
    assert sorted({c["s"] for c in rec["candidates"] if "s" in c}, reverse=True) == list(A.SKY16_PULL_LADDER)
    assert any(q.startswith("black 15 ") for q in r["problems"])


def test_sky_16_ceiling_is_hard(monkeypatch):
    r = _gen16(_sky14_scene(), monkeypatch, 12.0, ceil=-99.0)              # no pull can darken the sky that far
    rec = _rec14(r)
    if not rec["region"]["eligible"]:
        pytest.skip("synthetic sky not eligible")
    assert not rec["applied"] and rec.get("infeasible")
    r2 = _gen16(_sky14_scene(), monkeypatch, 12.0, ceil=-0.5)
    rec2 = _rec14(r2)
    assert all(c["dL"] <= -0.5 for c in rec2["candidates"] if c.get("ok"))


def test_round16_constants_are_the_fixed_dev_constants():
    assert A.P50_16_WINDOW == (-0.0344, 0.0952) and A.SKY16_CEIL == -2.41
    assert A.SKY16_PULL_LADDER == (1.0, 0.875, 0.75, 0.625, 0.5, 0.375, 0.25)


def test_round15_and_16_pass_the_round11_audit_flag(monkeypatch):
    seen = []
    real = A._generate

    def spy(*a, **k):
        seen.append(a[22])
        return real(*a, **k)
    monkeypatch.setattr(A, "_generate", spy)
    x = _sky14_scene()
    for flag in ("round15", "round16"):
        seen.clear()
        _with_film(lambda: A.generate(x, driver=Reply(json.dumps(HUEY)), style="v12", ev100=12.0,
                                      finish=A._FINISH[0], plain_ref=A._PLAIN_FINISH[0], **{flag: True}))
        assert seen and seen[0] is True, (flag, seen)


def test_black_15_in_round_16_uses_round_16s_p50_window(monkeypatch):
    seen = []
    real = A.black_15
    monkeypatch.setattr(A, "black_15", lambda r, f, w=None: (seen.append(w), real(r, f, w))[1])
    _gen16(_sky14_scene(), monkeypatch, 12.0)
    assert seen == [A.P50_16_WINDOW]


# ---------------------------------------------------------------- the sky ceiling's fallback

def _gen16b(x, monkeypatch, ceil, halo=0.0, window=(-9.0, 9.0)):
    monkeypatch.setattr(A, "_halo_stops", lambda a, b: halo)
    monkeypatch.setattr(A, "P50_16_WINDOW", window)
    monkeypatch.setattr(A, "SKY16_CEIL", ceil)
    return _with_film(lambda: A.generate(x, driver=Reply(json.dumps(HUEY)), style="v12", round16b=True, ev100=12.0,
                                         finish=A._FINISH[0], plain_ref=A._PLAIN_FINISH[0]))


def test_sky_16b_takes_the_pull_closest_to_an_unreachable_ceiling(monkeypatch):
    rec = _rec14(_gen16b(_sky14_scene(), monkeypatch, ceil=-99.0))
    if not rec["region"]["eligible"]:
        pytest.skip("synthetic sky not eligible")
    assert rec["applied"] and rec.get("ceiling_fallback") and not rec.get("infeasible")
    dls = [c["dL"] for c in rec["candidates"] if c.get("dL") is not None]
    assert rec["chosen"]["dL"] == min(dls)
    assert all("_meets_p50_halo" not in c for c in rec["candidates"])


def test_sky_16b_matches_16_when_the_ceiling_is_reachable(monkeypatch):
    a = _rec14(_gen16b(_sky14_scene(), monkeypatch, ceil=9.0))
    b = _rec14(_gen16(_sky14_scene(), monkeypatch, 12.0, ceil=9.0))
    if not a["region"]["eligible"]:
        pytest.skip("synthetic sky not eligible")
    assert not a.get("ceiling_fallback") and (a["k"], a["s"]) == (b["k"], b["s"])


def test_sky_16b_no_pull_when_halo_or_p50_rule_every_candidate_out(monkeypatch):
    rec = _rec14(_gen16b(_sky14_scene(), monkeypatch, ceil=-99.0, halo=0.5))
    if not rec["region"]["eligible"]:
        pytest.skip("synthetic sky not eligible")
    assert not rec["applied"] and rec.get("infeasible") and not rec.get("ceiling_fallback")
    rec2 = _rec14(_gen16b(_sky14_scene(), monkeypatch, ceil=-99.0, window=(5.0, 6.0)))
    assert not rec2["applied"] and rec2.get("infeasible")


def test_round16_alone_keeps_the_hard_ceiling(monkeypatch):
    rec = _rec14(_gen16(_sky14_scene(), monkeypatch, 12.0, ceil=-99.0))
    if not rec["region"]["eligible"]:
        pytest.skip("synthetic sky not eligible")
    assert not rec["applied"] and not rec.get("ceiling_fallback")


# ---------------------------------------------------------------- film-side candidates

def _gen16c(x, monkeypatch, ceil=9.0, ev100=12.0):
    monkeypatch.setattr(A, "_halo_stops", lambda a, b: 0.0)
    monkeypatch.setattr(A, "P50_16_WINDOW", (-9.0, 9.0))
    monkeypatch.setattr(A, "SKY16_CEIL", ceil)
    return _with_film(lambda: A.generate(x, driver=Reply(json.dumps(HUEY)), style="v12", round16c=True, ev100=ev100,
                                         finish=A._FINISH[0], plain_ref=A._PLAIN_FINISH[0]))


def test_round16c_pick_equals_16b_and_candidates_are_ranked(monkeypatch):
    x = _sky14_scene()
    r = _gen16c(x, monkeypatch)
    rb = _with_film(lambda: A.generate(x, driver=Reply(json.dumps(HUEY)), style="v12", round16b=True, ev100=12.0,
                                       finish=A._FINISH[0], plain_ref=A._PLAIN_FINISH[0]))
    rec = _rec14(rb)
    if not rec["region"]["eligible"]:
        pytest.skip("synthetic sky not eligible")
    fc = r["film_candidates"]
    assert 1 <= len(fc) <= A.FILM16C_MAX_TRIES and [c["film_rank"] for c in fc] == list(range(len(fc)))
    assert fc[0]["master"] == r["master"] == rb["master"]                       # element 0 is 16b's grade
    assert len({json.dumps(c["master"]) for c in fc}) == len(fc)                # distinct programs
    assert all(any(q.startswith("black 15") for q in c["problems"]) for c in fc)
    assert all("film_candidates" not in c for c in fc)
    keys = [(abs(_rec14(c)["chosen"]["dL"] + A.SKY14_AIM), -_rec14(c)["k"], _rec14(c)["s"]) for c in fc]
    assert keys == sorted(keys)                                                 # feasible ones in the pick's order


def test_round16c_fallback_candidates_follow_the_feasible_ones(monkeypatch):
    r = _gen16c(_sky14_scene(), monkeypatch, ceil=-99.0)                        # nothing meets the ceiling
    fc = r["film_candidates"]
    if not _rec14(fc[0])["region"]["eligible"]:
        pytest.skip("synthetic sky not eligible")
    dls = [_rec14(c)["chosen"]["dL"] for c in fc]
    assert dls == sorted(dls) and all(_rec14(c).get("ceiling_fallback") for c in fc)


def test_round16c_ineligible_scene_has_one_candidate(monkeypatch):
    r = _gen16c(_sky14_scene(), monkeypatch, ev100=4.0)                         # night: no sky step
    assert len(r["film_candidates"]) == 1 and r["film_candidates"][0]["master"] == r["master"]


def test_sky_14_keep_ranked_returns_no_cycle(monkeypatch):
    r = _gen16c(_sky14_scene(), monkeypatch)
    json.dumps({k: v for k, v in r.items() if k not in ("reply",)}, default=str)   # no cycle anywhere
    assert all(c is not r for c in r["film_candidates"])


# ---------------------------------------------------------------- 16c without the ceiling fallback

def _gen16d(x, monkeypatch, ceil=9.0):
    monkeypatch.setattr(A, "_halo_stops", lambda a, b: 0.0)
    monkeypatch.setattr(A, "P50_16_WINDOW", (-9.0, 9.0))
    monkeypatch.setattr(A, "SKY16_CEIL", ceil)
    return _with_film(lambda: A.generate(x, driver=Reply(json.dumps(HUEY)), style="v12", round16d=True, ev100=12.0,
                                         finish=A._FINISH[0], plain_ref=A._PLAIN_FINISH[0]))


def test_round16d_pick_is_round_16s_grade(monkeypatch):
    x = _sky14_scene()
    for ceil in (9.0, -99.0):                                                  # reachable / unreachable ceiling
        d = _gen16d(x, monkeypatch, ceil=ceil)
        r16 = _gen16(x, monkeypatch, 12.0, ceil=ceil)
        assert d["master"] == r16["master"] and d["film_candidates"][0]["master"] == r16["master"]


def test_round16d_no_pull_when_no_candidate_meets_the_ceiling(monkeypatch):
    d = _gen16d(_sky14_scene(), monkeypatch, ceil=-99.0)
    rec = _rec14(d)
    if not rec["region"]["eligible"]:
        pytest.skip("synthetic sky not eligible")
    assert not rec["applied"] and rec.get("infeasible") and not rec.get("ceiling_fallback")
    assert len(d["film_candidates"]) == 1                                     # nothing darker is offered


def _is_fallback(cand):
    """A film candidate chosen by the ceiling fallback: its own film_why (ranks >= 1), or a fallback pick (rank 0)."""
    rec = _rec14(cand)
    return rec.get("film_why") == "ceiling fallback" or (cand.get("film_rank", 0) == 0 and bool(rec.get("ceiling_fallback")))


def test_round16d_candidates_are_16cs_feasible_ones(monkeypatch):
    x = _sky14_scene()
    probe = _rec14(_gen16c(x, monkeypatch))                                    # every candidate's sky change, ceiling open
    if not probe["region"]["eligible"]:
        pytest.skip("synthetic sky not eligible")
    dls = sorted(c["dL"] for c in probe["candidates"] if c.get("dL") is not None)
    one = dls[0] + 0.005                                                        # only the deepest meets it (dL is logged to 2 decimals)
    for ceil in (9.0, -99.0, (dls[0] + dls[-1]) / 2, one):                     # none / all / some / one meets the ceiling
        d = _gen16d(x, monkeypatch, ceil=ceil)
        c = _gen16c(x, monkeypatch, ceil=ceil)
        feas = [k["master"] for k in c["film_candidates"] if not _is_fallback(k)]
        got = [k["master"] for k in d["film_candidates"]]
        r16 = _gen16(x, monkeypatch, 12.0, ceil=ceil)["master"]                # the sky search without the fallback, generated on its own
        assert got == (feas or [r16]) and got[0] == r16, ceil                   # nothing feasible -> no pull, as without the fallback
        assert not any(_is_fallback(k) for k in d["film_candidates"])
        assert [k["film_rank"] for k in d["film_candidates"]] == list(range(len(got)))
        assert [k["film_rank"] for k in c["film_candidates"]] == list(range(len(c["film_candidates"])))



def test_round16d_refuses_flags_that_reenable_the_fallback():
    for extra in ({"round16b": True}, {"round16c": True}):
        with pytest.raises(ValueError):
            A.generate(_sky14_scene(), driver="rules", style="v12", round16d=True, ev100=12.0, **extra)


# ---------------------------------------------------------------- the clip mask

def test_cap_masked_light_caps_only_masked_and_keeps_hue():
    x = np.full((20, 30, 3), 0.2)
    x[:5, :5] = [8.0, 6.0, 4.0]                                                  # a rebuilt, over-bright corner
    x[10, 10] = [1.0, 1.0, 1.0]                                                  # real light, the brightest unmasked
    m = np.zeros((20, 30), bool); m[:5, :5] = True
    y = A.cap_masked_light(x, m)
    assert np.array_equal(y[~m], x[~m])                                          # unmasked untouched
    lum = lambda a: 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]
    unm = lum(x)[~m]
    assert lum(y)[m].max() <= np.percentile(unm, A.CLIP_CAP_PCT) + 1e-12
    r = y[0, 0] / y[0, 0].sum(); r0 = x[0, 0] / x[0, 0].sum()
    assert np.allclose(r, r0)                                                    # hue / ratios kept
    assert np.array_equal(A.cap_masked_light(x, np.zeros_like(m)), x)
    with pytest.raises(ValueError):
        A.cap_masked_light(x, np.ones_like(m))
    with pytest.raises(ValueError):
        A.cap_masked_light(x, m[:10])


def test_generate_without_a_clip_mask_is_unchanged(monkeypatch):
    x = _sky14_scene()
    a = _gen16d(x, monkeypatch)
    b = _with_film(lambda: A.generate(x, driver=Reply(json.dumps(HUEY)), style="v12", round16d=True, ev100=12.0, clip_mask=None,
                                      finish=A._FINISH[0], plain_ref=A._PLAIN_FINISH[0]))
    assert a["master"] == b["master"]


def test_generate_reads_the_capped_light(monkeypatch):
    x = _sky14_scene().copy()
    x[:20, :40] = [20.0, 20.0, 20.0]                                             # a blown, rebuilt patch in the sky
    m = np.zeros(x.shape[:2], bool); m[:20, :40] = True
    seen = []
    real = A._generate
    monkeypatch.setattr(A, "_generate", lambda *a, **k: (seen.append(np.asarray(a[0]).max()), real(*a, **k))[1])
    _with_film(lambda: A.generate(x, driver=Reply(json.dumps(HUEY)), style="v12", round16d=True, ev100=12.0, clip_mask=m,
                                  finish=A._FINISH[0], plain_ref=A._PLAIN_FINISH[0]))
    assert seen and max(seen) < 20.0


# ---------------------------------------------------------------- 16d with the JPEG-route limits

def test_round16e_constants_are_the_fixed_ones():
    assert A.P50_16E_J_WINDOW == (-0.0325, 0.0952) and A.BLACK16E_J_CEIL == 0.0807
    assert A.P50_16E_J_WINDOW[1] == A.P50_16_WINDOW[1]                         # only the bottom was re-derived


def test_round16e_is_16d_when_the_j_limits_equal_16ds(monkeypatch):
    x = _sky14_scene()
    d = _gen16d(x, monkeypatch)                                                 # sets P50_16_WINDOW = (-9, 9)
    monkeypatch.setattr(A, "P50_16E_J_WINDOW", A.P50_16_WINDOW)
    monkeypatch.setattr(A, "BLACK16E_J_CEIL", A.BLACK15_CEIL)
    e = _with_film(lambda: A.generate(x, driver=Reply(json.dumps(HUEY)), style="v12", round16e=True, ev100=12.0,
                                      finish=A._FINISH[0], plain_ref=A._PLAIN_FINISH[0]))
    assert e["master"] == d["master"]
    assert [c["master"] for c in e["film_candidates"]] == [c["master"] for c in d["film_candidates"]]


def test_round16e_passes_the_j_limits(monkeypatch):
    seen = {"sky": [], "black": []}
    real_sky, real_black = A.sky_14, A.black_15
    monkeypatch.setattr(A, "sky_14", lambda *a, **k: (seen["sky"].append(k.get("p50_window")), real_sky(*a, **k))[1])
    monkeypatch.setattr(A, "black_15", lambda r, f, w=None, black_ceil=None: (seen["black"].append((w, black_ceil)),
                                                                            real_black(r, f, w, black_ceil=black_ceil))[1])
    monkeypatch.setattr(A, "_halo_stops", lambda a, b: 0.0)
    _with_film(lambda: A.generate(_sky14_scene(), driver=Reply(json.dumps(HUEY)), style="v12", round16e=True, ev100=12.0,
                                  finish=A._FINISH[0], plain_ref=A._PLAIN_FINISH[0]))
    assert seen["sky"] == [A.P50_16E_J_WINDOW]
    assert seen["black"] and all(b == (A.P50_16E_J_WINDOW, A.BLACK16E_J_CEIL) for b in seen["black"])


def test_round16d_still_passes_16ds_limits(monkeypatch):
    seen = []
    real_black = A.black_15
    monkeypatch.setattr(A, "black_15", lambda r, f, w=None, black_ceil=None: (seen.append((w, black_ceil)),
                                                                            real_black(r, f, w, black_ceil=black_ceil))[1])
    monkeypatch.setattr(A, "_halo_stops", lambda a, b: 0.0)
    _with_film(lambda: A.generate(_sky14_scene(), driver=Reply(json.dumps(HUEY)), style="v12", round16d=True, ev100=12.0,
                                  finish=A._FINISH[0], plain_ref=A._PLAIN_FINISH[0]))
    assert seen and all(b == (A.P50_16_WINDOW, None) for b in seen)


def test_round16e_refuses_a_clip_mask_and_the_fallback_flags():
    x = _sky14_scene()
    with pytest.raises(ValueError):
        A.generate(x, driver="rules", style="v12", round16e=True, ev100=12.0, clip_mask=np.zeros(x.shape[:2], bool))
    for extra in ({"round16b": True}, {"round16c": True}):
        with pytest.raises(ValueError):
            A.generate(x, driver="rules", style="v12", round16e=True, ev100=12.0, **extra)


def test_round16d_calls_sky_14_with_its_old_arguments(monkeypatch):
    seen = []
    real = A.sky_14
    monkeypatch.setattr(A, "sky_14", lambda *a, **k: (seen.append(sorted(k)), real(*a, **k))[1])
    monkeypatch.setattr(A, "_halo_stops", lambda a, b: 0.0)
    _with_film(lambda: A.generate(_sky14_scene(), driver=Reply(json.dumps(HUEY)), style="v12", round16d=True, ev100=12.0,
                                  finish=A._FINISH[0], plain_ref=A._PLAIN_FINISH[0]))
    assert seen and all("p50_window" not in k for k in seen)               # 16d's call exactly as before


# ---------------------------------------------------------------- v12 / JPEG gates on the print

def _v12_reply():
    return Reply(json.dumps(HUEY))


def test_h1_today_defer_output_has_no_pre_gate(frame):
    d = A.generate(frame, driver=Reply(json.dumps(GOOD)), print_tail="print_scan", gates="defer")
    assert "pre_gate" not in d
    a = A.autograde(frame, mode=Reply(json.dumps(GOOD)), print_tail="print_scan", gates="defer")
    assert "pre_gate" not in a


def test_h1_v12_jpeg_defer_carries_the_rich_curve_and_the_cast(frame):
    now_nodes = A.generate(frame, driver=_v12_reply(), style="v12", input_kind="jpeg", print_tail="print_scan",
                           gates="defer")
    raw_nodes = A.generate(frame, driver=_v12_reply(), style="v12", input_kind="raw", print_tail="print_scan",
                           gates="defer")
    assert now_nodes["pre_gate"]["style"] == "v12" and now_nodes["pre_gate"]["input_kind"] == "jpeg"
    sv = lambda d: [n for n in d["nodes"] if n["op"] == "sat_vs_sat"]
    for j, r in zip(sv(now_nodes), sv(raw_nodes)):                                   # jpeg: richness scaled
        assert all(abs((yj - x) - (yr - x) * A.JPEG_RICHNESS) < 1e-3 for (x, yj), (_, yr) in zip(j["points"], r["points"]))
    assert isinstance(now_nodes["pre_gate"]["cast_tint"], float)


def test_h1_core_on_the_print_equals_v12_jpeg_now_on_the_print(frame):
    pr = np.clip(frame * 0.8, 0, 1)                                                   # < BLACK_PX: both use the 256 px preview
    now = A.generate(frame, driver=_v12_reply(), style="v12", input_kind="jpeg", print_tail="print_scan",
                     print_preview=pr, colour_ceiling=False)
    d = A.generate(frame, driver=_v12_reply(), style="v12", input_kind="jpeg", print_tail="print_scan", gates="defer")
    g = A._gate_print_core(d["nodes"], pr, pre_gate=d["pre_gate"])                # the same joint solve as "now"
    assert now["status"] == g["status"] == "graded"
    assert g["master"] == now["master"] and g["exposure_added"] == now["exposure_added"]


def test_h1_core_uses_a_large_print_preview_for_the_black_hold(frame, monkeypatch):
    seen = []
    real = A.v12_joint
    monkeypatch.setattr(A, "v12_joint", lambda m, s, frame=None, **k: (seen.append(frame), real(m, s, frame=frame, **k))[1])
    d = A.generate(frame, driver=_v12_reply(), style="v12", input_kind="jpeg", print_tail="print_scan", gates="defer")
    big = np.clip(np.kron(frame, np.ones((9, 9, 1))) * 0.8, 0, 1)                  # long side 1440 >= BLACK_PX
    A._gate_print_core(d["nodes"], big, pre_gate=d["pre_gate"])
    big_calls, seen[:] = list(seen), []
    A._gate_print_core(d["nodes"], np.clip(frame * 0.8, 0, 1), pre_gate=d["pre_gate"])
    assert big_calls and all(f is not None and f.shape[:2] == big.shape[:2] for f in big_calls)
    assert seen and all(f is None for f in seen)


def test_h1_core_refuses_v12_raw(frame):
    g = A._gate_print_core([{"op": "exposure", "stops": 0.1}], frame, pre_gate={"style": "v12", "input_kind": "raw"})
    assert g["status"] == "plain" and "raw" in g["reason"]


def test_h1_gate_print_today_is_the_core_without_pre_gate(frame):
    pr = np.clip(frame * 0.8, 0, 1)
    d = A.autograde(frame, mode=Reply(json.dumps(GOOD)), print_tail="print_scan", gates="defer")
    assert A.gate_print(d["nodes"], pr) == A._gate_print_core(d["nodes"], pr)


def test_gate_print_passes_pre_gate_through(frame):
    """The host's in-render gate runs style v12 through the public gate_print."""
    pr = np.clip(frame * 0.8, 0, 1)
    d = A.generate(frame, driver=_v12_reply(), style="v12", input_kind="jpeg", print_tail="print_scan", gates="defer")
    assert A.gate_print(d["nodes"], pr, pre_gate=d["pre_gate"]) == A._gate_print_core(d["nodes"], pr, pre_gate=d["pre_gate"])
    assert A.gate_print(d["nodes"], pr, pre_gate=None) == A.gate_print(d["nodes"], pr)   # None = no pre-gate, byte for byte
    raw = A.gate_print([{"op": "exposure", "stops": 0.1}], frame, pre_gate={"style": "v12", "input_kind": "raw"})
    assert raw["status"] == "plain" and "raw" in raw["reason"]


def test_gate_print_refuses_a_bad_pre_gate_without_raising(frame):
    for bad in ("v12", 1, ["style", "v12"]):
        g = A.gate_print([{"op": "exposure", "stops": 0.1}], frame, pre_gate=bad)
        assert g["status"] == "plain" and g["reason"] == "pre_gate is not a record"


def test_the_worker_interface_hands_the_pre_gate_to_gate_print(frame):
    """autograde(..., style="v12", input_kind="jpeg", gates="defer") (the worker's call) -> out["pre_gate"]; the host's
    gate_print with it equals the core on the same print."""
    pr = np.clip(frame * 0.8, 0, 1)
    out = A.autograde(frame, mode=_v12_reply(), style="v12", input_kind="jpeg", print_tail="print_scan", gates="defer")
    assert out["program"] is None and out["pre_gate"]["style"] == "v12"
    g = A.gate_print(out["nodes"], pr, pre_gate=out["pre_gate"])
    assert g == A._gate_print_core(out["nodes"], pr, pre_gate=out["pre_gate"]) and g["status"] == "graded"
    today = A.autograde(frame, mode=Reply(json.dumps(GOOD)), print_tail="print_scan", gates="defer")
    assert "pre_gate" not in today


def test_final_damage_blocks_after_the_holds(frame, monkeypatch):
    clip = [{"op": "exposure", "stops": 4.0}]                                        # blows the picture out
    monkeypatch.setattr(A, "v12_joint", lambda m, s, **k: (clip + [d for d in m if d["op"] != "exposure"], {"limits": {}}))
    d = A.generate(frame, driver=_v12_reply(), style="v12", input_kind="jpeg", print_tail="print_scan", gates="defer")
    g = A._gate_print_core(d["nodes"], np.clip(frame * 0.8, 0, 1), pre_gate=d["pre_gate"])
    assert g["status"] == "plain" and g["reason"].startswith("damage gate")
    n = A.generate(frame, driver=_v12_reply(), style="v12", input_kind="jpeg")
    assert n["status"] == "plain" and n["reason"].startswith("damage gate")


def test_gate_print_blocks_on_damage_after_the_ceiling(frame, monkeypatch):
    monkeypatch.setattr(A, "colour_ceiling", lambda m, s, *a, **k: ([{"op": "exposure", "stops": 4.0}] + m, {"applied": True}))
    g = A.gate_print([{"op": "exposure", "stops": 0.1}], np.clip(frame * 0.8, 0, 1), ceiling=True)
    assert g["status"] == "plain" and g["reason"] == "damage gate (after the ceiling)"



class _WF:
    """A stand-in white finish (display code -> code): luminance-free cap of every channel at `white`."""
    def __init__(self, white=0.85, knee=0.6, boom=False):
        self.white, self.knee, self.boom, self.calls = white, knee, boom, 0

    def __call__(self, code):
        self.calls += 1
        if self.boom:
            raise RuntimeError("boom")
        return np.minimum(np.asarray(code), self.white)


def test_no_white_finish_is_today(frame):
    pr = np.clip(frame * 0.8, 0, 1)
    d = A.generate(frame, driver=_v12_reply(), style="v12", input_kind="jpeg", print_tail="print_scan", gates="defer")
    assert A._gate_print_core(d["nodes"], pr, pre_gate=d["pre_gate"], white_finish=None) == \
        A._gate_print_core(d["nodes"], pr, pre_gate=d["pre_gate"])
    t = A.autograde(frame, mode=Reply(json.dumps(GOOD)), print_tail="print_scan", gates="defer")
    g = A.gate_print(t["nodes"], pr)
    assert g == A.gate_print(t["nodes"], pr, white_finish=None) and "white_finish" not in g


def test_white_finish_is_seen_by_the_holds_and_recorded(frame, monkeypatch):
    pr = np.clip(frame * 0.8, 0, 1)
    seen, real = [], A.v12_joint
    monkeypatch.setattr(A, "v12_joint", lambda m, s, **k: (seen.append(A._WHITE_FINISH[0]), real(m, s, **k))[1])
    d = A.generate(frame, driver=_v12_reply(), style="v12", input_kind="jpeg", print_tail="print_scan", gates="defer")
    wf = _WF()
    g = A._gate_print_core(d["nodes"], pr, pre_gate=d["pre_gate"], white_finish=wf)
    assert seen and all(f is wf for f in seen) and wf.calls > 0
    assert g["white_finish"] == {"white": 0.85, "knee": 0.6}
    assert A._WHITE_FINISH[0] is None                                    # restored


def test_display_applies_the_white_finish_last(frame):
    small = A._small(np.clip(frame * 3.0, 0, None))                       # bright: channels at white
    keep, keep_w = A._FINISH[0], A._WHITE_FINISH[0]
    A._FINISH[0], A._WHITE_FINISH[0] = A.print_finish, None
    try:
        bare = A._display([dict(A.MATTE)], small)
        A._WHITE_FINISH[0] = _WF(white=0.85)
        capped = A._display([dict(A.MATTE)], small)
    finally:
        A._FINISH[0], A._WHITE_FINISH[0] = keep, keep_w                   # restored, not cleared
    assert bare.max() > 0.9 and capped.max() <= 0.85 + 1e-12
    assert np.allclose(capped, np.minimum(bare, 0.85))
    assert A._white_pct(capped) == 0.0


def test_bad_or_failing_white_finish_is_plain_and_restored(frame):
    pr = np.clip(frame * 0.8, 0, 1)
    nodes = [{"op": "exposure", "stops": 0.1}]
    g = A.gate_print(nodes, pr, white_finish=lambda c: c)                 # no white / knee recorded
    assert g["status"] == "plain" and "white / knee" in g["reason"]
    g = A.gate_print(nodes, pr, white_finish=_WF(boom=True))
    assert g["status"] == "plain" and g["reason"].startswith("gate failed")
    assert A._WHITE_FINISH[0] is None and A._FINISH[0] is None


def test_white_finish_params_are_recorded(frame):
    pr = np.clip(frame * 0.8, 0, 1)
    wf = _WF(white=0.82)
    wf.params = {"peak": 0.84, "base": "guided", "eps": 0.1, "radius_frac": 48 / 2048}
    g = A.gate_print([{"op": "exposure", "stops": 0.1}], pr, white_finish=wf)
    assert g["status"] == "graded"
    assert g["white_finish"] == {"white": 0.82, "knee": 0.6, "params": wf.params}
    assert "params" not in A.gate_print([{"op": "exposure", "stops": 0.1}], pr, white_finish=_WF())["white_finish"]


class _Scale(_WF):
    """A NON-idempotent finish (x 0.9): applied twice it would show."""
    def __call__(self, code):
        self.calls += 1
        return np.asarray(code) * 0.9


def test_white_finish_applied_once_per_display(frame, monkeypatch):
    shown = []
    real = A._display_core
    monkeypatch.setattr(A, "_display_core", lambda n, s: (shown.append(1), real(n, s))[1])
    pr = np.clip(frame * 0.8, 0, 1)
    d = A.generate(frame, driver=_v12_reply(), style="v12", input_kind="jpeg", print_tail="print_scan", gates="defer")
    wf = _Scale()
    shown[:] = []
    A._gate_print_core(d["nodes"], pr, pre_gate=d["pre_gate"], white_finish=wf)
    assert shown and wf.calls == len(shown)                                 # every display, exactly once
    small = A._small(pr)
    keep, keep_w = A._FINISH[0], A._WHITE_FINISH[0]
    A._FINISH[0], A._WHITE_FINISH[0] = A.print_finish, None
    try:
        bare = real([dict(A.MATTE)], small)
        A._WHITE_FINISH[0] = _Scale()
        assert np.allclose(A._display([dict(A.MATTE)], small), np.clip(bare * 0.9, 0, 1))
    finally:
        A._FINISH[0], A._WHITE_FINISH[0] = keep, keep_w


def test_white_finish_values_checked_and_params_copied(frame):
    pr = np.clip(frame * 0.8, 0, 1)
    nodes = [{"op": "exposure", "stops": 0.1}]
    g = A.gate_print(nodes, pr, white_finish=_WF(white=np.float32(0.82)))
    assert g["status"] == "graded" and abs(g["white_finish"]["white"] - 0.82) < 1e-6
    g = A.gate_print(nodes, pr, white_finish=_WF(white=float("nan")))
    assert g["status"] == "plain" and "non-finite" in g["reason"]
    wf = _WF(); wf.params = {"nested": [1]}
    g = A.gate_print(nodes, pr, white_finish=wf)
    wf.params["nested"].append(2)
    assert g["white_finish"]["params"] == {"nested": [1]}


def _blue_cast_finish():
    """ACES 2.0 with a blue display cast: a NEUTRAL scene sky reads blue on the display (C > 8) while its
    working-space chroma stays ~0 (the grey-sky case)."""
    from cierra import colour as C
    cast = np.array([0.80, 0.92, 1.18])[:, None, None]
    return A.PreviewFinish(lambda lin: np.clip(C.aces2_display(C.to_working(np.asarray(lin))) * cast, 0, 1))


def _grey_sky_scene():
    x = np.full((90, 120, 3), 0.20)
    x[:36] = 0.55                                                         # a neutral, bright, smooth sky
    x[60:, :40] = [0.50, 0.20, 0.10]                                      # a red family below
    return x


def test_grey_sky_is_not_rotated_at_hue_0():
    x = _grey_sky_scene(); s = A._small(x)
    nodes = [{"op": "exposure", "stops": 0.0}, {**A.MATTE, "knee": 0.75}]
    keep = A._FINISH[0]
    try:
        A._FINISH[0] = _blue_cast_finish()
        m, why = A._outdoor_sky(nodes, s, {})
        assert why is None and m.any()                                    # the display sees a blue outdoor sky
        out, rec = A.hold_sky_hue(nodes, s, (0.0, 1.0))                   # any sky hue is "too violet"
        hv = [d for d in out if d["op"] == "hue_vs_hue"]
        assert not rec["applied"] and out == nodes and not hv             # no rotation (before the fix: a point at 0 deg)
        assert rec.get("skip") == "grey sky: no chroma to rotate"
    finally:
        A._FINISH[0] = keep


def test_sky_hold_reports_reached_and_capped():
    x = _sky_scene(); s = A._small(x)
    nodes = [{"op": "exposure", "stops": 0.0}, {**A.MATTE, "knee": 0.75}]
    keep = A._FINISH[0]
    try:
        A._FINISH[0] = _aces_finish()
        _, rec = A.hold_sky_hue(nodes, s, 999.0); h = rec["sky_hue"]
        out, rec = A.hold_sky_hue(nodes, s, (0.0, h - 4.0))                # reachable within the cap
        assert rec["applied"] and rec["reached"] and not rec["capped"]
        out, rec = A.hold_sky_hue(nodes, s, (0.0, h - 120.0))              # far past what 25 deg can do
        assert rec["capped"] and not rec["reached"]
        assert rec["applied"] == (out != nodes)
        assert abs(rec["shift"]) == 25.0                                  # the rotation itself is unchanged (cap)
    finally:
        A._FINISH[0] = keep


def test_shade_hold_reports_reached_and_no_change(monkeypatch):
    snow = np.full((90, 120, 3), [0.55, 0.58, 0.62]); snow[40:] = [0.30, 0.32, 0.37]
    rich = {"op": "sat_vs_sat", "points": [[0, 0], [0.03, 0.058], [0.06, 0.114], [0.1, 0.18], [0.2, 0.325], [0.7, 0.9]]}
    hot = [{"op": "exposure", "stops": 0.0}, rich, {"op": "hue_vs_sat", "points": [[335, 1.6, 60]]}, dict(A.MATTE)]
    s = A._small(snow)
    monkeypatch.setattr(A, "SHADE_RATIO_MAX", 0.5)                       # unreachable: even strength 0 stays over
    out, rec = A.hold_shade(hot, s)
    assert rec["strength"] == 0.0 and not rec["reached"] and rec["applied"] == (out != hot)
    flat = [{"op": "exposure", "stops": 0.0}, {"op": "saturation", "amount": 2.0}, dict(A.MATTE)]
    out2, rec2 = A.hold_shade(flat, s)                                    # over the limit, nothing it can scale
    if "ratio" in rec2 and rec2["ratio"] > 0.5:
        assert out2 == flat and not rec2["applied"] and not rec2["reached"]
    monkeypatch.setattr(A, "SHADE_RATIO_MAX", 2.55)
    out3, rec3 = A.hold_shade(hot, s)
    if rec3.get("ratio", 0) > 2.55:
        assert rec3["applied"] and rec3["reached"]


def test_colour_ceiling_says_when_unreachable():
    x = _sky_scene(); s = A._small(x)
    hot = [{"op": "exposure", "stops": 0.0}, {"op": "saturation", "amount": 1.4}, dict(A.MATTE)]
    keep = A._FINISH[0]
    try:
        A._FINISH[0] = A.print_finish
        _, r0 = A.colour_ceiling(hot, s, p90_max=999, p99_max=999)
        assert not r0["applied"] and "reached" not in r0                  # under the ceiling: untouched
        out, r1 = A.colour_ceiling(hot, s, p90_max=r0["c_p90"] - 3, p99_max=r0["c_p99"] - 3)
        assert r1["applied"] and r1["reached"] and r1["c_p90_after"] <= r0["c_p90"] - 3 + 0.05
        out, r2 = A.colour_ceiling(hot, s, p90_max=0.5, p99_max=0.5)      # nothing can reach C 0.5
        assert r2["applied"] and not r2["reached"]
    finally:
        A._FINISH[0] = keep


def test_black_holds_report_reached_and_no_change():
    dark = np.full((90, 120, 3), 0.002); dark[:, 60:] = 0.3                 # half the frame near black
    s = A._small(dark)
    m = [{"op": "exposure", "stops": 0.0}, {**A.MATTE, "black": 0.0}]
    out, rec = A.hold_black(m, s, limit=0.999)                           # no matte black can lift the floor to 0.999
    assert rec["applied"] and not rec["reached"] and rec["matte_black"] == 0.3
    out2, rec2 = A.hold_black(m, s, limit=0.0)                           # already above the limit: untouched
    assert out2 == m and not rec2["applied"]
    vo = [{"op": "exposure", "stops": 0.0}, {**A.MATTE, "black": 0.0}]   # veil already off
    out3, rec3 = A.hold_black_ceiling(vo, s, limit=-1.0)                 # an unreachable ceiling
    assert out3 == vo and not rec3["applied"] and not rec3["reached"]
    veil = [{"op": "exposure", "stops": 0.0}, {**A.MATTE, "black": 0.2}]
    floor = A._screen_black(veil, s)
    out4, rec4 = A.hold_black_ceiling(veil, s, limit=floor - 0.01)       # reachable by lowering the veil
    assert rec4["applied"] and rec4["reached"] and rec4["black_after"] <= floor - 0.01 + 1e-9


def test_hold_black_never_lowers_a_high_matte_black():
    dark = np.full((90, 120, 3), 0.002); dark[:, 60:] = 0.3
    s = A._small(dark)
    m = [{"op": "exposure", "stops": 0.0}, {**A.MATTE, "black": 0.4}]
    out, rec = A.hold_black(m, s, limit=0.999)
    assert out == m and not rec["applied"] and rec["reached"] is False
    nom = [{"op": "exposure", "stops": 0.0}]                               # no matte at all
    out2, rec2 = A.hold_black(nom, s, limit=0.999)
    assert out2 == nom and rec2["reached"] is False
    out3, rec3 = A.hold_black_ceiling(nom, s, limit=-1.0)
    assert out3 == nom and rec3["reached"] is False



def test_matte_curves_stay_inside_the_curve_range():
    # the paper tint's last point can come out at 1.50243 (> 1.5)
    from cierra import autograde as A
    for kw in ({}, {k: A.MATTE[k] for k in ("black", "white", "knee", "ink", "paper")}):
        for d in A.matte_as_curves(**kw):
            if d.get("op") == "curve":
                for x, y in d["points"]:
                    assert -0.2 <= x <= 1.5 and -0.2 <= y <= 1.5, (d["channel"], x, y)
    for d in A.filmout_nodes([{"op": "exposure", "stops": 0.0}]):
        if d.get("op") == "curve":
            assert all(-0.2 <= y <= 1.5 for _, y in d["points"])


def test_rules_grade_has_no_gap_set_exposure_or_tint():
    # the rules grade sets no exposure or tint node, and its output does not depend on the median or
    # the cast's chroma
    def desc(p50, chroma):
        return {"luma_acescct_percentiles": {50: p50}, "midtone_average": {"hue": 60.0, "chroma": chroma},
                "hue_bins": [{"hue_from": 200.0, "share": 0.5}]}
    a, b = A.rules_grade(desc(0.20, 0.03)), A.rules_grade(desc(0.60, 0.05))
    for g in (a, b):
        assert not any(d["op"] in ("exposure", "white_balance") for d in g["nodes"])
    assert a["nodes"] == b["nodes"]


def test_white_hold_has_one_fixed_limit(monkeypatch):
    # one fixed limit: it does not rise with the plain picture's share
    monkeypatch.setattr(A, "_display", lambda nodes, small: "plain" if nodes == [dict(A.MATTE)] else nodes)
    monkeypatch.setattr(A, "_white_pct", lambda y: 3.0 if y == "plain" else
                        (2.0 if next(d for d in y if d["op"] == "hue_vs_sat")["points"][0][1] > 1.0 else 0.5))
    master = [{"op": "hue_vs_sat", "points": [[340, 1.8, 60]]}]
    out, rec = A.hold_whites(master, None)
    assert rec["applied"] and rec["plain_pct"] == 3.0


def test_exposure_lift_is_fixed(monkeypatch):
    # the lift is fixed: it does not change with plain p98
    def fake(lin, nodes, q=50):
        if q == 98:
            return fake.p98
        e = next((d["stops"] for d in nodes if d["op"] == "exposure"), 0.0)
        return 0.4 + 0.1 * e
    monkeypatch.setattr(A, "_display_p50", fake)
    got = []
    for fake.p98 in (0.3, 0.9):
        _, added = A.auto_exposure(None, [{"op": "contrast", "amount": 1.0, "pivot": 0.4135884}])
        got.append(added)
    assert got[0] == got[1] and abs(got[0] - A.LIFT_OVER_PLAIN * 10) < 0.05   # bisection stops within 0.004 (0.04 stop here)


def test_measured_cast_tint_is_one_constant():
    # the same tint whatever the strength of the cast once the test fires
    got = set()
    for g in (0.19, 0.21, 0.24):                                           # stronger and stronger green lean
        cast = np.full((90, 120, 3), [0.15, g, 0.2])
        cast[30:60, 40:80] = [0.45, 0.25, 0.04]
        t, rec = A.measured_cast(cast)
        if rec.get("grey_a") is not None and rec["grey_a"] <= A.CAST_A_MAX and rec["lean_deg"] >= A.CAST_LEAN_MIN:
            got.add(t)
    assert got == {A.CAST_TINT}


def test_prompts_ask_for_no_gap_sized_values():
    # no prompt asks the model to size a value from a measured number ("about -a*/30", "chroma x 18",
    # an exposure range keyed to how dark the picture is); the cast tint is the same constant as CAST_TINT
    import re
    texts = {k: v for k, v in vars(A).items() if k.isupper() and isinstance(v, str) and len(v) > 200}
    assert {"SYSTEM", "V12_NOTE", "V12_CAST_NOTE", "SCAN_NOTE"} <= set(texts)
    for name, t in texts.items():
        assert not re.search(r"about -|chroma x|a\*/|-\(|\+0\.1\.\.\+0\.6|\+0\.25\.\.\+0\.5|only to correct", t), name
        assert not re.search(r"\btoward|\buntil\b|\btarget\b", t, re.I), name   # no named aim
    assert f"cast_tint +{A.CAST_TINT:.2f}" in texts["V12_CAST_NOTE"] and f"cast_tint -{A.CAST_TINT:.2f}" in texts["SYSTEM"]


def test_model_cast_tint_is_snapped_to_the_constant():
    # whatever tint the model returns, the grade carries sign x CAST_TINT (or none)
    assert A.COMPACT_SCHEMA["properties"]["cast_tint"]["enum"] == [-A.CAST_TINT, 0.0, A.CAST_TINT]
    for t, want in ((0.0, None), (0.03, A.CAST_TINT), (0.33, A.CAST_TINT), (-0.21, -A.CAST_TINT)):
        wb = [n for n in A.expand({**GOOD, "cast_tint": t}) if n["op"] == "white_balance"]
        assert (wb[0]["tint"] if wb else None) == want


def test_model_cast_temperature_is_snapped_to_the_constant():
    # the model's temperature is sign x CAST_TEMPERATURE (or none)
    assert A.COMPACT_SCHEMA["properties"]["cast_temperature"]["enum"] == [-A.CAST_TEMPERATURE, 0.0, A.CAST_TEMPERATURE]
    for t, want in ((0.0, None), (0.04, A.CAST_TEMPERATURE), (-0.19, -A.CAST_TEMPERATURE)):
        wb = [n for n in A.expand({**GOOD, "cast_temperature": t, "cast_tint": 0.0}) if n["op"] == "white_balance"]
        assert (wb[0]["temperature"] if wb else None) == want


def test_model_exposure_is_one_fixed_step():
    # any positive model exposure is MODEL_EXPOSURE_STEP, anything else none
    assert A.COMPACT_SCHEMA["properties"]["exposure"]["enum"] == [0.0, A.MODEL_EXPOSURE_STEP]
    for x, want in ((0.0, None), (0.05, A.MODEL_EXPOSURE_STEP), (0.6, A.MODEL_EXPOSURE_STEP), (-0.4, None)):
        ex = [n["stops"] for n in A.expand({**GOOD, "exposure": x}) if n["op"] == "exposure"]
        assert (ex[0] if ex else None) == want


def test_model_nodes_reply_is_refused(frame):
    # a model reply carrying a node list would skip expand()'s snaps; it is Plain print
    reply = json.dumps({"nodes": [{"op": "exposure", "stops": -0.73},
                                  {"op": "white_balance", "temperature": 0.17, "tint": -0.27}]})
    out = A.generate(frame, driver=Reply(reply), style="v12")
    assert out["status"] == "plain" and "compact schema" in out["reason"] and out["master"] is None
    assert A.generate(frame, driver="rules", style="v12")["status"] == "graded"   # rules still returns its own nodes


# ---------------------------------------------------------------- v12 joint solve

def test_joint_gate_calls_no_sequential_hold(frame, monkeypatch):
    """In the gate no hold function runs; one joint solve, one refinement round, the pick and limits recorded."""
    def boom(*a, **k):
        raise AssertionError("a sequential hold ran")
    for n in ("hold_yellow", "hold_whites", "hold_shade", "hold_black", "colour_ceiling", "family_ceiling"):
        monkeypatch.setattr(A, n, boom)
    pr = np.clip(frame * 0.8, 0, 1)
    d = A.generate(frame, driver=_v12_reply(), style="v12", input_kind="jpeg", print_tail="print_scan", gates="defer")
    g = A._gate_print_core(d["nodes"], pr, pre_gate=d["pre_gate"])
    assert g["status"] in ("graded", "plain")
    if g["status"] == "graded":
        j = g["v12_holds"]["joint"]
        assert g["v12_holds"]["form"] == "joint" and j["refine_rounds"] == 1 and set(j["pick"]) == set(j["laddered"])
        assert j["feasible"] == all(v["ok"] for v in j["limits"].values())
        assert not any("settled" in p for p in g["problems"])


def test_joint_generator_jpeg_calls_no_sequential_hold(frame, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("a sequential hold ran")
    for n in ("hold_yellow", "hold_whites", "hold_shade", "hold_black", "colour_ceiling", "family_ceiling"):
        monkeypatch.setattr(A, n, boom)
    n = A.generate(frame, driver="rules", style="v12", input_kind="jpeg", print_tail="print_scan")
    assert n["status"] in ("graded", "plain") and any(p.startswith("v12 joint solve") for p in n["problems"])


def test_joint_every_setting_applies_to_the_grade_as_generated():
    """The candidate program is built from the generated grade and the values alone (no held program in)."""
    nd = [{"op": "exposure", "stops": 0.1}, {"op": "hue_vs_hue", "points": [[160.0, 3.0, 35.0], [300.0, 10.0, 50.0]]},
          {"op": "sat_vs_sat", "points": [[0, 0], [0.1, 0.18], [0.7, 0.9]]},
          {"op": "hue_vs_sat", "points": [[250.0, 1.4, 45.0], [60.0, 1.2, 45.0]]},
          {**A.MATTE, "black": 0.05}]
    holds = {"yellow": {"ladder": A.JOINT_YELLOW}, "whites": {"ladder": A.JOINT_SCALE},
             "shade": {"ladder": A.JOINT_SCALE, "hue": 250.0}, "black": {"ladder": (0.05, 0.06)},
             "ceiling": {"ladder": A.JOINT_KNEE, "top": 0.5}, "family_green": {"ladder": A.JOINT_FAMILY,
                                                                              "centre": 205.0, "width": 40.0}}
    ident = A._joint_program(nd, 4, holds, {"yellow": 0.0, "whites": 1.0, "shade": 1.0, "black": 0.05,
                                            "ceiling": None, "family_green": 1.0})
    assert ident == nd[:4] + [nd[4]]                                       # identity: the grade itself, the model's 160 kept
    p = A._joint_program(nd, 4, holds, {"yellow": 6.0, "whites": 0.5, "shade": 0.5, "black": 0.07,
                                        "ceiling": 0.5, "family_green": 0.8})
    hh = next(d for d in p if d["op"] == "hue_vs_hue")["points"]
    assert [160.0, 6.0, 35.0] in hh and [300.0, 10.0, 50.0] in hh
    hs = next(d for d in p if d["op"] == "hue_vs_sat")["points"]
    assert hs[0][1] == round(1 + 0.4 * 0.5 * 0.5, 3) and hs[1][1] == round(1 + 0.2 * 0.5, 3)   # whites x shade near 250
    assert p[-1]["op"] == "matte" and p[-1]["black"] == 0.07
    assert [d["op"] for d in p[-3:]] == ["sat_vs_sat", "hue_vs_sat", "matte"]   # roll-off, green cut, matte last


def test_joint_candidates_go_in_increasing_change_and_the_refinement_is_one_joint_round(monkeypatch):
    holds = {"a": {"ladder": (0, 1, 2)}, "b": {"ladder": (0, 1, 2, 3)}}
    seq = [tuple(c.values()) for c in A._joint_candidates(holds, 10)]
    assert seq[0] == (0, 0) and len(seq) == 12 and [sum(t) for t in seq] == sorted(sum(t) for t in seq)
    assert seq.index((0, 2)) < seq.index((1, 1))                         # same total: fewer settings changed first


def _joint_case(frame):
    bright = np.clip(frame * 3.0, 0, None)
    master = [{"op": "exposure", "stops": 0.3}, {"op": "sat_vs_sat", "points": [[0, 0], [0.1, 0.18], [0.7, 0.9]]},
              {"op": "hue_vs_sat", "points": [[340, 1.8, 60], [200, 1.6, 45], [60, 1.5, 50]]}, dict(A.MATTE)]
    return master, A._small(bright)


def test_joint_screened_is_order_independent_and_records_floors(frame):
    """Any setup order gives the same floors, pick and program; the record has them."""
    master, small = _joint_case(frame)
    p1, r1 = A.v12_joint(master, small)
    assert r1["binding"], "the case must bind at least one hold"
    assert r1["window"] == A.JOINT_WINDOW and r1["refine_rounds"] == 1 and set(r1["floors"]) == set(r1["binding"])
    names = list(r1["laddered"])
    for order in (names[::-1], names[1:] + names[:1]):
        p2, r2 = A.v12_joint(master, small, hold_order=order)
        assert p2 == p1 and r2["floors"] == r1["floors"] and r2["pick"] == r1["pick"]


def test_joint_screens_change_one_setting_from_theta0(frame, monkeypatch):
    """A screen candidate differs from θ0 in its own hold only, and is judged on its own limit."""
    master, small = _joint_case(frame)
    seen, real_prog, real_lim = [], A._joint_program, A._joint_limits
    last = {}
    monkeypatch.setattr(A, "_joint_program", lambda nd, mi, holds, vals: (last.update(v=dict(vals)), real_prog(nd, mi, holds, vals))[1])
    monkeypatch.setattr(A, "_joint_limits", lambda prog, holds, small, frame, cheap_only=False, only=None:
                        (seen.append((only, last["v"])), real_lim(prog, holds, small, frame, cheap_only=cheap_only, only=only))[1])
    _, rec = A.v12_joint(master, small)
    ident = None
    for only, vals in seen:
        if only is None and ident is None:
            ident = vals                                   # θ0
        elif only is not None:
            (h,) = only
            diff = {k for k in vals if vals[k] != ident[k]}
            assert diff == {h}
    assert sum(1 for o, _ in seen if o is not None) >= len(rec["binding"])


def test_joint_cap_takes_the_count_based_pick_and_says_so(frame, monkeypatch):
    """A fixed render cap; when it is hit the solve ends with the recorded count-based pick."""
    master, small = _joint_case(frame)
    _, full = A.v12_joint(master, small)
    assert full["evaluated"] <= A.JOINT_MAX_EVAL and full["capped"] is False
    screens = 1 + sum(1 for _ in full["floors"])                       # θ0 + at least one render per screen
    monkeypatch.setattr(A, "JOINT_MAX_EVAL", full["evaluated"] - 1 if full["evaluated"] > screens else screens)
    prog, rec = A.v12_joint(master, small)
    assert rec["capped"] is True and rec["evaluated"] < full["evaluated"]
    assert "pick" in rec and "limits" in rec and isinstance(prog, list) and prog[-1]["op"] == "matte"
    if not rec["feasible"]:   # a limit the cap left unmeasured is "not measured", never "missed"
        assert not set(rec["missed"]) & set(rec["not_measured"])
        assert set(rec["missed"]) == {k for k, v in rec["limits"].items() if not v["ok"]}

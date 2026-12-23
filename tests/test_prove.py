"""`check` statements and cierra.prove: what an edit must change, what it must not, measured on the pair."""

import json

import numpy as np
import pytest
from conftest import frame

from cierra.checker import check, load
from cierra.engine import render
from cierra.errors import CierraError
from cierra.format import format_program, program_hash
from cierra.history import diff
from cierra.parser import parse
from cierra.prove import lines, prove_pair, prove_program

HEAD = "cierra 0.1\ninput linear_rec709\noutput aces2(display: srgb)\n"
CHECKS = """key faces = box(centre: [0.5, 0.5], size: [0.2, 0.3], soft: 0.1)
key rest = not box(centre: [0.5, 0.5], size: [0.2, 0.3], soft: 0.1)
check faces_warmer = change(at: faces, measure: warmth, by: 0.5..15)
check rest_kept = keep(at: rest)
"""


def _warm_node():
    """A gentle warm move, whichever way the op's own parameters spell it."""
    return "node warm = printer_lights(red: 2, blue: -2)\n"


def program(masked, checks=CHECKS):
    mask = "  mask key(faces)\n" if masked else ""
    return load(HEAD + checks + _warm_node() + mask + "graph warm\n")


def grey(h=120, w=200, v=0.5):
    return np.full((3, h, w), v)


def by_name(res):
    return {r["check"]: r for r in res["checks"]}


def test_round_trip_and_no_effect_on_the_render():
    prog = program(True)
    text = format_program(prog)
    assert "check rest_kept = keep(at: rest)" in text  # defaults left out
    assert format_program(load(text)) == text
    bare = load(text[:text.index("check ")])
    img = frame("pens")[:, ::4, ::4]
    assert np.array_equal(render(prog, img), render(bare, img))
    assert program_hash(prog) != program_hash(bare)  # a different claim is a different version
    assert any("check rest_kept" in ln for ln in diff(bare, prog))
    assert not [w for w in check(parse(text))[1] if "no node uses" in w]  # a key only a check reads is used


@pytest.mark.parametrize("line, says", [
    ("check a = look_good()", "unknown check"),
    ("check a = keep(at: nowhere)", "no key statement named"),
    ("check a = keep(at: warm)", "that is a node"),
    ("check a = keep(at: carried)", "cannot use a node's key"),
    ("check a = keep(max_de: keys(linear, 0: 1, 9: 2))", "keyframes are not allowed"),
    ("check a = change(measure: warmth)", "needs 'by'"),
    ("check a = change(measure: beauty, by: 1..2)", "expected one of"),
    ("check a = change(measure: warmth, by: 2..1)", "reversed"),
    ("check faces = keep()", "defined twice"),
    ("check a = keep()\ncheck a = keep()", "defined twice"),
    ("\n".join(f"check c{i} = keep()" for i in range(33)), "at most 32"),
])
def test_rejects(line, says):
    src = (HEAD + "key faces = skin()\nkey carried = key(warm)\n" + _warm_node() + "  mask key(faces)\ngraph warm\n"
           + line + "\n")
    with pytest.raises(CierraError, match=says):
        load(src)


def test_faces_only_edit_is_proved_and_a_whole_picture_move_is_not():
    """The control: the same warm move over everything meets the 'warmer faces' claim, and must still be refused."""
    img = frame("pens")
    good = prove_program(program(True), img)
    assert good["ok"], lines(good)
    assert by_name(good)["rest_kept"]["edge_pct"] > 0  # the soft edge is reported, not hidden
    wash = prove_program(program(False), img)
    rows = by_name(wash)
    assert rows["faces_warmer"]["ok"] and not rows["rest_kept"]["ok"] and not wash["ok"]


def test_change_wants_the_right_way_and_amount():
    prog = program(True, CHECKS.replace("0.5..15", "-15..-0.5"))
    assert not by_name(prove_program(prog, frame("pens")))["faces_warmer"]["ok"]
    p = load(HEAD + "check up = change(measure: lightness, by: 4..6)\n")
    base = grey(v=0.5)
    assert by_name(prove_pair(p, base, base + 0.05))["up"]["ok"]
    assert not by_name(prove_pair(p, base, base + 0.10))["up"]["ok"]  # too much
    assert not by_name(prove_pair(p, base, base))["up"]["ok"]         # nothing happened


def test_keep_sees_a_spot_the_mean_hides():
    """A wrong patch on 1 % of the picture: the mean difference is tiny and the 90th percentile is 0."""
    p = load(HEAD + "check kept = keep(share_pct: 5)\n")
    before = grey()
    after = before.copy()
    after[0, 40:52, 60:80] += 0.08  # 240 of 24000 cells
    r = by_name(prove_pair(p, before, after))["kept"]
    assert not r["ok"] and r["spot_pct"] == pytest.approx(1.0) and r["mean_de00"] < 0.2
    assert r["spot_where"] == [0.3, 0.333, 0.4, 0.433]
    scattered = before.copy()
    scattered[0, ::10, ::10] += 0.08  # the same number of cells, none touching
    assert by_name(prove_pair(p, before, scattered))["kept"]["ok"]
    strict = load(HEAD + "check kept = keep(share_pct: 0.5)\n")  # but the total share is a limit of its own
    assert not by_name(prove_pair(strict, before, scattered))["kept"]["ok"]


def test_the_region_comes_from_the_picture_before():
    """An edit that paints new colour elsewhere cannot move the region with it."""
    p = load(HEAD + "key red = qualifier(hue: 60..150, sat: 0.02..1)\ncheck c = change(at: red, measure: warmth, "
                    "by: 1..100)\n")
    before = grey()
    before[:, 20:60, 20:60] = np.array([0.6, 0.3, 0.3])[:, None, None]
    after = before.copy()
    after[:, 70:110, 100:180] = np.array([0.9, 0.2, 0.2])[:, None, None]
    r = by_name(prove_pair(p, before, after))["c"]
    assert not r["ok"] and r["change"] == 0


def test_fails_closed():
    p = load(HEAD + "key red = qualifier(hue: 60..150, sat: 0.02..1)\ncheck c = keep(at: red)\n")
    r = prove_pair(p, grey(), grey())
    assert not r["ok"] and "too small" in r["checks"][0]["text"]  # an empty region is not a pass
    nan = grey()
    nan[1, 3, 3] = np.nan
    q = load(HEAD + "check c = keep()\n")
    for pair in ((grey(), nan), (nan, grey())):
        assert not prove_pair(q, *pair)["ok"]
    with pytest.raises(ValueError, match="differ in size"):
        prove_pair(q, grey(), grey(h=100))
    with pytest.raises(ValueError, match="states no checks"):
        prove_pair(load(HEAD), grey(), grey())
    with pytest.raises(ValueError, match="not supported yet"):
        prove_pair(load(HEAD + "requires depth\ncheck c = keep()\n"), grey(), grey())


def test_damage_blocks_the_proof():
    p = load(HEAD + "check up = change(measure: lightness, by: 1..90)\n")
    before = np.clip(np.linspace(0.02, 0.9, 200)[None, None, :] * np.ones((3, 120, 1)), 0, 1)
    r = prove_pair(p, before, np.clip(before * 1.6, 0, 1))
    assert r["checks"][0]["ok"] and r["damage"] and not r["ok"]


def test_command_line(tmp_path, capsys):
    from cierra.__main__ import main, write_png
    prog = tmp_path / "p.cierra"
    prog.write_text(HEAD + CHECKS + _warm_node() + "  mask key(faces)\ngraph warm\n")
    out = tmp_path / "r.json"
    assert main(["prove", str(prog), "tests/data/frames/pens.npy", "--json", str(out)]) == 0
    assert "PROVED" in capsys.readouterr().out and json.loads(out.read_text())["ok"]
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    write_png(a, grey())
    write_png(b, grey(v=0.6))
    assert main(["prove", str(prog), str(a), str(b)]) == 1
    assert "FAIL  rest_kept" in capsys.readouterr().out
    prog.write_text(HEAD)
    assert main(["prove", str(prog), str(a), str(b)]) == 2


# ---- the faults people see first: each planted next to an edit that must pass

def lch_picture(L, c, h):
    """(3, H, W) sRGB codes of a CIELAB picture given as lightness, chroma and hue (deg), each (H, W) or a number."""
    from cierra import colour as C
    L, c, h = np.broadcast_arrays(np.asarray(L, float), np.asarray(c, float), np.radians(np.asarray(h, float)))
    fy = (L + 16) / 116
    f = np.stack([fy + c * np.cos(h) / 500, fy, fy - c * np.sin(h) / 200])
    d = 6 / 29
    xyz = np.where(f > d, f ** 3, 3 * d * d * (f - 4 / 29)) * C._xyz(C.D65)[:, None, None]
    return C.srgb_encode(np.clip(C.apply_matrix(np.linalg.inv(C.M709_XYZ), xyz), 0, 1))


SHAPE = (120, 200)
RAMP = np.linspace(-1, 1, 200)[None] * np.ones((120, 1))
PATCH = np.zeros(SHAPE, bool)
PATCH[40:60, 60:90] = True  # 600 of 24000 cells: 2.5 %


def one(check, before, after):
    return by_name(prove_pair(load(HEAD + f"check c = {check}\n"), before, after))["c"]


@pytest.mark.parametrize("hue, wrong", [(275, 305), (85, 45)], ids=["blue sky to violet", "yellow to pink"])
def test_hue_catches_a_turned_colour(hue, wrong):
    before = lch_picture(60 + 5 * RAMP, 25, hue)
    good = lch_picture(54 + 6 * RAMP, 30, hue + 3)  # denser, richer, the same colour
    assert one("hue()", before, good)["ok"]
    spot = lch_picture(60 + 5 * RAMP, 25, np.where(PATCH, wrong, hue))
    r = one("hue()", before, spot)
    assert not r["ok"] and r["spot_pct"] == pytest.approx(2.5, abs=0.05) and abs(r["value"]) < 1  # the median hides it
    assert not one("hue()", before, lch_picture(60 + 5 * RAMP, 25, wrong))["ok"]
    assert "too little colour" in one("hue()", grey(), grey(v=0.6))["text"]


def test_left_catches_a_washed_out_sunset():
    before = lch_picture(65 + 8 * RAMP, 40, 55)
    assert one("left(measure: colour)", before, lch_picture(62 + 8 * RAMP, 34, 55))["ok"]
    r = one("left(measure: colour)", before, lch_picture(65 + 8 * RAMP, np.where(PATCH, 12, 40), 55))
    assert not r["ok"] and r["value"] > 95


def test_left_catches_bright_parts_gone_flat():
    texture = 3 * np.sin(np.arange(200) * 1.3)[None] * np.ones((120, 1))
    before = lch_picture(88 + texture, 0, 0)
    assert one("left(measure: detail)", before, lch_picture(86 + 0.8 * texture, 0, 0))["ok"]
    r = one("left(measure: detail)", before, lch_picture(np.where(PATCH, 91, 88 + texture), 0, 0))
    assert not r["ok"]
    assert "too little detail" in one("left(measure: detail)", grey(), grey(v=0.6))["text"]


def test_white_catches_colour_in_a_clipped_lamp():
    before = grey(v=0.3)
    before[:, PATCH] = 1.0
    good, bad = before * 0.95, before * 0.95
    bad[2, PATCH] = 0.8
    assert one("white()", before, good)["ok"]
    assert not one("white()", before, bad)["ok"]
    r = one("white()", grey(), grey(v=0.6))
    assert r["ok"] and r["cells_read"] == 0 and "nothing to keep" in r["text"]


def test_the_same_picture_twice_is_not_a_proof():
    r = prove_pair(load(HEAD + "check c = keep()\n"), grey(), grey())
    assert r["checks"][0]["ok"] and r["same"] and not r["ok"]
    assert any(ln.startswith("NOTHING DONE") for ln in lines(r))


# ------------------------------------------------- the proof file

FILE_CHECKS = CHECKS.replace("by: 0.5..15", "by: 0.2..30")


@pytest.fixture
def proof(tmp_path):
    from cierra.__main__ import main, write_png
    src, out, prog = tmp_path / "in.png", tmp_path / "out.png", tmp_path / "p.cierra"
    y, x = np.mgrid[0:120, 0:200] / 200
    write_png(src, np.stack([0.3 + 0.3 * x, 0.35 + 0.2 * y, 0.4 - 0.2 * x]))
    prog.write_text(format_program(program(True, FILE_CHECKS + "check whole = keep(max_de: 40)\n")))
    code = main(["prove", str(prog), str(src), "--out", str(out)])
    return code, src, out, prog, tmp_path / "out.png.proof.json"


def test_proof_file_round_trip(proof, capsys):
    from cierra.__main__ import main
    code, src, out, _, rec = proof
    assert code == 0, capsys.readouterr().out
    r = json.loads(rec.read_text())
    assert r["result"] == "pass" and r["record"] == {"form": "edit-record", "version": 2} and r["edit"] == "program"
    assert r["nodes"]["warm"]["ran"] and r["nodes"]["warm"]["changed_de00"] > 1 and r["unwatched_pct"] == 0
    assert r["checks"][0]["asked"]["by"] == [0.2, 30]
    assert main(["verify", str(rec), str(src), str(out)]) == 0


@pytest.mark.parametrize("fault, step", [
    ("one pixel", "picture after"), ("other source", "picture before"), ("number", "measure the same"),
    ("answer", "measure the same"), ("result", "measure the same"), ("program", "whole"), ("spaces", "whole"),
    ("other program", "makes this picture again")])
def test_verify_finds_a_planted_fault(proof, fault, step, capsys):
    from PIL import Image

    from cierra.__main__ import main
    from cierra.record import canonical
    import hashlib
    _, src, out, _, rec = proof
    r = json.loads(rec.read_text())
    if fault in ("one pixel", "other source"):
        p = out if fault == "one pixel" else src
        a = np.array(Image.open(p))
        a[3, 5, 1] ^= 1
        Image.fromarray(a).save(p)
    elif fault == "number":
        r["checks"][0]["value"] += 0.01
    elif fault == "answer":
        r["checks"][1]["pass"] = False
    elif fault == "result":
        r["result"] = "fail"
    elif fault in ("program", "other program"):
        text = r["program"]["text"].replace("red: 2", "red: 6")
        assert text != r["program"]["text"]
        r["program"]["text"] = text
        if fault == "other program":
            r["program"]["sha256"] = hashlib.sha256(text.encode()).hexdigest()
    rec.write_text(json.dumps(r) if fault == "spaces" else canonical(r))
    capsys.readouterr()
    assert main(["verify", str(rec), str(src), str(out)]) == 1
    failed = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("FAIL")]
    assert failed and step in failed[0], failed


def test_new_metadata_does_not_break_the_proof(proof, capsys):
    from PIL import Image, PngImagePlugin

    from cierra.__main__ import main
    _, src, out, _, rec = proof
    info = PngImagePlugin.PngInfo()
    info.add_text("note", "copied")
    Image.open(out).save(out, pnginfo=info)
    capsys.readouterr()
    assert main(["verify", str(rec), str(src), str(out)]) == 0
    assert "the file differs" in capsys.readouterr().out


def test_an_edit_that_does_nothing_gets_no_proof(proof, tmp_path, capsys):
    from cierra.__main__ import main
    _, src, _, _, _ = proof
    p, out = tmp_path / "idle.cierra", tmp_path / "idle.png"
    p.write_text(HEAD + "check whole = keep()\nnode warm = printer_lights(red: 0)\ngraph warm\n")
    capsys.readouterr()
    assert main(["prove", str(p), str(src), "--out", str(out)]) == 1
    text = capsys.readouterr().out
    assert "NOTHING DONE" in text and "no effect on this picture: node warm" in text


def test_a_pair_made_elsewhere_is_measured_not_run(proof, tmp_path):
    from cierra.__main__ import main
    _, src, out, prog, _ = proof
    rec = tmp_path / "pair.json"
    assert main(["prove", str(prog), str(src), "--record", str(rec)]) == 2  # nothing delivered to record
    assert main(["prove", str(prog), str(src), "--out", str(src)]) == 2  # never over the source
    assert main(["prove", str(prog), str(src), str(out), "--record", str(src)]) == 2
    main(["prove", str(prog), str(src), str(out), "--record", str(rec)])
    assert json.loads(rec.read_text())["edit"] == "other" and json.loads(rec.read_text())["nodes"] == {}
    main(["verify", str(rec), str(src), str(out)])


def _with_profile(path, profile):
    """The same colours written with another profile's codes, tagged. profile: "Display P3" or a made-up one."""
    from PIL import Image

    from cierra import colour as C
    from cierra.__main__ import read_image
    lin = C.apply_matrix(np.linalg.inv(C.rgb_to_xyz("p3d65")) @ C.M709_XYZ, C.srgb_decode(read_image(path)))
    a = (np.clip(C.srgb_encode(lin), 0, 1).transpose(1, 2, 0) * 255 + 0.5).astype(np.uint8)
    dest = path.with_name(path.stem + "_p3.png")
    Image.fromarray(a).save(dest, icc_profile=_icc(profile))
    return dest


def _icc(name):
    """The sRGB profile with another description: only the name is read, the colours come from the standard."""
    from PIL import ImageCms
    data = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    old = "sRGB built-in"
    new = name.ljust(len(old), "\0")
    out = data.replace(old.encode("utf-16-be"), new.encode("utf-16-be")).replace(old.encode(), new.encode())
    assert out != data
    return out


def test_a_display_p3_photo_is_measured_in_its_own_colours(proof):
    from cierra.__main__ import ImageInputError, read_display, read_image
    _, src, _, _, _ = proof
    p3 = _with_profile(src, "Display P3")
    img, codes, profile, _ = read_display(p3)
    assert profile == "Display P3" and np.abs(img - read_image(src)).max() < 1.5 / 255  # two 8-bit roundings
    assert np.abs(codes - img).max() > 3 / 255  # untouched codes would have been read as other colours
    with pytest.raises(ImageInputError, match="colour profile"):
        read_display(_with_profile(src, "Wide 1998"))


@pytest.mark.parametrize("turn", range(1, 9))
def test_a_turned_photo_is_read_upright(tmp_path, turn):
    from PIL import Image, ImageOps

    from cierra.__main__ import read_display
    a = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    ex = Image.Exif()
    ex[274] = turn
    Image.fromarray(a).save(tmp_path / "t.png", exif=ex)
    with Image.open(tmp_path / "t.png") as im:
        want = np.asarray(ImageOps.exif_transpose(im)).transpose(2, 0, 1) / 255
    assert np.array_equal(read_display(tmp_path / "t.png")[0], want)


def test_hue_ignores_a_turn_too_small_to_see():
    def pair(c):
        return lch_picture(60 + 5 * RAMP, c, 40), lch_picture(60 + 5 * RAMP, c, 52)
    assert one("hue()", *pair(9))["ok"]  # 12 degrees at C* 9: 1.9, not noticed
    assert not one("hue()", *pair(25))["ok"]  # the same turn at C* 25: 5.2


def test_the_readme_example(tmp_path, capsys):
    """The two versions of the blue pot, and the numbers README.md quotes."""
    from conftest import ROOT

    from cierra.__main__ import main
    pic, text = str(ROOT / "tests/data/frames/window_0.npy"), (ROOT / "examples/blue_pot.cierra").read_text()
    assert main(["prove", str(ROOT / "examples/blue_pot.cierra"), pic]) == 0
    capsys.readouterr()
    first_try = tmp_path / "first.cierra"
    first_try.write_text(text.replace("  mask key(red) and key(pot)", "  mask key(red)"))
    assert main(["prove", str(first_try), pic, "--out", str(tmp_path / "first.png")]) == 1
    said = [ln for ln in capsys.readouterr().out.splitlines() if not ln.startswith("wrote")]
    readme = (ROOT / "README.md").read_text()
    assert "\n".join(said) in readme


def test_a_program_that_cannot_be_read_is_not_a_failed_proof(tmp_path):
    from conftest import ROOT

    from cierra.__main__ import main
    (tmp_path / "bad.cierra").write_text("cierra 0.1\ninput nonsense\n")
    assert main(["prove", str(tmp_path / "bad.cierra"), str(ROOT / "tests/data/frames/window_0.npy")]) == 2


# ------------------------------------------------- a changed proof file, a changed picture, an edit that hides

def _set(path, value):
    def change(r):
        *way, last = path
        for k in way:
            r = r[k]
        r[last] = value
    return change


LIES = {
    "a check's text": _set(["checks", 1, "text"], "moved nothing at all, 0.00 %"),
    "its limit": _set(["checks", 1, "asked", "max_de"], 5.0),
    "its claim": _set(["checks", 1, "check"], "keep()"),
    "a value as text": _set(["checks", 0, "value"], "3.5"),
    "a huge value": _set(["checks", 0, "value"], 10 ** 400),
    "a huge share": _set(["unwatched_pct"], 10 ** 400),
    "a huge node": _set(["nodes", "warm", "changed_de00"], -10 ** 400),
    "unwatched share": _set(["unwatched_pct"], 7.0),
    "a node that ran": _set(["nodes", "warm", "ran"], False),
    "what a node did": _set(["nodes", "warm", "changed_de00"], 0),
    "tool": _set(["tool", "name"], "other"),
    "output": _set(["colour", "output"], "hdr"),
    "models": _set(["models"], ["x"]),
    "damage": _set(["damage"], 3),
    "damage in words": _set(["damage"], ["none"]),
    "size": _set(["delivered", "size"], [1, 1]),
    "orientation": _set(["source", "orientation"], 3),
    "an extra field": _set(["extra"], "approved by all"),
    "an extra field inside": _set(["checks", 0, "note"], "approved"),
    "a check twice": lambda r: r["checks"].insert(0, {**r["checks"][1], "pass": False, "value": 0.0}),
    "a check left out": lambda r: r["checks"].pop(),
    "pass missing": lambda r: r["checks"][0].pop("pass"),
    "nodes missing": lambda r: r.pop("nodes"),
    "a remark in the program": lambda r: r["program"].update(
        text=r["program"]["text"] + "# approved\n",
        sha256=__import__("hashlib").sha256((r["program"]["text"] + "# approved\n").encode()).hexdigest()),
}


def _verify(rec, src, out, tmp_path, change=None):
    from cierra.__main__ import main
    from cierra.record import canonical
    r = json.loads(rec.read_text())
    if change:
        change(r)
    (tmp_path / "t.json").write_text(canonical(r))
    return main(["verify", str(tmp_path / "t.json"), str(src), str(out)])


@pytest.mark.parametrize("lie", LIES)
def test_a_changed_field_is_not_verified(proof, tmp_path, lie, capsys):
    _, src, out, _, rec = proof
    capsys.readouterr()
    assert _verify(rec, src, out, tmp_path, LIES[lie]) == 1
    said = capsys.readouterr().out
    assert "PASS  the proof file is whole" in said and said.endswith("NOT VERIFIED\n")


def test_what_verify_cannot_check_is_said(proof, tmp_path, capsys):
    _, src, out, _, rec = proof
    capsys.readouterr()
    assert _verify(rec, src, out, tmp_path, _set(["made"], "2020-01-01T00:00:00Z")) == 0
    assert "NOTE  not checked" in capsys.readouterr().out
    # another machine's last digits
    assert _verify(rec, src, out, tmp_path, lambda r: _set(["checks", 0, "value"], r["checks"][0]["value"] + .001)(r)) == 0


@pytest.mark.parametrize("change", [
    _set(["frame"], "x"), _set(["frame"], True), _set(["program", "text"], 3), _set(["made"], "approved by all"),
    _set(["tool", "version"], "approved by all"), _set(["source"], 3), _set(["edit"], "none"),
    lambda r: r.pop("delivered"), lambda r: r.pop("result")])
def test_what_is_no_proof_file_ends_in_one_line(proof, tmp_path, change, capsys):
    _, src, out, _, rec = proof
    capsys.readouterr()
    assert _verify(rec, src, out, tmp_path, change) == 2
    said = capsys.readouterr()
    assert not said.out and said.err.count("\n") == 1 and "not a proof file" in said.err


def test_files_that_cannot_be_read_end_in_one_line(proof, tmp_path, capsys):
    from cierra.__main__ import main
    _, src, out, prog, rec = proof
    deep, bytes_, none = tmp_path / "deep.json", tmp_path / "b.json", tmp_path / "none"
    deep.write_text("[" * 100000)
    bytes_.write_bytes(b"\xff\xfe")
    capsys.readouterr()
    for args in (["verify", deep, src, out], ["verify", bytes_, src, out], ["verify", none, src, out],
                 ["verify", rec, none, out], ["prove", prog, none], ["prove", none, src], ["prove", prog, src, none],
                 ["prove", bytes_, src], ["prove", prog, rec]):
        assert main([str(a) for a in args]) == 2, args
        assert capsys.readouterr().err.count("\n") == 1, args


def test_a_picture_over_the_size_limit_ends_in_one_line(proof, monkeypatch, capsys):
    from PIL import Image

    from cierra.__main__ import main
    _, src, out, prog, rec = proof
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 1000)
    capsys.readouterr()
    assert main(["prove", str(prog), str(src), str(out)]) == 2
    assert capsys.readouterr().err.count("\n") == 1
    assert main(["verify", str(rec), str(src), str(out)]) == 1 and "NOT VERIFIED" in capsys.readouterr().out


def test_a_proof_that_failed_does_not_read_like_a_good_one(proof, tmp_path, capsys):
    from cierra.__main__ import main
    _, src, _, prog, _ = proof
    prog.write_text(prog.read_text().replace("  mask key(faces)\n", ""))
    bad = tmp_path / "bad.png"
    assert main(["prove", str(prog), str(src), "--out", str(bad)]) == 1
    capsys.readouterr()
    assert main(["verify", f"{bad}.proof.json", str(src), str(bad)]) == 3
    assert capsys.readouterr().out.endswith("VERIFIED: the recorded result is FAIL\n")


def test_a_picture_shown_differently_elsewhere_is_refused(proof, tmp_path, capsys):
    from PIL import Image, PngImagePlugin

    from cierra.__main__ import main
    _, src, out, prog, rec = proof
    im = Image.open(out).convert("RGB")
    half = im.copy()
    half.putalpha(Image.fromarray(np.where(np.arange(im.width) < 100, 0, 255).astype(np.uint8)[None].repeat(im.height, 0)))
    full = im.copy()
    full.putalpha(255)
    gamma, code = PngImagePlugin.PngInfo(), PngImagePlugin.PngInfo()
    gamma.add(b"gAMA", (100000).to_bytes(4, "big"))
    code.add(b"cICP", bytes([9, 16, 0, 1]))
    for name, picture, more, ok in (
            ("half.png", half, {}, False), ("half.tif", half, {}, False), ("full.png", full, {}, True),
            ("full.tif", full, {}, True), ("gamma.png", im, {"pnginfo": gamma}, False),
            ("code.png", im, {"pnginfo": code}, False),
            ("two.tif", im, {"save_all": True, "append_images": [full.convert("RGB").rotate(180)]}, False),
            ("phone.mpo", im, {"save_all": True, "append_images": [full.convert("RGB").rotate(180)]}, None),
            ("two.png", im, {"save_all": True, "append_images": [full.convert("RGB").rotate(180)]}, False)):
        picture.save(tmp_path / name, **more)
        if ok is None:  # a JPEG with an extra picture: the main one is measured
            assert main(["prove", str(prog), str(src), str(tmp_path / name)]) < 2
            continue
        assert main(["verify", str(rec), str(src), str(tmp_path / name)]) == (0 if ok else 1), name
        assert (main(["prove", str(prog), str(src), str(tmp_path / name)]) == 2) is not ok, name


def test_a_pair_tagged_with_another_turn_is_not_the_recorded_one(proof, tmp_path, capsys):
    from PIL import Image

    from cierra.__main__ import main
    _, src, out, _, _ = proof
    prog, rec, ex = tmp_path / "w.cierra", tmp_path / "pair.json", Image.Exif()
    prog.write_text(HEAD + "check whole = keep(max_de: 40)\n")
    assert main(["prove", str(prog), str(src), str(out), "--record", str(rec)]) == 0
    assert main(["verify", str(rec), str(src), str(out)]) == 0
    ex[274] = 3
    turned = [tmp_path / "s.png", tmp_path / "o.png"]
    for a, b in zip((src, out), turned):
        Image.open(a).save(b, exif=ex)
    capsys.readouterr()
    assert main(["verify", str(rec), *map(str, turned)]) == 1
    assert "another orientation" in capsys.readouterr().out


def test_no_output_overwrites_an_input_or_another_output(proof, tmp_path):
    import os

    from cierra.__main__ import main
    _, src, _, prog, _ = proof
    kept = {p: p.read_bytes() for p in (src, prog)}
    os.link(prog, tmp_path / "same_file.json")
    new, dotted = tmp_path / "new.png", f"{tmp_path}/./new.png"
    for more in (["--json", prog], ["--json", src], ["--json", tmp_path / "same_file.json"], ["--out", new, "--record", dotted],
                 ["--out", new, "--json", dotted], ["--out", new, "--json", f"{new}.proof.json"]):
        assert main(["prove", str(prog), str(src), *map(str, more)]) == 2, more
        assert not new.exists() and all(p.read_bytes() == b for p, b in kept.items()), more


def test_what_a_check_did_not_read_is_unwatched():
    """The grey rest of a picture with one coloured strip turns red: `hue` cannot see it, and must say so."""
    strip = np.arange(200)[None] * np.ones((120, 1)) < 4
    before = np.where(strip, np.array([.7, .4, .3])[:, None, None], .45)
    after = np.where(strip, before, np.array([.6, .45, .45])[:, None, None])
    res = prove_pair(load(HEAD + "check c = hue()\n"), before, after)
    assert res["checks"][0]["ok"] and res["unwatched_pct"] == 98 and any("98 %" in ln for ln in lines(res))
    assert prove_pair(load(HEAD + "check w = white()\n"), before, after)["unwatched_pct"] == 100


def test_a_small_lamp_or_a_small_colour_counts_in_full():
    """15 x 15 cells are 0.15 % of the picture, under the limit of 0.2 %, but all there is of the lamp."""
    lamp = np.zeros((320, 480), bool)
    lamp[100:115, 100:115] = True
    before = np.where(lamp, 1.0, 0.4) * np.ones((3, 1, 1))
    after = before.copy()
    after[1, lamp] = 0.45
    assert not one("white()", before, after)["ok"]
    red, green = (np.where(lamp, np.array(c)[:, None, None], 0.4) for c in ([.7, .3, .3], [.3, .7, .3]))
    assert not one("hue()", red, green)["ok"] and not one("left(measure: colour)", red, before * 0 + 0.4)["ok"]


def test_the_last_columns_and_rows_are_measured():
    before = np.full((3, 962, 1442), 0.5)
    for part in (np.s_[:, :, -2:], np.s_[:, -2:, :]):
        after = before.copy()
        after[part] = np.array([1.0, 0, 0])[:, None, None]
        assert one("keep(share_pct: 0.1, spot_pct: 0.1)", before, after)["max_de00"] > 30


def test_an_edit_too_small_for_8_bits_is_no_edit(tmp_path, capsys):
    img = frame("pens")[:, ::4, ::4]
    for node in ("printer_lights(red: 0.0000001)", "exposure(stops: 0)"):
        res = prove_program(load(HEAD + f"check k = keep()\nnode n = {node}\ngraph n\n"), img)
        assert res["same"] and not res["ok"]


def test_a_change_inside_the_cells_is_a_written_limit():
    """Not a wish: what the measurement cannot see, so that the documents stay true. README.md and spec section 13."""
    before = np.full((3, 300, 1440), 0.5)
    after = before + np.where(np.arange(1440) % 3 == 0, 0.24, -0.12)
    assert one("keep(max_de: 3)", before, after)["ok"]
    from conftest import ROOT
    assert "averages out" in (ROOT / "README.md").read_text() and "averages out" in (ROOT / "docs/spec.md").read_text()


def test_a_result_is_text_never_a_mark_on_the_picture(proof, tmp_path, capsys):
    """The finished picture is the program's render and nothing else, whether the checks pass or fail; the inputs stay as
    they were; the result is printed and written to one file of its own. No module of the package can draw or letter."""
    from conftest import ROOT
    from PIL import Image

    from cierra.__main__ import main, read_display
    _, src, _, prog, _ = proof
    failing = tmp_path / "failing.cierra"
    failing.write_text(prog.read_text().replace("  mask key(faces)\n", ""))
    given = {p: p.read_bytes() for p in (src, prog, failing)}
    for p, code in ((prog, 0), (failing, 1)):
        there, out = set(tmp_path.iterdir()), tmp_path / f"{p.stem}_done.png"
        capsys.readouterr()
        assert main(["prove", str(p), str(src), "--out", str(out)]) == code
        assert set(tmp_path.iterdir()) - there == {out, tmp_path / f"{out.name}.proof.json"}
        want = render(load(p.read_text()), read_display(src)[0], input="srgb_photo")
        with Image.open(out) as im:
            assert np.array_equal(np.asarray(im), (np.clip(want, 0, 1).transpose(1, 2, 0) * 255 + 0.5).astype(np.uint8))
            assert not im.info
        picture = out.read_bytes()
        main(["verify", f"{out}.proof.json", str(src), str(out)])
        assert out.read_bytes() == picture and all(f.read_bytes() == b for f, b in given.items())
        said = capsys.readouterr().out.lower() + (tmp_path / f"{out.name}.proof.json").read_text().lower()
        assert "authentic" not in said and "verified original" not in said
    code = "".join(f.read_text(encoding="utf-8") for f in (ROOT / "cierra").rglob("*.py"))
    assert "ImageDraw" not in code and "ImageFont" not in code

"""Pack looks: the finish rule, the Y cyclotron and the model contract."""
# Copyright (C) 2026 Colin Sullivan and contributors
# SPDX-License-Identifier: GPL-2.0-only
import math
import os
import sys

import pytest

from _run import gbtvgr, ok

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
np = pytest.importorskip("numpy")

from gbtvgr import pack, smb, tex  # noqa: E402

BLUE = (0x4E, 0x8A, 0xCB)


def test_finish_rule_synthetic():
    """The median grey lands on the colour, a bright grey rolls off below white, paint keeps its colour."""
    px = [(100, 100, 100, 255)] * 5 + [(200, 200, 200, 255), (200, 30, 30, 255)]
    rgba = bytes(c for p in px for c in p)
    out = pack.finish_rgba(rgba, len(px), 1, BLUE).reshape(-1, 4)
    assert tuple(out[0][:3]) == BLUE
    assert all(out[5][:3] < 255) and out[5][2] > BLUE[2]
    assert tuple(out[6]) == px[6]


def test_finish_name_cap(game_dir):
    lib = pack._library(game_dir)
    with pytest.raises(ValueError):
        pack.finish_files(lib, "x" * 35, BLUE)


def _rgba(data):
    th = tex.parse_header(data)
    w, h, rgba = tex.decode(data, max_size=th["w"])
    return np.frombuffer(rgba, np.uint8).reshape(h, w, 4).astype(float)


def test_finish_decodes_to_rule(game_dir, tmp_path):
    """Decode the built texture: grey metal sits at the colour, labels stay as shipped."""
    ok(gbtvgr("pack", "finish", "--color", "#4E8ACB", "--name", "proton_pack_blue", "-o", tmp_path, "--game", game_dir))
    lib = pack._library(game_dir)
    shipped = _rgba(lib.read(pack.SHIPPED_TEX))
    built = _rgba((tmp_path / "art" / "weapons" / "proton_pack_blue_diff.tex").read_bytes())
    assert built.shape == shipped.shape
    c = shipped[..., :3] / 255
    mx, mn = c.max(-1), c.min(-1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    lum = c @ np.array([0.299, 0.587, 0.114])
    grey = sat < 0.18
    near = grey & (np.abs(lum / np.median(lum[grey]) - 1) < 0.02)
    assert np.abs(np.median(built[near][:, :3], 0) - BLUE).max() <= 8   # BC1 keeps 5-6-5 bits
    paint = sat > 0.42
    assert np.abs(built[paint][:, :3] - shipped[paint][:, :3]).mean() < 6
    mtb = (tmp_path / "materials" / "weap" / "proton_pack_blue.mtb").read_bytes()
    old = lib.read("materials\\weap\\proton_pack.mtb")
    # The dependency list keeps the shipped name. BluePackTest drew in game that way.
    assert len(mtb) == len(old) and b"weapons\\proton_pack_blue_diff.tga" in mtb and mtb.count(pack.PACK_DIFF) == old.count(pack.PACK_DIFF) - 1


def test_contract_retail(game_dir):
    lib = pack._library(game_dir)
    for kind, c in pack.CONTRACT.items():
        assert pack.check(smb.parse(lib.read(c["file"])), kind) == [], kind
    assert pack.check(smb.parse(lib.read(pack.VENT)), "shell")


def test_y_vent(game_dir, tmp_path):
    """Three lights 120 degrees apart in every pose, the fourth folded, the metal kept for finishes."""
    ok(gbtvgr("pack", "y-vent", "-o", tmp_path, "--game", game_dir))
    path = tmp_path / "models" / "weapons" / "weap_proton_vent.smb"
    assert "fits the cyclotron slot" in ok(gbtvgr("pack", "check", path, "--as", "cyclotron"))
    lib = pack._library(game_dir)
    a = smb.parse(lib.read(pack.VENT))
    b = smb.parse(path.read_bytes())
    assert a["poses"] == b["poses"] and a["materials"] == b["materials"]
    assert pack.lights_used(b) == list(pack.SERIES[:3])
    c = pack.row(a, 0, pack.LIGHTS[1][0])[1][:2]
    for k in range(a["nposes"]):
        ang = []
        for n in (1, 2, 3):
            v = pack.world(b, k, pack.LIGHTS[n][0]).mean(0)[:2] - c
            ang.append(math.degrees(math.atan2(v[1], v[0])))
        seps = [(ang[0] - ang[1]) % 360, (ang[1] - ang[2]) % 360, (ang[2] - ang[0]) % 360]
        assert max(abs(s - 120) for s in seps) < 0.05, k


def test_anim_codec_roundtrip(game_dir):
    """The exporter's codec half: unpack every pose, rebuild with the same points, same bytes."""
    from gbtvgr.mesh import smb_blend
    lib = pack._library(game_dir)
    for kind, c in pack.CONTRACT.items():
        data = lib.read(c["file"])
        m = smb.parse(data)
        pts = {i: smb_blend.part_points(p) for i, p in enumerate(m["parts"])}
        assert smb_blend.write(smb_blend.rebuild(m, smb_blend.unpack_poses(m), pts)) == data, kind


def test_anim_blender_gate(game_dir):
    """Import then export in Blender gives the same bytes. Set BLENDER to the executable, and the scratch must be on a drive Blender sees."""
    import subprocess
    exe, work = os.environ.get("BLENDER"), os.environ.get("GB_BLENDER_WORK")
    if not exe or not work:
        pytest.skip("needs BLENDER and GB_BLENDER_WORK (a folder, with GB_BLENDER_WORK_NATIVE as Blender sees it)")
    native = os.environ.get("GB_BLENDER_WORK_NATIVE", work)
    lib = pack._library(game_dir)
    for kind, c in pack.CONTRACT.items():
        if kind != "shell":
            with open(os.path.join(work, "retail_%s.smb" % kind), "wb") as fh:
                fh.write(lib.read(c["file"]))
    src = os.environ.get("GB_BLENDER_SRC", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
    gate = os.environ.get("GB_BLENDER_GATE", os.path.join(os.path.dirname(os.path.abspath(__file__)), "blender", "smb_anim_gate.py"))
    pairs = ["retail_%s=%s" % (k, k) for k in pack.CONTRACT if k != "shell"]
    r = subprocess.run([exe, "-b", "--factory-startup", "--python", gate, "--", src, native] + pairs, capture_output=True, text=True, timeout=600)
    assert "ALL PASS" in r.stdout, r.stdout[-2000:] + r.stderr[-2000:]

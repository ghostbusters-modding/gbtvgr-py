"""Run inside Blender: import then export each <stem>.smb in a folder must give the same bytes.
blender -b --factory-startup --python smb_anim_gate.py -- <src dir> <folder> <stem>=<kind> ..."""
# Copyright (C) 2026 Colin Sullivan and contributors
# SPDX-License-Identifier: GPL-2.0-only
import os
import sys

argv = sys.argv[sys.argv.index('--') + 1:]
sys.path.insert(0, argv[0])
import bpy  # noqa: E402
from gbtvgr.mesh import smb_blend  # noqa: E402

ok = True
for pair in argv[2:]:
    stem, kind = pair.split('=')
    bpy.ops.wm.read_factory_settings(use_empty=True)
    src = os.path.join(argv[1], stem + '.smb')
    smb_blend.import_smb(src)
    col = [c for c in bpy.data.collections if smb_blend.PROP_SRC in c][0]
    data = smb_blend.export_smb(col, os.path.join(argv[1], stem + '.out.smb'), kind)
    same = data == open(src, 'rb').read()
    ok &= same
    print('GATE %s %s' % ('PASS' if same else 'FAIL', stem))
print('ALL PASS' if ok else 'FAILURES')

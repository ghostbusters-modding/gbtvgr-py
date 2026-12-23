#!/usr/bin/env python3
"""Build all six level-examples into loadable mod folders here: previews/modinfo.ini plus
the sets/world/art tree pipeline.build_all stages. Copy a folder into the game's mods/."""
# Copyright (C) 2026 Colin Sullivan and contributors
# SPDX-License-Identifier: GPL-2.0-only
import argparse
import importlib.util
import os
import shutil
import sys
import tempfile

from gbtvgr.level import pipeline
from gbtvgr.level.library import Library

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

# (script, mod folder)
TARGETS = [
    ('01_two_lights.py', '01_TwoLights'),
    ('02_spawn_minion.py', '02_SpawnMinion'),
    ('03_two_rooms.py', '03_TwoRoomsFiends'),
    ('04_floating_platforms.py', '04_FloatingPlatforms'),
    ('05_waves.py', '05_Waves'),
    ('06_mini_mission.py', '06_MiniMission'),
]

MODINFO = '''version="0.2.0"
compatibility="PC"
description="level-examples %s: %s"

[gbhook]
id    = %s
abi   = 1
stage = boot
'''


def load_module(script_name):
    """The scripts start with a digit, so they cannot be imported by name."""
    spec = importlib.util.spec_from_file_location(script_name[:-3], os.path.join(HERE, script_name))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_one(script_name, mod_name, lib):
    mod = load_module(script_name)
    doc = mod.make_document()
    mod_dir = os.path.join(HERE, mod_name)
    with tempfile.TemporaryDirectory() as tmp:
        res = pipeline.build_all(doc, lib, pipeline.BuildOptions(out_dir=tmp, install=False, pod=False))
        if not res.ok:
            raise SystemExit('%s: %s' % (mod_name, '; '.join(res.errors)))
        os.makedirs(mod_dir, exist_ok=True)
        shutil.copytree(res.files_dir, mod_dir, dirs_exist_ok=True)
    previews = os.path.join(mod_dir, 'previews')
    os.makedirs(previews, exist_ok=True)
    with open(os.path.join(previews, 'modinfo.ini'), 'w', encoding='utf-8') as fh:
        fh.write(MODINFO % (script_name[:2], doc.settings['description'], mod.STEM))
    print('%-26s -> %-22s level %s, nav %d node(s) in %d island(s)'
          % (script_name, mod_name, mod.STEM, len(res.nav.nodes), len(res.nav.islands)))
    for w in res.warnings:
        print('  warning:', w)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--game', default=os.environ.get('GAME_DIR'), help='the game install (or set GAME_DIR)')
    a = ap.parse_args()
    if not a.game:
        raise SystemExit('no game dir: pass --game or set GAME_DIR')
    with Library(a.game).open() as lib:
        if not lib:
            raise SystemExit('no POD chain under %s' % a.game)
        for script_name, mod_name in TARGETS:
            build_one(script_name, mod_name, lib)


if __name__ == '__main__':
    main()

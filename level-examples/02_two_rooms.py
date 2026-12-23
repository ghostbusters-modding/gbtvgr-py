#!/usr/bin/env python3
"""Two rooms, a lamp and a probe in each, and a raised patch of terrain -- the
rest of what compile_set understands with no library at all."""
# Copyright (C) 2026 Colin Sullivan and contributors
# SPDX-License-Identifier: GPL-2.0-only
import sys

from gbtvgr.sets import bst
from gbtvgr.level import geometry_primitives as prims
from gbtvgr.level import setfile
from gbtvgr.level.geometry_terrain import Terrain
from gbtvgr.level.scene import Document, LightNode, MeshNode, ProbeNode, SectionNode, TerrainNode

ROOMS = ((0.0, 'graveyard\\pavementwet'), (60.0, 'graveyard\\concrete01'))


def make_document():
    doc = Document('example2')
    doc.settings['level_stem'] = 'example2'
    for i, (x0, mat) in enumerate(ROOMS):
        sec = SectionNode('room%d' % i)
        sec.set_bounds((x0 - 30.0, -5.0, -30.0), (x0 + 30.0, 25.0, 30.0))
        doc.add_node(sec, doc.sections)
        shell = MeshNode('shell%d' % i)
        shell.mesh = prims.box(50.0, 20.0, 50.0, inside=True)
        shell.pos[:] = (x0, 0.0, 0.0)
        shell.props['materials'] = [mat]
        sec.add(shell)
        lamp = LightNode('lamp%d' % i)
        lamp.pos[:] = (x0, 15.0, 0.0)
        lamp.props['radius'] = 40.0
        doc.add_node(lamp, doc.lights)

        # one probe per room, at its centre -- with nothing to bake it into yet
        # (no offscreen renderer here) compile_set will only warn, not fail
        probe = ProbeNode('probe%d' % i)
        probe.pos[:] = sec.center()
        doc.add_node(probe, doc.probes)

    # Terrain lives inside the section it rises through, like any other mesh
    mound = TerrainNode('mound')
    mound.terrain = Terrain(9, 9, 5.0, (-20.0, 0.0, -20.0))
    mound.terrain.raise_(0.0, 0.0, 10.0, 1.0)
    mound.props['materials'] = ['graveyard\\pavementwet']
    doc.section_list()[0].add(mound)
    return doc


def main():
    if len(sys.argv) != 2:
        raise SystemExit('usage: 02_two_rooms.py <out.bst>')
    out = sys.argv[1]
    build = setfile.compile_set(make_document(), library=None)
    if build.errors:
        raise SystemExit('compile_set: ' + '; '.join(build.errors))
    for w in build.warnings:
        print('warning:', w)
    with open(out, 'wb') as fh:
        fh.write(build.data)
    m = bst.parse(build.data)
    print('%s: %d bytes, %d sections, %d lights, %d materials'
          % (out, len(build.data), len(m['sections']), len(m['lights']), len(m['materials'])))


if __name__ == '__main__':
    main()

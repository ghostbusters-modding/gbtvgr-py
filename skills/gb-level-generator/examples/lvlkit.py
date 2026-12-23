"""Small helpers for a level generator on gbtvgr.level: rooms, lights, enemy stock,
triggers, and a build command that writes a loadable mod folder."""
# Copyright (C) 2026 Colin Sullivan and contributors
# SPDX-License-Identifier: GPL-2.0-only
import argparse
import os
import shutil

import numpy as np

from gbtvgr.level import geometry_primitives as prims
from gbtvgr.level import pipeline
from gbtvgr.level.geometry_mesh import EditMesh
from gbtvgr.level.library import Library
from gbtvgr.level.scene import (ActorNode, Document, LightNode, MeshNode, ProbeNode, SectionNode,
                                TriggerNode)

# (class, shipped actor to clone, its level, cit for spawnCharacter, dependencies)
MINI = ('CScuttler', 'Scuttler0', 'timessquare1b', 'scuttler\\Mini.cit', [
    'data\\scuttler\\Mini.cit', 'data\\scuttler\\Mini.civh', 'skeletal\\scuttler\\mallow_mini.dfm',
    'physics\\TimesSquare\\mini_normal.phys2', 'materials\\decal_marshmallow01.mtl',
    'fx\\explosion_puff_mini.tfa', 'fx\\explosion_marshmellow_big.tfa', 'fx\\fire_mini_throw.tfa',
    'fx\\impact_proton_marshmallow.tfa', 'fx\\marshmellow_projectile.tfa',
    'fx\\marshmellow_projectile_impact.tfa', 'fx\\mini_impact.tfa', 'fx\\scuttler_fire.tfa',
    'fx\\scuttler_blackslime_suicide.tfa', 'fx\\scuttler_blackslime_suicide_charge.tfa'])
FIEND = ('CBiped', 'biped_GraveFiend1', 'cemetery2', 'Biped1\\Fiend_Grave.cit', [
    'data\\Biped1\\Fiend.civh', 'data\\Biped1\\Fiend_Grave.cit', 'skeletal\\biped1\\grave_fiend.dfm',
    'models\\arm_grave_fiend.smf', 'physics\\arm_grave_fiend.phys2', 'fx\\gravefiend_death.tfa',
    'fx\\gravefiend_melee_impact.tfa', 'fx\\gravefiend_projectile.tfa', 'fx\\gravefiend_telport.tfa',
    'fx\\impact_proton_gravefiend.tfa', 'fx\\shatter_biped01.tfa'])

MODINFO = '''version="%s"
compatibility="PC"
description="%s"

[gbhook]
id    = %s
abi   = 1
stage = boot
'''


def new_level(stem, description, hero, companions, section_lo, section_hi, hero_yaw=0.0):
    """One section holds every room: a one-leaf BSP only ever consults section 0."""
    doc = Document(stem)
    doc.settings.update(set_name=stem, level_stem=stem, description=description,
                        hero_start=list(hero), hero_yaw=hero_yaw, companions=companions)
    sec = SectionNode('main')
    sec.set_bounds(section_lo, section_hi)
    doc.add_node(sec, doc.sections)
    return doc, sec


def mesh_from_quads(quads, uv_scale=8.0):
    """quads: [(4 points, normal, material slot)]; each quad is wound to face its normal."""
    verts, faces, fmat = [], [], []
    for pts, n, slot in quads:
        p = np.array(pts, np.float64)
        if np.dot(np.cross(p[1] - p[0], p[2] - p[0]), n) < 0:
            p = p[::-1]
        base = len(verts)
        verts.extend(p)
        faces += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
        fmat += [slot, slot]
    m = EditMesh(np.array(verts, np.float32), np.array(faces, np.int32), None, np.array(fmat, np.int32))
    m.planar_uvs(uv_scale)
    return m


def _wall(quads, axis, plane, a0, a1, y0, y1, n, holes, slot):
    def pt(a, y):
        return (plane, y, a) if axis == 'x' else (a, y, plane)
    a = a0
    for h0, h1, top in sorted(holes):
        if h0 > a:
            quads.append(([pt(a, y0), pt(h0, y0), pt(h0, y1), pt(a, y1)], n, slot))
        quads.append(([pt(h0, top), pt(h1, top), pt(h1, y1), pt(h0, y1)], n, slot))
        a = h1
    if a < a1:
        quads.append(([pt(a, y0), pt(a1, y0), pt(a1, y1), pt(a, y1)], n, slot))


def room(sec, name, x0, z0, x1, z1, height, floor_mat, wall_mat, doors=None, open_sides=(), y=0.0):
    """An inward-facing box room. doors: {'n'|'s'|'e'|'w': [(from, to, top)]} along the wall."""
    doors = doors or {}
    top = y + height
    q = [([(x0, y, z0), (x1, y, z0), (x1, y, z1), (x0, y, z1)], (0, 1, 0), 0),
         ([(x0, top, z0), (x1, top, z0), (x1, top, z1), (x0, top, z1)], (0, -1, 0), 1)]
    for side, axis, plane, a0, a1, n in (('n', 'z', z1, x0, x1, (0, 0, -1)), ('s', 'z', z0, x0, x1, (0, 0, 1)),
                                         ('e', 'x', x1, z0, z1, (-1, 0, 0)), ('w', 'x', x0, z0, z1, (1, 0, 0))):
        if side not in open_sides:
            holes = [(h0, h1, y + t) for h0, h1, t in doors.get(side, [])]
            _wall(q, axis, plane, a0, a1, y, top, n, holes, 1)
    node = MeshNode(name)
    node.mesh = mesh_from_quads(q)
    node.props['materials'] = [floor_mat, wall_mat]
    sec.add(node)
    return node


def block(sec, name, x0, y0, z0, x1, y1, z1, mat, collide=True):
    """A solid box. The navmesh treats a colliding mesh as a blocker."""
    node = MeshNode(name)
    node.mesh = prims.box(x1 - x0, y1 - y0, z1 - z0)
    node.mesh.face_mat[:] = 0
    node.props.update(materials=[mat], collide=collide, walkable=False)
    node.pos[:] = (x0, y0, z0)
    sec.add(node)
    return node


def set_light(doc, name, x, y, z, radius, color=(255, 236, 200)):
    """A baked light: it shows only through the vertex colours the bake writes."""
    lamp = LightNode(name)
    lamp.pos[:] = (x, y, z)
    lamp.props.update(radius=radius, color=list(color))
    doc.add_node(lamp, doc.lights)
    return lamp


def bulb(doc, name, x, y, z, rgb, on=True, reach=48.0):
    """A CLiteBulb actor: a live light the script switches with activate(bool)."""
    a = ActorNode(name)
    a.props.update(cls='CLiteBulb', template='lite_caveLantern1', template_level='cemetery1')
    a.fields.update({'onRGB': str(rgb[0] << 16 | rgb[1] << 8 | rgb[2]), 'isOn': '1' if on else '0',
                     'lightInfo.lightSetFlag': '1', 'lightInfo.size': '%g, %g, %g' % ((reach,) * 3),
                     'lightInfo.fallOff': '%g' % (reach - 8.0)})
    a.pos[:] = (x, y, z)
    doc.add_node(a)
    return a


def probe(doc, name, x, y, z):
    """Actors take their ambient light from the nearest probe."""
    p = ProbeNode(name)
    p.pos[:] = (x, y, z)
    doc.add_node(p, doc.probes)


def spawner(doc, name, x, z, cls, y=0.0):
    """A CSpawn. It spawns nothing until the script calls spawnCharacter on it."""
    a = ActorNode(name)
    a.props.update(cls='CSpawn', template='spEmit_FirstWaveScuttlers1', template_level='cemetery2',
                   created=False)
    a.fields['enemyClassName'] = cls
    a.pos[:] = (x, y + 1.0, z)
    doc.add_node(a)
    return a


def stock(doc, kind, count, x, y, z):
    """Dormant copies that spawnCharacter recycles. Park them out of sight, one per live enemy."""
    cls, template, level, _cit, deps = kind
    for i in range(count):
        a = ActorNode('%s_stock%d' % (template, i))
        a.props.update(cls=cls, template=template, template_level=level, created=False)
        a.pos[:] = (x + 4.0 * i, y, z)
        doc.add_node(a)
    extra = doc.settings.setdefault('extra_deps', [])
    extra += [d for d in deps if d not in extra]


def state_trigger(doc, name, state, steps, once=True):
    """A trigger with no box: the generated stateThread or a checkpoint load runs its steps."""
    t = TriggerNode(name)
    t.props.update(size=[1, 1, 1], once=once, state=state, on_state=steps)
    doc.add_node(t)
    return t


def dn(code):
    return {'block': 'run_dn', 'params': {'code': code}}


def main(make_document, doc_string, mod_name, version='0.1.0'):
    """Build into --out. With --mod, also write a mod folder to copy into <game>/mods/."""
    ap = argparse.ArgumentParser(description=doc_string)
    ap.add_argument('--game', default=os.environ.get('GAME_DIR'), help='the game install (or set GAME_DIR)')
    ap.add_argument('-o', '--out', required=True, help='build tree; files/ holds sets/, world/, art/')
    ap.add_argument('--mod', help='also write a loadable mod folder here')
    a = ap.parse_args()
    if not a.game:
        raise SystemExit('no game dir: pass --game or set GAME_DIR')
    doc = make_document()
    with Library(a.game).open() as lib:
        if not lib:
            raise SystemExit('no POD chain under %s' % a.game)
        res = pipeline.build_all(doc, lib, pipeline.BuildOptions(out_dir=a.out, install=False, pod=False),
                                 log=print)
    for w in res.warnings:
        print('warning:', w)
    if not res.ok:
        raise SystemExit('build_all: ' + '; '.join(res.errors))
    if a.mod:
        shutil.copytree(res.files_dir, a.mod, dirs_exist_ok=True)
        os.makedirs(os.path.join(a.mod, 'previews'), exist_ok=True)
        with open(os.path.join(a.mod, 'previews', 'modinfo.ini'), 'w', encoding='utf-8') as fh:
            fh.write(MODINFO % (version, doc.settings['description'], doc.settings['level_stem']))
        print('mod folder:', a.mod)

"""Shared building blocks for the level-examples: rooms with doorways, slabs, pads,
lamps and the dormant enemy stock a spawner draws from."""
# Copyright (C) 2026 Colin Sullivan and contributors
# SPDX-License-Identifier: GPL-2.0-only
import argparse
import os

import numpy as np

from gbtvgr.level import geometry_primitives as prims
from gbtvgr.level import pipeline
from gbtvgr.level.geometry_mesh import EditMesh
from gbtvgr.level.library import Library
from gbtvgr.level.scene import (ActorNode, Document, LightNode, MeshNode, ProbeNode, SectionNode,
                                TriggerNode)

FLOOR = 'library\\ts_floorstones'
WALL = 'library\\lib_tunnelstone'
PAD_BASE = 'hotel\\black_metal'
PAD_TOP = 'hotel\\redcord'
BULB = 'timessquare\\street_lightbulb'
POLE = 'timessquare\\street_lightmetal'
SLAB = 'graveyard\\cobblestone'
SLAB_EDGE = 'graveyard\\concreteborders'

# (class, shipped actor to clone, its level, cit for spawnCharacter, extra dependencies)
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
CULTIST = ('CFloater', 'floater_Cultist5', 'cemetery1', 'floater\\Lobber_Cultist.cit', [
    'data\\floater\\Lobber.civh', 'data\\floater\\Lobber_Cultist.cit', 'skeletal\\floater\\cultist.dfm',
    'skeletal\\floater\\cultist.jug', 'models\\weap_cultists.smf', 'materials\\glowskull_cultist.mtl',
    'fx\\cultist_grenade.tfa', 'fx\\cultist_grenade_impact.tfa', 'fx\\cultist_runes.tfa',
    'fx\\cultist_staff.tfa', 'fx\\glow_cultist.tfa', 'fx\\projectile_cultist.tfa',
    'fx\\projectile_cultist_impact.tfa', 'fx\\skull_cultist_death.tfa', 'fx\\skullglow_cultist.tfa'])


def new_level(stem, description, hero, companions, section_lo, section_hi):
    """A Document with one section; every example keeps all its rooms in that one
    cell, so nothing needs portals to be seen through a doorway."""
    doc = Document(stem)
    doc.settings.update(set_name=stem, level_stem=stem, description=description,
                        hero_start=list(hero), companions=companions)
    sec = SectionNode('main')
    sec.set_bounds(section_lo, section_hi)
    doc.add_node(sec, doc.sections)
    return doc, sec


def _mesh(quads, mats, uv_scale=8.0):
    """quads: [(4 points, face normal, material slot)], wound to face the normal."""
    verts, faces, fmat = [], [], []
    for pts, n, slot in quads:
        p = np.array(pts, np.float64)
        if np.dot(np.cross(p[1] - p[0], p[2] - p[0]), n) < 0:
            p = p[::-1]
        base = len(verts)
        verts.extend(p)
        faces += [(base, base + 1, base + 2), (base, base + 2, base + 3)]
        fmat += [slot, slot]
    m = EditMesh(np.array(verts, np.float32), np.array(faces, np.int32), None,
                 np.array(fmat, np.int32))
    m.planar_uvs(uv_scale)
    return m


def _wall(quads, axis, plane, a0, a1, y0, y1, n, holes, slot):
    """One wall on x = plane (axis 'x') or z = plane, spanning a0..a1 along the other
    axis, with (h0, h1, top) doorways cut out of it."""
    def pt(a, y):
        return (plane, y, a) if axis == 'x' else (a, y, plane)
    cuts = sorted(holes)
    a = a0
    for h0, h1, top in cuts:
        if h0 > a:
            quads.append(([pt(a, y0), pt(h0, y0), pt(h0, y1), pt(a, y1)], n, slot))
        quads.append(([pt(h0, top), pt(h1, top), pt(h1, y1), pt(h0, y1)], n, slot))
        a = h1
    if a < a1:
        quads.append(([pt(a, y0), pt(a1, y0), pt(a1, y1), pt(a, y1)], n, slot))


def room(sec, name, x0, z0, x1, z1, height, doors=None, open_sides=(), floor=FLOOR, wall=WALL):
    """An inward-facing room on y = 0. doors: {'n'|'s'|'e'|'w': [(from, to, top)]},
    measured along the wall's own axis (x for n/s, z for e/w)."""
    doors = doors or {}
    q = [([(x0, 0, z0), (x1, 0, z0), (x1, 0, z1), (x0, 0, z1)], (0, 1, 0), 0),
         ([(x0, height, z0), (x1, height, z0), (x1, height, z1), (x0, height, z1)], (0, -1, 0), 1)]
    for side, axis, plane, a0, a1, n in (('n', 'z', z1, x0, x1, (0, 0, -1)), ('s', 'z', z0, x0, x1, (0, 0, 1)),
                                         ('e', 'x', x1, z0, z1, (-1, 0, 0)), ('w', 'x', x0, z0, z1, (1, 0, 0))):
        if side not in open_sides:
            _wall(q, axis, plane, a0, a1, 0, height, n, doors.get(side, []), 1)
    node = MeshNode(name)
    node.mesh = _mesh(q, 2)
    node.props['materials'] = [floor, wall]
    sec.add(node)
    return node


def slab(sec, name, cx, top, cz, w, d, thick=2.0, mat=SLAB, edge=SLAB_EDGE):
    """A floating platform: a solid box whose top face is at y = top."""
    node = MeshNode(name)
    node.mesh = prims.box(w, thick, d)
    node.mesh.face_mat[:] = 1
    tops = [i for i, c in enumerate(node.mesh.face_centers()) if abs(c[1] - thick) < 1e-4]
    node.mesh.face_mat[tops] = 0
    node.props['materials'] = [mat, edge]
    node.pos[:] = (cx, top - thick, cz)
    sec.add(node)
    return node


def ramp(sec, name, x0, y0, x1, y1, z0, z1, thick=1.0, mat=SLAB):
    """A walkable slope rising along x from (x0, y0) to (x1, y1), z0..z1 wide."""
    top = [(x0, y0, z0), (x1, y1, z0), (x1, y1, z1), (x0, y0, z1)]
    bot = [(x, y - thick, z) for x, y, z in top]
    up = np.cross(np.subtract(top[1], top[0]), np.subtract(top[3], top[0]))
    up = up / np.linalg.norm(up) * (1 if up[1] > 0 else -1)
    q = [(top, tuple(up), 0), (bot, (0, -1, 0), 0),
         ([top[0], top[1], bot[1], bot[0]], (0, 0, -1), 0),
         ([top[3], top[2], bot[2], bot[3]], (0, 0, 1), 0)]
    node = MeshNode(name)
    node.mesh = _mesh(q, 1)
    node.props['materials'] = [mat]
    sec.add(node)
    return node


def pad(sec, name, x, z, y=0.0, size=4.0):
    """A red floor button: draw-only, so the floor under it stays the walk surface."""
    node = MeshNode(name)
    node.mesh = prims.box(size, 0.3, size)
    node.mesh.face_mat[:] = 0
    node.props.update(materials=[PAD_TOP], collide=False, walkable=False)
    node.pos[:] = (x, y, z)
    sec.add(node)
    return node


def lamp_fixture(sec, name, x, y, z, pole=True):
    """The visible lamp: a bulb block, on a pole down to the floor when `pole`."""
    q = []
    for y0, y1, hw, slot in ((y - 0.6, y + 0.6, 0.8, 0),) + (((0.0, y - 0.6, 0.25, 1),) if pole else ()):
        c = [(x - hw, z - hw), (x + hw, z - hw), (x + hw, z + hw), (x - hw, z + hw)]
        q.append(([(a, y1, b) for a, b in c], (0, 1, 0), slot))
        q.append(([(a, y0, b) for a, b in c], (0, -1, 0), slot))
        for i in range(4):
            (a0, b0), (a1, b1) = c[i], c[(i + 1) % 4]
            n = np.cross((0, 1, 0), (a1 - a0, 0, b1 - b0))
            q.append(([(a0, y0, b0), (a1, y0, b1), (a1, y1, b1), (a0, y1, b0)], tuple(n), slot))
    node = MeshNode(name)
    node.mesh = _mesh(q, 2, uv_scale=2.0)
    node.props.update(materials=[BULB, POLE], collide=pole, walkable=False)
    sec.add(node)
    return node


def set_light(doc, name, x, y, z, radius, color=(255, 236, 200)):
    """A static set light: lights the walls (per vertex) and the actors near it."""
    lamp = LightNode(name)
    lamp.pos[:] = (x, y, z)
    lamp.props.update(radius=radius, color=list(color))
    doc.add_node(lamp, doc.lights)
    return lamp


def bulb(doc, name, x, y, z, rgb, on=True, reach=48.0):
    """A CLiteBulb actor: a live light the script can switch with activate(bool)."""
    a = ActorNode(name)
    a.props.update(cls='CLiteBulb', template='lite_caveLantern1', template_level='cemetery1')
    a.fields.update({'onRGB': str(rgb[0] << 16 | rgb[1] << 8 | rgb[2]), 'isOn': '1' if on else '0',
                     'lightInfo.lightSetFlag': '1', 'lightInfo.size': '%g, %g, %g' % ((reach,) * 3),
                     'lightInfo.fallOff': '%g' % (reach - 8.0)})
    a.pos[:] = (x, y, z)
    doc.add_node(a)
    return a


def probe(doc, name, x, y, z):
    p = ProbeNode(name)
    p.pos[:] = (x, y, z)
    doc.add_node(p, doc.probes)


def spawner(doc, name, x, z, cls, y=0.0):
    """A CSpawn the script calls spawnCharacter on; it never spawns by itself."""
    a = ActorNode(name)
    a.props.update(cls='CSpawn', template='spEmit_FirstWaveScuttlers1', template_level='cemetery2',
                   created=False)
    a.fields['enemyClassName'] = cls
    a.pos[:] = (x, y + 1.0, z)
    doc.add_node(a)
    return a


def stock(doc, kind, count, x, y, z):
    """Dormant copies spawnCharacter recycles: one per enemy alive at once. Parked out
    of sight at (x, y, z) and along +x."""
    cls, template, level, _cit, deps = kind
    for i in range(count):
        a = ActorNode('%s_stock%d' % (template, i))
        a.props.update(cls=cls, template=template, template_level=level, created=False)
        if kind is CULTIST:
            a.fields['summonCitFilename'] = 'none'
        a.pos[:] = (x + 4.0 * i, y, z)
        doc.add_node(a)
    extra = doc.settings.setdefault('extra_deps', [])
    extra += [d for d in deps if d not in extra]


def hero_only(steps):
    """Pads fire for any actor; this keeps companions from pressing them."""
    return [{'block': 'run_dn', 'params': {'code': 'if (actor != Ghostbuster0) return;'}}] + steps


def spawn(spawner_name, kind, group=''):
    return {'block': 'spawn_character',
            'params': {'spawner': spawner_name, 'cls': kind[0], 'cit': kind[3], 'group': group}}


def trigger(doc, name, x, y, z, size, on_enter, once=True):
    t = TriggerNode(name)
    t.pos[:] = (x, y, z)
    t.props.update(size=list(size), once=once, on_enter=on_enter)
    doc.add_node(t)
    return t


def main(make_document, doc_string):
    """The command line every example shares: build one level into -o's files/ tree."""
    ap = argparse.ArgumentParser(description=doc_string)
    ap.add_argument('--game', default=os.environ.get('GAME_DIR'), help='the game install (or set GAME_DIR)')
    ap.add_argument('-o', '--out', required=True, help='build tree: files/ holds sets/, world/, art/')
    a = ap.parse_args()
    if not a.game:
        raise SystemExit('no game dir: pass --game or set GAME_DIR')
    with Library(a.game).open() as lib:
        if not lib:
            raise SystemExit('no POD chain under %s' % a.game)
        res = pipeline.build_all(make_document(), lib, pipeline.BuildOptions(out_dir=a.out, install=False),
                                 log=print)
    if not res.ok:
        raise SystemExit('build_all: ' + '; '.join(res.errors))
    for w in res.warnings:
        print('warning:', w)

"""Proton pack looks: finishes, the cyclotron light layout, and the model contract.

Commands:
  finish --color #RRGGBB --name <id>   a finish material and its texture, from the shipped pack metal
  y-vent                               the cyclotron with three lights in a Y, metal kept as weap\\proton_pack
  check <file.smb> --as <kind>         the model contract: poses, tags, hide parts, metal and light materials
"""
# Copyright (C) 2026 Colin Sullivan and contributors
# SPDX-License-Identifier: GPL-2.0-only
import argparse, io, math, os, struct, sys

from . import smb, tex

PACK_MAT = 'weap\\proton_pack'
PACK_DIFF = b'weapons\\proton_equipment_diff.tga'
SHIPPED_TEX = 'art\\weapons\\proton_equipment_diff.tex'
VENT = 'models\\weapons\\weap_proton_vent.smb'
SERIES = tuple('weap\\pack_light_series0%d' % n for n in (1, 2, 3, 4))

# The hero reads these by name and the animators use fixed key frames (plan 4.1).
CONTRACT = {
    'shell':     dict(file='models\\weapons\\weap_proton_pack.smb', poses=1, tags=('gun', 'vent', 'hose', 'rail_particle'),
                      hide=('non_freeze', 'non_slime', 'non_rail'), metal=True),
    'cyclotron': dict(file=VENT, poses=45, keys=(24, 9, 6, 31), tags=('particle',), metal=True, lights=True),
    'stasis':    dict(file='models\\weapons\\weap_proton_freeze.smb', poses=37, keys=(16,)),
    'slime':     dict(file='models\\weapons\\weap_proton_slime.smb', poses=31, keys=(16,)),
    'meson':     dict(file='models\\weapons\\weap_proton_railgun.smb', poses=26, keys=(14, 6)),
}
HIDE_MAX = 4   # the hero's part table holds four of each name

# series number -> (light part, rod parts) in the shipped cyclotron. The chase runs 01, 02, 03, 04.
LIGHTS = {1: (6, (8, 9)), 2: (4, (10, 11)), 3: (3, (12, 13)), 4: (7, (14, 15))}
Y_DEG = {1: 30.0, 2: -90.0, 3: 150.0}   # arms up, stem down, clockwise from behind
Y_DROP = 4


def cstr(b):
    return b.split(b'\0')[0].decode('latin-1')


# --- finish ---------------------------------------------------------------

def parse_color(s):
    s = s.lstrip('#')
    if len(s) != 6:
        raise ValueError('colour %r is not #RRGGBB' % s)
    return tuple(int(s[i:i + 2], 16) for i in (0, 2, 4))


def finish_rgba(rgba, w, h, rgb):
    """Grey metal goes to `rgb` at its median brightness, with a soft roll-off above. Labels and paint keep their colour."""
    import numpy as np
    colour = np.array(rgb, float) / 255
    a = np.frombuffer(rgba, np.uint8).reshape(h, w, 4).astype(float) / 255
    c = a[..., :3]
    mx, mn = c.max(-1), c.min(-1)
    sat = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    lum = c @ np.array([0.299, 0.587, 0.114])
    k = np.clip((0.30 - sat) / 0.12, 0, 1)[..., None]
    x = lum / np.median(lum[k[..., 0] > 0.5])
    knee = 1 / colour.max() - 1
    f = np.where(x <= 1, x, 1 + knee * (1 - np.exp(-(x - 1) / knee)))
    tint = np.clip(f[..., None] * colour, 0, 1)
    out = c * (1 - k) + tint * k
    return (np.dstack([out, a[..., 3:]]) * 255 + 0.5).astype(np.uint8)


def finish_texture(shipped, rgb):
    """The shipped pack texture with the finish rule, same format, size and mip count."""
    from PIL import Image
    th = tex.parse_header(shipped)
    w, h, rgba = tex.decode(shipped, max_size=th['w'])
    img = Image.fromarray(finish_rgba(rgba, w, h, rgb), 'RGBA')
    payload = b''
    for lw, lh in tex.mip_dims(w, h)[:th['mipcount']]:
        b = io.BytesIO()
        img.resize((lw, lh), Image.LANCZOS).convert('RGB').save(b, 'DDS', pixel_format='DXT1')
        payload += tex.parse_dds(b.getvalue())['payload']
    hdr = tex.build_header(th['ver'], th['hash'], th['zero1'], th['fmt'], w, h, th['A'], th['mipcount'], th['C'], th['D'])
    return hdr + payload


def finish_material(shipped, tex_stem):
    """The shipped pack material with only its diffuse layer renamed to weapons\\<tex_stem>.tga."""
    from .mesh.mtb import read_material, write_material
    from .wire import R, W
    new = ('weapons\\%s.tga' % tex_stem).encode()
    r = R(shipped)
    mt = read_material(r)
    if r.o != len(shipped):
        raise ValueError('the shipped material did not read to its end')
    hit = 0
    for layer in mt['layers']:
        if layer['name'].split(b'\0')[0].lower() == PACK_DIFF:
            if len(new) + 1 > len(layer['name']):
                raise ValueError('texture name %r does not fit the %d-byte layer name' % (new, len(layer['name'])))
            layer['name'] = new + b'\0' + layer['name'][len(new) + 1:]
            hit += 1
    if hit != 1:
        raise ValueError('the shipped material has %d pack diffuse layers, expected 1' % hit)
    w = W()
    write_material(w, mt)
    return w.data()


def finish_files(lib, name, rgb, tex_stem=None):
    """engine path -> bytes for the finish material materials\\weap\\<name>.mtb and its texture."""
    tex_stem = tex_stem or name + '_diff'
    if len('weap\\' + name) >= 40:
        raise ValueError('weap\\%s has 40 or more characters: the engine corrupts such a material ref' % name)
    return {
        'materials\\weap\\%s.mtb' % name: finish_material(lib.read('materials\\%s.mtb' % PACK_MAT), tex_stem),
        'art\\weapons\\%s.tex' % tex_stem: finish_texture(lib.read(SHIPPED_TEX), rgb),
    }


# --- cyclotron geometry ---------------------------------------------------

def _quat(q):
    w, x, y, z = struct.unpack('<4f', q)
    return [[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
            [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
            [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]]


def row(m, k, i):
    """Node i in pose k: rows are absolute, never composed with the parent."""
    import numpy as np
    q, t = m['poses'][k][i]
    return np.array(_quat(q)), np.array(struct.unpack('<3f', t))


def points(p):
    import numpy as np
    st = smb.decl_stride(p['decl'])
    return np.array([struct.unpack_from('<3f', p['vdata'], i * st) for i in range(p['nverts'])])


def set_points(p, P):
    st = smb.decl_stride(p['decl'])
    v = bytearray(p['vdata'])
    for i, a in enumerate(P):
        struct.pack_into('<3f', v, i * st, *a)
    p['vdata'] = bytes(v)
    p['bbox'] = struct.pack('<6f', *P.min(0), *P.max(0))


def world(m, k, i):
    Rm, t = row(m, k, i)
    return points(m['parts'][i]) @ Rm.T + t


def header_bbox(m):
    import numpy as np
    allp = np.vstack([world(m, 0, i) for i in range(len(m['parts'])) if m['parts'][i]['nverts']])
    return struct.pack('<6f', *allp.min(0), *allp.max(0))


def move_light(m, series, d):
    """Moves a light and its rods by the pose-0 offset d. The offset goes in the part frame, so the overheat spin carries it."""
    import numpy as np
    lp, rods = LIGHTS[series]
    for i in (lp, *rods):
        R0 = row(m, 0, i)[0]
        set_points(m['parts'][i], points(m['parts'][i]) + R0.T @ np.asarray(d, float))


def collapse_light(m, series):
    """Folds a light and its rods to one point: the node stays, so pose rows and the material list keep their layout."""
    import numpy as np
    lp, rods = LIGHTS[series]
    for i in (lp, *rods):
        set_points(m['parts'][i], np.zeros((m['parts'][i]['nverts'], 3)))


def disc(m):
    """The disc centre (x, y) and the mean light radius in pose 0."""
    import numpy as np
    c = row(m, 0, LIGHTS[1][0])[1][:2]   # the light rows sit on the disc centre
    cen = {n: world(m, 0, lp)[:, :2].mean(0) for n, (lp, _) in LIGHTS.items()}
    return c, float(np.mean([np.linalg.norm(v - c) for v in cen.values()])), cen


def y_vent(m):
    """Three lights at Y_DEG round the disc centre, light Y_DROP folded away. Returns the moves per series."""
    import numpy as np
    c, r, cen = disc(m)
    moves = {}
    for n, deg in Y_DEG.items():
        a = math.radians(deg)
        moves[n] = np.array([*(c + r * np.array([math.cos(a), math.sin(a)]) - cen[n]), 0.0])
        move_light(m, n, moves[n])
    collapse_light(m, Y_DROP)
    m['bbox'] = header_bbox(m)
    return moves


def finish_model(m):
    """Builds the model with the header pad the data now needs, and proves it reads back."""
    m['hdrpad'] = b''
    probe = smb.build(m)
    datalen = sum(len(p['vdata']) + len(p['idata']) + sum(len(x) for x in p['mdata']) for p in m['parts'])
    m['hdrpad'] = b'\0' * ((-(len(probe) - datalen)) % 16)
    out = smb.build(m)
    if smb.build(smb.parse(out)) != out:
        raise ValueError('the model does not round-trip')
    return out


# --- contract -------------------------------------------------------------

def check(m, kind):
    """The problems that make the game refuse or misdraw the model in this slot. Empty when it fits."""
    c = CONTRACT[kind]
    bad = []
    if m['nposes'] != c['poses']:
        bad.append('%d poses, the slot needs %d' % (m['nposes'], c['poses']))
    for k in c.get('keys', ()):
        if k >= m['nposes']:
            bad.append('no pose %d, a key frame of the animator' % k)
    tags = {cstr(a).lower() for a in m['auxnames']}
    for t in c.get('tags', ()):
        if t not in tags:
            bad.append('no tag %s' % t)
    names = [cstr(p['name']).lower() for p in m['parts']]
    for h in c.get('hide', ()):
        if names.count(h) > HIDE_MAX:
            bad.append('%d parts named %s, the hero holds %d' % (names.count(h), h, HIDE_MAX))
    refs = [cstr(e['ref']).lower() for e in m['materials']]
    if c.get('metal') and PACK_MAT not in refs:
        bad.append('no material %s: a finish cannot reach this model' % PACK_MAT)
    if c.get('lights'):
        lit = {refs[p['mat_idx']] for p in m['parts'] if p['nverts'] and p['mat_idx'] < len(refs)}
        if not lit & set(SERIES):
            bad.append('no part drawn with %s..04: the engine drives only those four lights' % SERIES[0])
        for r in refs:
            if 'pack_light' in r and r not in SERIES:
                bad.append('light material %s is not one of the four timing channels' % r)
    return bad


def lights_used(m):
    """The series materials that a part with vertices still draws."""
    refs = [cstr(e['ref']).lower() for e in m['materials']]
    out = set()
    for p in m['parts']:
        if p['mat_idx'] < len(refs) and refs[p['mat_idx']] in SERIES and points(p).any():
            out.add(refs[p['mat_idx']])
    return sorted(out)


# --- commands -------------------------------------------------------------

def _library(game):
    from .level.library import Library, default_game_dir
    return Library(game or default_game_dir()).open()


def _write(out, files):
    for name, data in files.items():
        p = os.path.join(out, *name.split('\\'))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with open(p, 'wb') as fh:
            fh.write(data)
        print('%8d  %s' % (len(data), name))


def cmd_finish(a):
    lib = _library(a.game)
    _write(a.out, finish_files(lib, a.name, parse_color(a.color), a.tex_name))
    print('finish = "weap\\\\%s"' % a.name)


def cmd_y_vent(a):
    lib = _library(a.game)
    m = smb.parse(lib.read(VENT))
    moves = y_vent(m)
    _write(a.out, {VENT: finish_model(m)})
    print('moved', {n: [round(float(x), 4) for x in d] for n, d in moves.items()}, 'folded series0%d' % Y_DROP)


def cmd_check(a):
    with open(a.infile, 'rb') as fh:
        m = smb.parse(fh.read())
    bad = check(m, a.kind)
    for b in bad:
        print('FAIL %s' % b)
    if a.kind == 'cyclotron':
        print('lights drawn: %s' % ', '.join(lights_used(m)))
    print('fits the %s slot' % a.kind if not bad else '%d problem(s)' % len(bad))
    return 1 if bad else 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    p = sub.add_parser('finish', help='a finish material and texture')
    p.add_argument('--color', required=True, help='#RRGGBB the median metal lands on')
    p.add_argument('--name', required=True, help='material stem: the finish is weap\\<name>')
    p.add_argument('--tex-name', help='texture stem under art\\weapons (default <name>_diff)')
    p.add_argument('-o', '--out', default='.', help='mod folder to write into')
    p.add_argument('--game', help='game directory (default: found)')
    p.set_defaults(fn=cmd_finish)
    p = sub.add_parser('y-vent', help='the cyclotron with three lights in a Y')
    p.add_argument('-o', '--out', default='.')
    p.add_argument('--game')
    p.set_defaults(fn=cmd_y_vent)
    p = sub.add_parser('check', help='the model contract of one gear slot')
    p.add_argument('infile')
    p.add_argument('--as', dest='kind', required=True, choices=sorted(CONTRACT))
    p.set_defaults(fn=cmd_check)
    a = ap.parse_args()
    return a.fn(a) or 0


if __name__ == '__main__':
    sys.exit(main())

"""glTF 2.0 binary (.glb) writer: the JSON and BIN chunks by hand, no dependencies."""
# Copyright (C) 2026 Colin Sullivan and contributors
# SPDX-License-Identifier: GPL-2.0-only
import json
import struct

FLOAT, U8, U16, U32 = 5126, 5121, 5123, 5125
ARRAY, ELEMENTS = 34962, 34963
WIDTH = {'SCALAR': 1, 'VEC2': 2, 'VEC3': 3, 'VEC4': 4, 'MAT4': 16}
CODE = {FLOAT: 'f', U8: 'B', U16: 'H', U32: 'I'}


class Doc:
    def __init__(self, generator):
        self.j = {'asset': {'version': '2.0', 'generator': generator}, 'scene': 0,
                  'scenes': [{'nodes': []}], 'nodes': [], 'buffers': [], 'bufferViews': [],
                  'accessors': []}
        self.chunks, self.size = [], 0

    def add(self, key, obj):
        self.j.setdefault(key, []).append(obj)
        return len(self.j[key]) - 1

    def view(self, data, target=None):
        pad = -self.size % 4
        self.chunks.append(b'\0' * pad)
        self.size += pad
        v = {'buffer': 0, 'byteOffset': self.size, 'byteLength': len(data)}
        if target:
            v['target'] = target
        self.chunks.append(data)
        self.size += len(data)
        return self.add('bufferViews', v)

    def accessor(self, rows, kind, ctype, target=None, minmax=False, normalized=False):
        """rows: a list of tuples (or of numbers for SCALAR)."""
        n = WIDTH[kind]
        flat = [x for r in rows for x in r] if n > 1 else list(rows)
        acc = {'bufferView': self.view(struct.pack('<%d%s' % (len(flat), CODE[ctype]), *flat), target),
               'componentType': ctype, 'count': len(rows), 'type': kind}
        if normalized:
            acc['normalized'] = True
        if minmax and rows:
            cols = list(zip(*rows)) if n > 1 else [rows]
            acc['min'] = [min(c) for c in cols]
            acc['max'] = [max(c) for c in cols]
        return self.add('accessors', acc)

    def glb(self):
        data = b''.join(self.chunks)
        data += b'\0' * (-len(data) % 4)
        self.j['buffers'] = [{'byteLength': len(data)}]
        js = json.dumps(self.j, separators=(',', ':')).encode('utf-8')
        js += b' ' * (-len(js) % 4)
        total = 12 + 8 + len(js) + 8 + len(data)
        return (struct.pack('<4sII', b'glTF', 2, total) + struct.pack('<II', len(js), 0x4E4F534A) + js
                + struct.pack('<II', len(data), 0x004E4942) + data)


def quat_from_matrix(m):
    """Column-vector 3x3 rotation (rows of tuples) -> glTF (x, y, z, w)."""
    (a, b, c), (d, e, f), (g, h, i) = m
    t = a + e + i
    if t > 0:
        s = (t + 1.0) ** 0.5 * 2
        q = ((h - f) / s, (c - g) / s, (d - b) / s, s / 4)
    elif a > e and a > i:
        s = (1.0 + a - e - i) ** 0.5 * 2
        q = (s / 4, (b + d) / s, (c + g) / s, (h - f) / s)
    elif e > i:
        s = (1.0 + e - a - i) ** 0.5 * 2
        q = ((b + d) / s, s / 4, (f + h) / s, (c - g) / s)
    else:
        s = (1.0 + i - a - e) ** 0.5 * 2
        q = ((c + g) / s, (f + h) / s, s / 4, (d - b) / s)
    n = sum(x * x for x in q) ** 0.5
    return [x / n for x in q]


def _diffuse_png(entry, art):
    """A model material entry -> its diffuse layer as PNG bytes, or None."""
    import io
    from .. import tex
    from ..sets.materials import material_layers, tex_path, DIFFUSE_LAYER
    from ..wire import R
    from .mtb import read_material
    mat = entry['embedded']
    if mat is None:
        blob = art.read('materials\\' + entry['ref'].decode('latin1').replace('/', '\\') + '.mtb')
        if blob is None:
            return None
        mat = read_material(R(blob))
    layers = material_layers(mat)
    if not layers:
        return None
    blob = art.read(tex_path(next((n for t, n in layers if t == DIFFUSE_LAYER), layers[0][1])))
    if blob is None:
        return None
    out = io.BytesIO()
    out.name = 'diffuse.png'   # Pillow takes the format from the name
    try:
        tex.to_png(blob, out)
    except (ValueError, struct.error, tex.TexError):
        return None
    return out.getvalue()


def add_materials(g, materials, art=None):
    """One glTF material per model material entry, textured when `art` can resolve it."""
    for i, e in enumerate(materials):
        name = e['ref'].decode('latin1') if e['embedded'] is None else 'embedded%d' % i
        mat = {'name': name, 'pbrMetallicRoughness': {'metallicFactor': 0.0, 'roughnessFactor': 1.0}}
        png = _diffuse_png(e, art) if art else None
        if png:
            img = g.add('images', {'bufferView': g.view(png), 'mimeType': 'image/png', 'name': name})
            mat['pbrMetallicRoughness']['baseColorTexture'] = {'index': g.add('textures', {'source': img})}
        g.add('materials', mat)

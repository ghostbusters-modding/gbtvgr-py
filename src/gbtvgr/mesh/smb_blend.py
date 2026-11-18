"""Animated .smb in Blender: every pose comes in as one frame, and export writes one pose row per frame.

Pose rows are absolute, so nodes come in unparented. Coordinates stay in game units with no axis change.
"""
# Copyright (C) 2026 Colin Sullivan and contributors
# SPDX-License-Identifier: GPL-2.0-only
import struct

from .. import smb

bl_info = {"name": "GB: animated model (.smb)", "blender": (3, 2, 0), "category": "Import-Export",
           "description": "Ghostbusters TVG Remastered gear models with all poses, for example the cyclotron"}

PROP_SRC, PROP_NODE = "gb_smb_source", "gb_node"


# --- the codec half, no bpy ----------------------------------------------

def node_names(m):
    """One name per pose-row node: the parts, then the collisions, then the tags."""
    parts = [smb.nm(p['name']) or 'part%d' % i for i, p in enumerate(m['parts'])]
    colls = ['collision%d' % i for i in range(len(m['collisions']))]
    tags = [smb.nm(a) or 'tag%d' % i for i, a in enumerate(m['auxnames'])]
    return parts + colls + tags


def unpack_poses(m):
    """[pose][node] -> (w, x, y, z), (x, y, z) as Python floats. A model with no pose block has none."""
    return [[(struct.unpack('<4f', q), struct.unpack('<3f', t)) for q, t in rows] for rows in (m['poses'] or [])]


def part_points(p):
    st = smb.decl_stride(p['decl'])
    return [struct.unpack_from('<3f', p['vdata'], i * st) for i in range(p['nverts'])]


def triangles(p):
    idx = struct.unpack('<%dH' % (p['nprims'] * 3), p['idata'])
    return [idx[i:i + 3] for i in range(0, len(idx), 3)]


def _f32(v):
    return struct.unpack('<%df' % len(v), struct.pack('<%df' % len(v), *v))


def _bbox(pts):
    return struct.pack('<6f', *(min(p[a] for p in pts) for a in range(3)), *(max(p[a] for p in pts) for a in range(3)))


def rebuild(src, poses, points):
    """The source model with these poses and part points. Untouched data keeps its bytes.
    points: part index -> [(x, y, z)], same vertex count as the source."""
    m = dict(src)
    m['parts'] = [dict(p) for p in src['parts']]
    n = len(m['parts']) + len(m['collisions']) + len(m['auxnames'])
    if not poses or any(len(f) != n for f in poses):
        raise ValueError('each frame needs %d nodes' % n)
    if src['poses'] is None:
        raise ValueError('the source has no pose block: a static model is not an animated export')
    old = unpack_poses(src)
    # Blender can turn a 0.0 into -0.0. A row equal in value keeps the source bytes.
    rows = [[src['poses'][k][i] if k < len(old) and old[k][i] == (_f32(q), _f32(t)) else (struct.pack('<4f', *q), struct.pack('<3f', *t))
             for i, (q, t) in enumerate(f)] for k, f in enumerate(poses)]
    moved = False
    for i, pts in points.items():
        p = m['parts'][i]
        if len(pts) != p['nverts']:
            raise ValueError('part %s has %d vertices, the source %d: change shapes, not topology' % (smb.nm(p['name']), len(pts), p['nverts']))
        pts = [_f32(v) for v in pts]
        if pts == part_points(p):
            continue
        st = smb.decl_stride(p['decl'])
        v = bytearray(p['vdata'])
        for k, a in enumerate(pts):
            struct.pack_into('<3f', v, k * st, *a)
        p['vdata'], p['bbox'] = bytes(v), _bbox(pts)
        moved = True
    m['poses'], m['nposes'] = rows, len(rows)
    if moved or rows[0] != (src['poses'] or [None])[0]:
        m['bbox'] = header_bbox(m)
    return m


def header_bbox(m):
    """The pose-0 union of every part with vertices, rows absolute."""
    from ..pack import _quat
    out = []
    for i, p in enumerate(m['parts']):
        if not p['nverts']:
            continue
        q, t = m['poses'][0][i]
        R, t = _quat(q), struct.unpack('<3f', t)
        out += [tuple(sum(R[r][c] * v[c] for c in range(3)) + t[r] for r in range(3)) for v in part_points(p)]
    return _bbox([_f32(v) for v in out])


def write(m):
    """Bytes of the model, the header pad set for the data it now holds."""
    m['hdrpad'] = b''
    probe = smb.build(m)
    datalen = sum(len(p['vdata']) + len(p['idata']) + sum(len(x) for x in p['mdata']) for p in m['parts'])
    m['hdrpad'] = b'\0' * ((-(len(probe) - datalen)) % 16)
    return smb.build(m)


# --- the Blender half ------------------------------------------------------

def _fcurves(ob):
    """The object's F-curves on the legacy and the layered action alike."""
    act = ob.animation_data.action if ob.animation_data else None
    if act is None:
        return []
    if getattr(act, 'layers', None):
        return [fc for layer in act.layers for strip in layer.strips for bag in strip.channelbags for fc in bag.fcurves]
    return list(getattr(act, 'fcurves', []))


def import_smb(path):
    """One object per node, keyed on frames 0..nposes-1 with constant steps. Returns the objects."""
    import bpy
    with open(path, 'rb') as fh:
        m = smb.parse(fh.read())
    poses = unpack_poses(m)
    if not poses:
        raise ValueError('%s has no pose block' % path)
    sc = bpy.context.scene
    col = bpy.data.collections.new(path.replace('\\', '/').rsplit('/', 1)[-1])
    sc.collection.children.link(col)
    objs = []
    for i, name in enumerate(node_names(m)):
        if i < len(m['parts']):
            p = m['parts'][i]
            me = bpy.data.meshes.new(name)
            me.from_pydata(part_points(p), [], triangles(p))
            ob = bpy.data.objects.new(name, me)
        else:
            ob = bpy.data.objects.new(name, None)
            ob.empty_display_size = 0.05
        ob[PROP_NODE] = i
        ob.rotation_mode = 'QUATERNION'
        col.objects.link(ob)
        for k, f in enumerate(poses):
            ob.rotation_quaternion, ob.location = f[i][0], f[i][1]
            ob.keyframe_insert('rotation_quaternion', frame=k)
            ob.keyframe_insert('location', frame=k)
        for fc in _fcurves(ob):
            for kp in fc.keyframe_points:
                kp.interpolation = 'CONSTANT'
        objs.append(ob)
    col[PROP_SRC] = path
    sc.frame_start, sc.frame_end = 0, len(poses) - 1
    sc.frame_set(0)
    return objs


def export_smb(col, path, kind=None):
    """One pose row per scene frame, read from the objects of `col`. kind: a pack.CONTRACT slot to check first."""
    import bpy
    with open(col[PROP_SRC], 'rb') as fh:
        src = smb.parse(fh.read())
    by = {ob[PROP_NODE]: ob for ob in col.objects if PROP_NODE in ob}
    n = len(src['parts']) + len(src['collisions']) + len(src['auxnames'])
    missing = [i for i in range(n) if i not in by]
    if missing:
        raise ValueError('nodes %s are missing from the collection' % missing)
    sc = bpy.context.scene
    keep = sc.frame_current
    poses = []
    for f in range(sc.frame_start, sc.frame_end + 1):
        sc.frame_set(f)
        poses.append([(tuple(by[i].rotation_quaternion), tuple(by[i].location)) for i in range(n)])
    sc.frame_set(keep)
    points = {i: [tuple(v.co) for v in by[i].data.vertices] for i in range(len(src['parts']))}
    m = rebuild(src, poses, points)
    if kind:
        from ..pack import check
        bad = check(m, kind)
        if bad:
            raise ValueError('does not fit the %s slot: %s' % (kind, '; '.join(bad)))
    data = write(m)
    with open(path, 'wb') as fh:
        fh.write(data)
    return data


def _operators():
    import bpy
    from bpy_extras.io_utils import ExportHelper, ImportHelper

    class ImportAnimSmb(bpy.types.Operator, ImportHelper):
        bl_idname, bl_label, filename_ext = "import_scene.gb_anim_smb", "GB: Animated Model (.smb)", ".smb"
        filter_glob: bpy.props.StringProperty(default="*.smb", options={'HIDDEN'})

        def execute(self, context):
            import_smb(self.filepath)
            return {'FINISHED'}

    class ExportAnimSmb(bpy.types.Operator, ExportHelper):
        bl_idname, bl_label, filename_ext = "export_scene.gb_anim_smb", "GB: Animated Model (.smb)", ".smb"
        kind: bpy.props.EnumProperty(name="Check as", items=[("", "No check", "")] + [(k, k, "") for k in ("shell", "cyclotron", "stasis", "slime", "meson")])

        def execute(self, context):
            col = context.collection if PROP_SRC in context.collection else None
            if col is None:
                self.report({'ERROR'}, "Select the collection that Import made")
                return {'CANCELLED'}
            try:
                export_smb(col, self.filepath, self.kind or None)
            except ValueError as e:
                self.report({'ERROR'}, str(e))
                return {'CANCELLED'}
            return {'FINISHED'}

    return ImportAnimSmb, ExportAnimSmb


_menus = []


def register():
    import bpy
    imp, exp = _operators()
    for c in (imp, exp):
        bpy.utils.register_class(c)
    _menus[:] = [(bpy.types.TOPBAR_MT_file_import, lambda s, c: s.layout.operator(imp.bl_idname, text=imp.bl_label)),
                 (bpy.types.TOPBAR_MT_file_export, lambda s, c: s.layout.operator(exp.bl_idname, text=exp.bl_label))]
    for menu, fn in _menus:
        menu.append(fn)
    _menus.append((imp, exp))


def unregister():
    import bpy
    classes = _menus.pop() if _menus else ()
    for menu, fn in _menus:
        menu.remove(fn)
    _menus.clear()
    for c in classes:
        bpy.utils.unregister_class(c)

"""Re-pose a skinned source onto a target rig: each source bone is moved onto the target's
joint, turned to the target's bone direction and stretched to its length (RIGID bones are not)."""
# Copyright (C) 2026 Colin Sullivan and contributors
# SPDX-License-Identifier: GPL-2.0-only
import struct

import numpy as np

from ..mesh import bfm
from .rigs import AIM, HUMAN, RIGID

COMMON = set(HUMAN)


def rot_between(a, b):
    a = a / np.linalg.norm(a); b = b / np.linalg.norm(b)
    v = np.cross(a, b); c = float(a @ b)
    if np.linalg.norm(v) < 1e-9:
        return np.eye(3) if c > 0 else -np.eye(3)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + vx + vx @ vx * (1 / (1 + c))


class Rig:
    """A shipped mesh and its skeleton, with bind-pose joint positions from block A."""
    def __init__(self, bfm_bytes, skb_bytes):
        self.m = bfm.parse(bfm_bytes)
        self.bones = bfm.read_skb_bones(skb_bytes)
        self.index = {b['name']: i for i, b in enumerate(self.bones)}
        A = np.frombuffer(self.m['bone_a'], '<f4').reshape(-1, 3).astype(float)
        self.joints = np.zeros_like(A)
        for i, b in enumerate(self.bones):
            self.joints[i] = A[i] + (self.joints[b['parent']] if b['parent'] >= 0 else 0)


def frame(skel, prims):
    """The source's game-space basis and floor height."""
    if 'basis' in skel:   # a game body is already in game space
        return skel['basis'], skel['floor']
    J = skel['bind'][:, :3, 3]; ix = {n: i for i, n in enumerate(skel['names'])}
    left = J[ix['bone_L_upperarm']] - J[ix['bone_R_upperarm']]; left /= np.linalg.norm(left)
    up = J[ix['bone_head']] - J[ix['bone_hips']]; up -= left * (up @ left); up /= np.linalg.norm(up)
    Bm = np.array([-left, up, np.cross(left, up)])       # game +x is the character's right
    return Bm, (np.vstack([p['pos'] for p in prims]) @ Bm.T)[:, 1].min()


def refit(skel, prims, rig, height):
    """Give the rig the source's bone lengths at this height. Kept meshes and tags follow their bones."""
    names = skel['names']; ix = {n: i for i, n in enumerate(names)}
    Bm, floor = frame(skel, prims)
    top = (np.vstack([p['pos'] for p in prims]) @ Bm.T)[:, 1].max()
    S = (skel['bind'][:, :3, 3] @ Bm.T - [0, floor, 0]) * (height / (top - floor))
    m, bones = rig.m, rig.bones; n = len(bones)
    A = np.frombuffer(m['bone_a'], '<f4').reshape(-1, 3).astype(float)
    both = [i for i, b in enumerate(bones) if b['name'] in COMMON and b['name'] in ix]
    pack = {i for i in range(n) if _under(bones, i, rig.index.get('bone_pack', -2))}
    r = np.full(n, np.nan)
    hips = rig.index['bone_hips']; root = hips
    while bones[root]['parent'] >= 0: root = bones[root]['parent']
    r[[root, hips]] = S[ix['bone_hips']][1] / rig.joints[hips][1]
    for i in both:
        path, pa = [i], bones[i]['parent']
        while pa not in both and pa != root:
            path.append(pa); pa = bones[pa]['parent']
        L = np.linalg.norm(A[path].sum(0))
        if i != hips and L > 1e-4:   # the root sits on the hips, so they stand in for it
            far = S[ix[bones[pa]['name'] if pa != root else 'bone_hips']]
            r[path] = np.clip(np.linalg.norm(S[ix[bones[i]['name']]] - far) / L, 0.6, 1.4)
    for i, b in enumerate(bones):   # the pack keeps its own size; other helpers take their parent's scale
        if i in pack: r[i] = 1.0
        elif np.isnan(r[i]): r[i] = r[b['parent']] if b['parent'] >= 0 else 1.0
    A2 = A * r[:, None]; J2 = np.zeros_like(A2)
    for i, b in enumerate(bones):
        J2[i] = A2[i] + (J2[b['parent']] if b['parent'] >= 0 else 0)
    for p in m['packets'][0]:
        v = bfm.decode_vertices(p); pal = np.array(m['lists'][p['list']])
        P = np.array(v['pos']); jj = pal[np.array(v['bones'])]; w = np.array(v['weights'])
        P2 = (w[..., None] * (J2[jj] + r[jj][..., None] * (P[:, None] - rig.joints[jj]))).sum(1)
        v['pos'] = [tuple(map(float, q)) for q in P2]
        p['vdata'] = bfm.encode_vertices(p['decl'], v, bfm.stride(p))
    for t in m['tags']:
        x = list(struct.unpack('<16f', t['xform'])); x[12:15] = [c * r[t['bone']] for c in x[12:15]]
        t['xform'] = struct.pack('<16f', *x)
    m['bone_a'] = A2.astype('<f4').tobytes(); rig.joints = J2
    return {k: round(float(r[rig.index[k]]), 3) for k in ('bone_hips', 'bone_L_thigh', 'bone_L_calf', 'bone_spine2',
                                                          'bone_L_upperarm', 'bone_L_forearm', 'bone_head_top')}


def _under(bones, i, root):
    while i >= 0:
        if i == root: return True
        i = bones[i]['parent']
    return False


def fit(skel, prims, rig, size=1.0):
    """Source skeleton in common bone names -> (X, basis, per-joint affine, per-joint rotation, scale)."""
    names = skel['names']; J = skel['bind'][:, :3, 3]; ix = {n: i for i, n in enumerate(names)}
    GW, gidx = rig.joints, rig.index
    Bm, floor = frame(skel, prims)
    Jg = J @ Bm.T
    # size < 1 slims the model around the target's joints: the joints themselves cannot move
    s = size * (GW[gidx['bone_head']][1] - 0.0) / (Jg[ix['bone_head']][1] - floor)
    t = np.array([GW[gidx['bone_hips']][0] - s * Jg[ix['bone_hips']][0], -s * floor,
                  GW[gidx['bone_hips']][2] - s * Jg[ix['bone_hips']][2]])
    X = lambda p: s * (p @ Bm.T) + t
    MJ = X(J)
    kids = {}
    for i, p in enumerate(skel['parent']):
        kids.setdefault(p, []).append(i)
    M = [np.eye(4) for _ in names]; Rj = [np.eye(3) for _ in names]
    for n, i in ix.items():
        if n not in gidx: continue
        if n not in COMMON and skel['parent'][i] >= 0:
            # face, cloth and helper bones ride their parent: fitting them to another face warps this one
            M[i] = M[skel['parent'][i]]; Rj[i] = Rj[skel['parent'][i]]
            continue
        gb = GW[gidx[n]]
        if n in RIGID:
            gb = M[skel['parent'][i]][:3, :3] @ MJ[i] + M[skel['parent'][i]][:3, 3]
        aim = AIM.get(n, 'x')
        if aim == 'x':
            ch = [c for c in kids.get(i, []) if names[c] in gidx]
            aim = names[ch[0]] if len(ch) == 1 else None
        R3 = np.eye(3); S3 = np.eye(3)
        if aim:
            a = MJ[ix[aim]] - MJ[i]; b = GW[gidx[aim]] - gb
            R3 = rot_between(a, b)
            ah = a / np.linalg.norm(a)
            if n not in RIGID:
                S3 = np.eye(3) + (np.linalg.norm(b) / np.linalg.norm(a) - 1) * np.outer(ah, ah)
        L = np.eye(4); L[:3, :3] = R3 @ S3; L[:3, 3] = gb - R3 @ S3 @ MJ[i]
        M[i] = L; Rj[i] = R3
    return X, Bm, M, Rj, s


def pose(skel, prims, rig, size=1.0):
    """Every primitive re-posed into the rig's bind pose, with weights as rig bone indices."""
    X, Bm, M, Rj, s = fit(skel, prims, rig, size)
    names = skel['names']; out = []
    for pr in prims:
        P = X(pr['pos']); N = pr['nrm'] @ Bm.T
        P2 = np.zeros_like(P); N2 = np.zeros_like(N)
        for k in range(4):
            w = pr['weights'][:, k:k+1]; jj = pr['joints'][:, k]
            Ms = np.array([M[j] for j in jj]); Rs = np.array([Rj[j] for j in jj])
            P2 += w * (np.einsum('nij,nj->ni', Ms[:, :3, :3], P) + Ms[:, :3, 3])
            N2 += w * np.einsum('nij,nj->ni', Rs, N)
        N2 /= np.linalg.norm(N2, axis=1, keepdims=True)
        extra = {}
        for k in ('tan', 'bin'):
            if k in pr:
                T = pr[k] @ Bm.T; T2 = np.zeros_like(T)
                for c in range(4):
                    T2 += pr['weights'][:, c:c+1] * np.einsum('nij,nj->ni', np.array([Rj[j] for j in pr['joints'][:, c]]), T)
                extra[k] = T2 / np.maximum(np.linalg.norm(T2, axis=1, keepdims=True), 1e-12)
        gbj = np.vectorize(lambda j: rig.index.get(names[j], -1))(pr['joints'])
        if (gbj[pr['weights'] > 0] < 0).any():
            bad = sorted({names[j] for j in pr['joints'][pr['weights'] > 0] if names[j] not in rig.index})
            raise ValueError('%s: weights on bones the rig lacks: %s' % (pr['mat'], ', '.join(bad)))
        out.append(dict(pr, P=P2, N=N2, gbj=gbj, **extra))
    return out, s

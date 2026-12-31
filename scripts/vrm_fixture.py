#!/usr/bin/env python3
"""Synthetic VRM0 / VRM1 humanoids for the `--vrm` gates.

Boxes and strips on a parametric skeleton: original data, no user-owned or
third-party model. `build(version, seed)` is deterministic; seed 0 is the pair
committed under tests/goldens/. The files deliberately use
what the reader has to handle: both humanoid layouts (VRM0 faces -Z and names
its thumbs differently), `matrix` nodes, rotated rest joints, slightly scaled
accessories, interleaved and sparse accessors, normalized weights, 16 and 32 bit
indices, two skins, blink morphs, skirt chains and VRMC_node_constraint twists.

    python scripts/vrm_fixture.py OUT_DIR [SEED]    # needs numpy + scipy
"""
import json
import struct
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R

FINGERS = "Index Middle Ring Little Thumb".split()


def skeleton(version, r):
    """[(name, humanoid bone or None, parent row, world position)], x = subject's left, +z forward."""
    j = lambda s: r.uniform(-s, s)
    size, leg, arm = 1 + j(0.25), 1 + j(0.15), 1 + j(0.15)
    drop = r.uniform(0, 0.6)  # T-pose to A-pose
    rows = []

    def add(name, bone, parent, pos):
        rows.append((name, bone, parent, np.array(pos, float) * size))
        return len(rows) - 1

    root = add("Root", None, -1, [0, 0, 0])
    hip_y = 0.95 * leg
    hips = add("Hips", "hips", root, [0, hip_y, j(0.02)])
    spine = add("Spine", "spine", hips, [0, hip_y + 0.09, 0.01])
    chest = add("Chest", "chest", spine, [0, hip_y + 0.21, 0.0])
    upper = add("UpperChest", "upperChest", chest, [0, hip_y + 0.31, -0.01]) if r.random() < 0.7 or version == 1 else chest
    neck = add("Neck", "neck", upper, [0, hip_y + 0.47, -0.02])
    head = add("Head", "head", neck, [0, hip_y + 0.56, 0.0])
    add("Hat", None, head, [0, hip_y + 0.75, 0.0])
    for s, side in ((1, "left"), (-1, "right")):
        y = hip_y + 0.42
        out = lambda d: [s * (0.11 + d * np.cos(drop)), y - d * np.sin(drop), -0.02]
        k = add(side + "_shoulder", side + "Shoulder", upper, [s * 0.03, y - 0.01, -0.02])
        k = ua = add(side + "_upper_arm", side + "UpperArm", k, out(0))
        k = add(side + "_lower_arm", side + "LowerArm", k, np.add(out(0.25 * arm), [0, 0, -0.004]))
        hand = add(side + "_hand", side + "Hand", k, out(0.48 * arm))
        add(side + "_twist", None, ua, out(0.12 * arm))
        for f, finger in enumerate(FINGERS):
            k = hand
            parts = "Proximal Intermediate Distal".split()
            if finger == "Thumb":
                parts = ["Metacarpal", "Proximal", "Distal"] if version == 1 else parts
            if finger == "Ring" and r.random() < 0.3:
                parts = parts[:1]
            for n, part in enumerate(parts):
                if finger == "Thumb":
                    pos = np.add(out(0.48 * arm + 0.02 + 0.025 * n), [0, -0.01, 0.03 + 0.02 * n])
                else:
                    pos = np.add(out(0.48 * arm + 0.085 + 0.028 * n), [0, 0, 0.03 - 0.02 * f])
                k = add(f"{side}_{finger}{n}", side + finger + part, k, pos)
        x = s * 0.085
        k = add(side + "_upper_leg", side + "UpperLeg", hips, [x, hip_y - 0.05, 0.0])
        k = add(side + "_lower_leg", side + "LowerLeg", k, [x * 1.02, hip_y * 0.52, 0.012])
        k = add(side + "_foot", side + "Foot", k, [x * 1.05, 0.085, -0.015])
        add(side + "_toes", side + "Toes", k, [x * 1.08, 0.025, 0.1])
    count = r.integers(5, 10)
    for i in range(count):
        a = 2 * np.pi * i / count + 0.1
        x, z = np.sin(a), np.cos(a)
        k = add(f"skirt_{i}_0", None, hips, [0.12 * x, hip_y - 0.03, 0.11 * z])
        k = add(f"skirt_{i}_1", None, k, [0.18 * x, hip_y - 0.2, 0.17 * z])
        add(f"skirt_{i}_2", None, k, [0.24 * x, hip_y - 0.38, 0.23 * z])
    return rows, size


class Buffer:
    def __init__(self):
        self.blob, self.views, self.accessors = bytearray(), [], []

    def view(self, data, stride=None):
        while len(self.blob) % 4:
            self.blob.append(0)
        self.views.append(dict(buffer=0, byteOffset=len(self.blob), byteLength=len(data)))
        if stride:
            self.views[-1]["byteStride"] = stride
        self.blob += data
        return len(self.views) - 1

    def accessor(self, a, view=None, offset=0, normalized=False):
        a = np.asarray(a)
        kind = {1: "SCALAR", 2: "VEC2", 3: "VEC3", 4: "VEC4", 16: "MAT4"}[a.shape[1] if a.ndim > 1 else 1]
        code = {"i1": 5120, "u1": 5121, "i2": 5122, "u2": 5123, "u4": 5125, "f4": 5126}[a.dtype.str[1:]]
        row = dict(bufferView=self.view(a.tobytes()) if view is None else view, componentType=code, count=len(a), type=kind)
        if offset:
            row["byteOffset"] = offset
        if normalized:
            row["normalized"] = True
        self.accessors.append(row)
        return len(self.accessors) - 1

    def interleaved(self, *arrays):
        rows = np.concatenate([np.asarray(a).view("u1").reshape(len(a), -1) for a in arrays], 1)
        v, at, out = self.view(rows.tobytes(), rows.shape[1]), 0, []
        for a in arrays:
            out.append(self.accessor(a, v, at))
            at += a.itemsize * a.shape[1]
        return out

    def sparse(self, a, count):
        """Zeros plus `count` explicit rows."""
        ix = np.linspace(0, len(a) - 1, count).astype("u2")
        i, v = self.view(ix.tobytes()), self.view(a[ix].tobytes())
        self.accessors.append(dict(componentType=5126, count=len(a), type="VEC3", sparse=dict(
            count=count, indices=dict(bufferView=i, componentType=5123), values=dict(bufferView=v))))
        return len(self.accessors) - 1


def box(lo, hi):
    lo, hi = np.array(lo, float), np.array(hi, float)
    v = np.array([[(lo, hi)[(i >> k) & 1][k] for k in range(3)] for i in range(8)])
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return v, [t for a, b, c, d in quads for t in ((a, b, c), (a, c, d))]


def build(version, seed=0):
    r = np.random.default_rng([version, seed])
    rows, size = skeleton(version, r)
    face = np.diag([1.0, 1, 1]) if version == 1 else np.diag([-1.0, 1, -1])
    world = np.array([row[3] for row in rows]) @ face
    index = {row[0]: i for i, row in enumerate(rows)}
    turn = [np.eye(3)] * len(rows)
    if version == 1:  # VRM1 allows rotated rest joints
        turn = R.from_rotvec(r.normal(0, 0.5, (len(rows), 3))).as_matrix()
    nodes = []
    for i, (name, _, parent, _) in enumerate(rows):
        local = world[i] - (world[parent] if parent >= 0 else 0)
        rot = turn[i]
        if parent >= 0:
            local, rot = turn[parent].T @ local, turn[parent].T @ rot
        node = dict(name=name)
        if name == "Neck":
            m = np.eye(4)
            m[:3, :3], m[:3, 3] = rot, local
            node["matrix"] = m.T.ravel().tolist()
        else:
            node["translation"] = local.tolist()
            if version == 1:
                node["rotation"] = R.from_matrix(rot).as_quat().tolist()
        if name == "Hat":
            node["scale"] = [1.001, 0.9995, 1.0]
        kids = [k for k, row in enumerate(rows) if row[2] == i]
        if kids:
            node["children"] = kids
        if version == 1 and name.endswith("_twist"):
            source = index[name.replace("_twist", "_lower_arm")]
            rule = dict(source=source)
            if name.startswith("left"):
                rule["weight"] = round(float(r.uniform(0.2, 0.9)), 3)
            node["extensions"] = dict(VRMC_node_constraint=dict(specVersion="1.0", constraint=dict(rotation=rule)))
        nodes.append(node)

    b = Buffer()
    joints = list(range(1, len(rows)))
    slot = {n: k for k, n in enumerate(joints)}
    bind = np.tile(np.eye(4), (len(joints), 1, 1))
    for k, n in enumerate(joints):
        bind[k, :3, :3] = turn[n].T
        bind[k, :3, 3] = -turn[n].T @ world[n]
    ibm = b.accessor(bind.transpose(0, 2, 1).reshape(-1, 16).astype("<f4"))

    pos, idx, wt, tri = [], [], [], []

    def put(v, faces, weights):
        """`weights(vertex) -> [(node, weight)]`, vertices in the skeleton's own frame."""
        base = len(pos)
        for p in np.atleast_2d(v):
            w = (weights(p) + [(1, 0.0)] * 4)[:4]
            pos.append(p @ face)
            idx.append([slot[n] for n, _ in w])
            wt.append([x for _, x in w])
        tri.extend([[base + k for k in t] for t in faces])

    P = np.array([row[3] for row in rows])
    for side in ("left", "right"):
        foot, toe = index[side + "_foot"], index[side + "_toes"]
        x = P[foot][0]
        for z0, z1 in ((-0.07, 0.02), (0.02, 0.09), (0.09, 0.17)):
            v, f = box([x - 0.045 * size, 0, z0 * size], [x + 0.045 * size, 0.06 * size, z1 * size])

            def shoe(p, a=0.05 * size, c=0.12 * size):
                t = float(np.clip((p[2] - a) / (c - a), 0, 1))
                return [(foot, 1 - t), (toe, t)]
            put(v, f, shoe)
        knee = P[index[side + "_lower_leg"]]
        v, f = box(knee - 0.05 * size, knee + 0.05 * size)
        put(v, f, lambda p: [(index[side + "_upper_leg"], 0.5), (index[side + "_lower_leg"], 0.5)])
    body = len(pos)
    v, f = box(P[1] - 0.1 * size, P[index["Neck"]] + 0.1 * size)
    put(v, f, lambda p: [(index["Spine"], 0.25), (index["Chest"], 0.75)])
    names = [n for n in index if n.startswith("skirt_")]
    for n in names:
        v, f = box(P[index[n]] - 0.02 * size, P[index[n]] + 0.02 * size)
        put(v, f, lambda p: [(index[n], 0.8), (1, 0.2)])
    pos, idx, wt = np.array(pos, "<f4"), np.array(idx), np.array(wt)
    normal = np.tile(np.array([0, 1, 0], "<f4"), (len(pos), 1))
    tri = np.array(tri)
    split = next(k for k, t in enumerate(tri) if t[0] >= body)
    if version == 1:
        attr = dict(zip(("POSITION", "NORMAL"), b.interleaved(pos, normal)))
        attr["JOINTS_0"] = b.accessor(idx.astype("<u2"))
        attr["WEIGHTS_0"] = b.accessor(np.round(wt * 65535).astype("<u2"), normalized=True)
        attr["TEXCOORD_0"] = b.accessor(np.zeros((len(pos), 2), "<f4"))
    else:
        attr = dict(POSITION=b.accessor(pos), NORMAL=b.accessor(normal), JOINTS_0=b.accessor(idx.astype("u1")))
        attr["WEIGHTS_0"] = b.accessor(np.round(wt * 255).astype("u1"), normalized=True) if seed % 2 else b.accessor(wt.astype("<f4"))
    morph = [dict(POSITION=b.sparse(np.full_like(pos, 0.01), 5))]
    index_type = ("<u2", "<u4")
    prims = [dict(attributes=attr, indices=b.accessor(t.ravel().astype(index_type[k])), material=k, targets=morph)
             for k, t in enumerate((tri[:split], tri[split:]))]
    nodes += [dict(name="Body", mesh=0, skin=0), dict(name="Again", mesh=0, skin=1)]
    skins = [dict(joints=joints, inverseBindMatrices=ibm)] * 2

    bones = {row[1]: i for i, row in enumerate(rows) if row[1]}
    if version == 1:
        ext = dict(VRMC_vrm=dict(specVersion="1.0", humanoid=dict(humanBones={k: dict(node=n) for k, n in bones.items()}),
                                 expressions=dict(preset=dict(blink=dict(morphTargetBinds=[dict(node=len(rows), index=0, weight=1.0)])))))
    else:
        ext = dict(VRM=dict(humanoid=dict(humanBones=[dict(bone=k, node=n) for k, n in bones.items()]),
                            blendShapeMaster=dict(blendShapeGroups=[dict(presetName="blink", binds=[dict(mesh=0, index=0, weight=100)])])))
    doc = dict(asset=dict(version="2.0", generator="ajian_vrm_fixture.py"), scene=0,
               scenes=[dict(nodes=[0, len(rows), len(rows) + 1])], nodes=nodes, skins=skins, meshes=[dict(primitives=prims)],
               materials=[dict(name="shoe"), dict(name="body")], extensions=ext, extensionsUsed=list(ext),
               accessors=b.accessors, bufferViews=b.views)
    return doc, bytes(b.blob)


def pack(doc, blob):
    blob += b"\0" * (-len(blob) % 4)
    doc = dict(doc, buffers=[dict(byteLength=len(blob))])
    text = json.dumps(doc, separators=(",", ":")).encode()
    text += b" " * (-len(text) % 4)
    return (struct.pack("<4s4I", b"glTF", 2, 28 + len(text) + len(blob), len(text), 0x4E4F534A) + text
            + struct.pack("<2I", len(blob), 0x004E4942) + blob)


if __name__ == "__main__":
    out, seed = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 0
    for version in (0, 1):
        path = out / f"synthetic_vrm{version}.vrm"
        path.write_bytes(pack(*build(version, seed)))
        print(path, path.stat().st_size, "bytes")

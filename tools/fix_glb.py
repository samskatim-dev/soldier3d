#!/usr/bin/env python3
"""Turn the raw TripoSR export (out/0/mesh.glb) into a clean, viewer-ready soldier.glb.
- TripoSR Z-up -> glTF Y-up
- rotate 270 deg about Y so the face looks toward +Z
- uniform scale to 1.80 m tall, base on y=0, centred in X/Z
- smooth vertex normals (raw file has none)
- uint16 indices (58,606 verts fit)
- explicit PBR material (raw file has none, so most viewers render it black)
"""
import struct, json, numpy as np

SRC = 'out/0/mesh.glb'
OUT = 'soldier.glb'

d = open(SRC, 'rb').read()
clen = struct.unpack('<I', d[12:16])[0]
j = json.loads(d[20:20 + clen]); b = d[20 + clen + 8:]
acc = j['accessors']; bv = j['bufferViews']

def get(ai):
    a = acc[ai]; v = bv[a['bufferView']]
    ct = {5121: 'u1', 5125: 'u4', 5126: 'f4'}[a['componentType']]
    nc = {'SCALAR': 1, 'VEC3': 3, 'VEC4': 4}[a['type']]
    return np.frombuffer(b, dtype=ct, count=a['count'] * nc,
                         offset=v.get('byteOffset', 0) + a.get('byteOffset', 0)).reshape(-1, nc).copy()

pr = j['meshes'][0]['primitives'][0]
pos = get(pr['attributes']['POSITION']).astype('f8')
col = get(pr['attributes']['COLOR_0']).astype('u1')
idx = get(pr['indices']).reshape(-1, 3).astype('u4')

pos = np.stack([pos[:, 0], pos[:, 2], -pos[:, 1]], 1)          # Z-up -> Y-up
a = np.radians(270.0); c, s = np.cos(a), np.sin(a)
R = np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
pos = pos @ R.T                                                # face to +Z
mn = pos.min(0); mx = pos.max(0)
pos *= 1.80 / (mx[1] - mn[1])
mn = pos.min(0); mx = pos.max(0)
pos[:, 0] -= (mn[0] + mx[0]) / 2
pos[:, 2] -= (mn[2] + mx[2]) / 2
pos[:, 1] -= mn[1]

fn = np.cross(pos[idx[:, 1]] - pos[idx[:, 0]], pos[idx[:, 2]] - pos[idx[:, 0]])
vn = np.zeros_like(pos)
for k in range(3):
    np.add.at(vn, idx[:, k], fn)
ln = np.linalg.norm(vn, axis=1, keepdims=True); ln[ln == 0] = 1
vn /= ln

pos32 = pos.astype('<f4'); nrm32 = vn.astype('<f4'); col4 = col.astype('u1')
assert idx.max() < 65536
idx16 = idx.astype('<u2').reshape(-1)

blobs = [idx16.tobytes(), pos32.tobytes(), nrm32.tobytes(), col4.tobytes()]
lens = [len(x) for x in blobs]
offs = []; cur = 0
for L in lens:
    if cur % 4: cur += 4 - cur % 4
    offs.append(cur); cur += L
binbuf = bytearray(cur)
for o, blob in zip(offs, blobs):
    binbuf[o:o + len(blob)] = blob

gltf = {
    "asset": {"version": "2.0", "generator": "TripoSR (VAST-AI) -> pally cleanup (Y-up, material, smooth normals, uint16 indices)"},
    "scene": 0,
    "scenes": [{"name": "Scene", "nodes": [0]}],
    "nodes": [{"name": "soldier", "mesh": 0}],
    "meshes": [{"name": "soldier", "primitives": [{"attributes": {"POSITION": 1, "NORMAL": 2, "COLOR_0": 3}, "indices": 0, "material": 0, "mode": 4}]}],
    "materials": [{"name": "soldier_vertexcolor", "pbrMetallicRoughness": {"baseColorFactor": [1.0, 1.0, 1.0, 1.0], "metallicFactor": 0.0, "roughnessFactor": 0.9}, "doubleSided": False}],
    "accessors": [
        {"bufferView": 0, "componentType": 5123, "count": len(idx16), "type": "SCALAR", "min": [int(idx16.min())], "max": [int(idx16.max())]},
        {"bufferView": 1, "componentType": 5126, "count": len(pos32), "type": "VEC3", "min": pos32.min(0).tolist(), "max": pos32.max(0).tolist()},
        {"bufferView": 2, "componentType": 5126, "count": len(nrm32), "type": "VEC3", "min": nrm32.min(0).tolist(), "max": nrm32.max(0).tolist()},
        {"bufferView": 3, "componentType": 5121, "normalized": True, "count": len(col4), "type": "VEC4", "min": [int(col4[:, k].min()) for k in range(4)], "max": [int(col4[:, k].max()) for k in range(4)]},
    ],
    "bufferViews": [
        {"buffer": 0, "byteOffset": offs[0], "byteLength": lens[0], "target": 34963},
        {"buffer": 0, "byteOffset": offs[1], "byteLength": lens[1], "target": 34962},
        {"buffer": 0, "byteOffset": offs[2], "byteLength": lens[2], "target": 34962},
        {"buffer": 0, "byteOffset": offs[3], "byteLength": lens[3], "target": 34962},
    ],
    "buffers": [{"byteLength": len(binbuf)}],
}
jb = json.dumps(gltf, separators=(',', ':')).encode()
jb += b' ' * ((4 - len(jb) % 4) % 4)
bb = bytes(binbuf) + b'\0' * ((4 - len(binbuf) % 4) % 4)
out = struct.pack('<4sII', b'glTF', 2, 12 + 8 + len(jb) + 8 + len(bb)) + struct.pack('<I4s', len(jb), b'JSON') + jb + struct.pack('<I4s', len(bb), b'BIN\0') + bb
open(OUT, 'wb').write(out)
print('wrote', OUT, len(out), 'bytes, verts', len(pos32), 'tris', len(idx16) // 3)

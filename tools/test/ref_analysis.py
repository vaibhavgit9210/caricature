"""Reference (numpy) analysis of a few FairFace faces with the exported model, for test_facespace.mjs."""
import json, sys
import numpy as np
sys.path.insert(0, 'tools')
from fit_facespace import FEATURES, batched_umeyama, apply
meta = json.load(open('data/facespace.json')); raw = open('data/facespace.bin', 'rb').read()
def arr(k):
    L = meta['layout'][k]; n = int(np.prod(L['shape'])); dt = np.float32 if L['dtype'] == 'f32' else np.int8
    return np.frombuffer(raw, dt, n, L['offset']).reshape(L['shape']).astype(np.float64)
M, B, P, pcs = arr('mean'), arr('B'), arr('P'), arr('pcs'); sd = np.array(meta['pcaSd'])
z = np.load('tools/.cache/fairface_landmarks.npz'); names = [str(n) for n in z['blendshape_names']]
expr = meta['exprIdx']; b0 = np.array(meta['b0']); rigid = meta['rigid']
out = []
for i in [3, 1000, 2500, 7777, 31000]:
    X = z['landmarks'][i, :468].astype(np.float64); bs = z['blendshapes'][i].astype(np.float64)
    s, R, t = batched_umeyama(X[None, rigid], M.reshape(468, 3)[rigid], np.ones(len(rigid)))
    S = apply(s, R, t, X[None])[0].reshape(-1)
    Rh = R[0].T; yaw = np.arcsin(np.clip(Rh[0, 2], -1, 1)); pitch = np.arctan2(-Rh[1, 2], Rh[2, 2])
    pose = np.array([yaw, pitch, yaw**2, pitch**2, yaw*pitch])
    bx = np.clip(bs[expr] - b0[expr], -0.5, 1)
    Nn = S - bx @ B - pose @ P
    G = np.zeros((468, 3)); S3 = S.reshape(468, 3); G[:, 0] = S3[:, 2] * S3[:, 0]; G[:, 1] = S3[:, 2] * S3[:, 1]
    sel = meta['perspPoints']; Gs = G[sel, :2]; Ds = (Nn.reshape(468, 3) - M.reshape(468, 3))[sel, :2]
    kappa = -(Gs * Ds).sum() / (Gs ** 2).sum()
    Nn = Nn + kappa * G.reshape(-1); D = Nn - M; c = pcs @ D
    feats = {fid: f(Nn.reshape(468, 3)) for fid, _, _, _, f in FEATURES}
    out.append({'i': i, 'points': X.tolist(), 'blend': dict(zip(names, bs.tolist())), 's': float(s[0]), 'yaw': float(yaw),
                'pitch': float(pitch), 'S': S.tolist(), 'Nn': Nn.tolist(), 'z': (c / sd).tolist(), 'feats': feats})
json.dump(out, open('tools/.cache/ref_analysis.json', 'w'))
print('wrote', len(out), 'reference faces')

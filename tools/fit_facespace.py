"""Step 2 of the face-space pipeline: fit the model the web app exaggerates against.

Input: the .npz from extract_landmarks.py. Output: data/facespace.json (meta, feature
percentiles) + data/facespace.bin (float32 arrays, int8 look-alike sample).

1. Generalized Procrustes alignment of the 468 mesh points (similarity transform,
   fitted on expression-stable points only) into a frontal frame, eye corners 1 apart.
2. Expression model: ridge regression of the aligned shape on the 51 expression
   blendshapes. Row j of B is how the face moves per unit of blendshape j.
3. Identity: subtract each face's expression (relative to a neutral reference b0),
   average the "neutralised" faces with equal weight per race x gender cell (adults
   only), then PCA of the deviations from that average.
4. Percentile tables for named measurements and for every blendshape.

    python -I fit_facespace.py IN.npz OUT_DIR [DIAG_DIR]
"""
import json
import sys

import numpy as np

N_MESH = 468
# Expression-stable points: forehead, nose bridge and tip, eye corners, temples,
# cheekbones, ear-level face edge. Mouth, jaw, brows and lids are left out.
RIGID = [10, 151, 9, 8, 168, 6, 197, 195, 5, 4, 1, 33, 133, 362, 263, 54, 284, 103, 332,
         67, 297, 109, 338, 21, 251, 71, 301, 68, 298, 127, 356, 234, 454, 93, 323, 129,
         358, 98, 327, 116, 345]
# Where each blendshape is allowed to move the face: (landmark centre(s), core radius) in
# eye-corner units. Influence tapers to zero at 1.6x the radius. Without this the
# regression lets a blendshape soak up head pose or identity anywhere on the face.
EYE_L, EYE_R = [386, 374], [159, 145]
CORNER_L, CORNER_R = [291], [61]
MOUTH = [13, 14]
REACH = {
    'browDownLeft': ([334, 296], .40), 'browDownRight': ([105, 66], .40),
    'browInnerUp': ([107, 336, 9], .40),
    'browOuterUpLeft': ([300, 334], .40), 'browOuterUpRight': ([70, 105], .40),
    'cheekPuff': ([50, 280], .45),
    'cheekSquintLeft': ([346, 386], .35), 'cheekSquintRight': ([117, 159], .35),
    'eyeBlinkLeft': (EYE_L, .28), 'eyeBlinkRight': (EYE_R, .28),
    'eyeLookDownLeft': (EYE_L, .25), 'eyeLookDownRight': (EYE_R, .25),
    'eyeLookInLeft': (EYE_L, .25), 'eyeLookInRight': (EYE_R, .25),
    'eyeLookOutLeft': (EYE_L, .25), 'eyeLookOutRight': (EYE_R, .25),
    'eyeLookUpLeft': (EYE_L, .25), 'eyeLookUpRight': (EYE_R, .25),
    'eyeSquintLeft': (EYE_L, .30), 'eyeSquintRight': (EYE_R, .30),
    'eyeWideLeft': (EYE_L, .32), 'eyeWideRight': (EYE_R, .32),
    'jawForward': ([152, 14], .55), 'jawLeft': ([152, 14], .55), 'jawRight': ([152, 14], .55),
    'jawOpen': ([152, 17, 14], .60),
    'mouthClose': (MOUTH, .35),
    'mouthDimpleLeft': (CORNER_L, .32), 'mouthDimpleRight': (CORNER_R, .32),
    'mouthFrownLeft': (CORNER_L, .35), 'mouthFrownRight': (CORNER_R, .35),
    'mouthFunnel': (MOUTH, .35), 'mouthPucker': (MOUTH, .35),
    'mouthLeft': (MOUTH, .45), 'mouthRight': (MOUTH, .45),
    'mouthLowerDownLeft': ([314, 17], .35), 'mouthLowerDownRight': ([84, 17], .35),
    'mouthPressLeft': (CORNER_L, .32), 'mouthPressRight': (CORNER_R, .32),
    'mouthRollLower': (MOUTH, .32), 'mouthRollUpper': (MOUTH, .32),
    'mouthShrugLower': ([17, 200], .40), 'mouthShrugUpper': ([0, 13], .32),
    'mouthSmileLeft': (CORNER_L + [425], .42), 'mouthSmileRight': (CORNER_R + [205], .42),
    'mouthStretchLeft': (CORNER_L, .38), 'mouthStretchRight': (CORNER_R, .38),
    'mouthUpperUpLeft': ([267, 0], .35), 'mouthUpperUpRight': ([37, 0], .35),
    'noseSneerLeft': ([358, 279, 336], .35), 'noseSneerRight': ([129, 49, 107], .35),
}
N_POSE = 5   # yaw, pitch, yaw^2, pitch^2, yaw*pitch  (roll is removed by the alignment)
# Points used to estimate camera distance: the rigid set plus the upper face outline.
PERSP_POINTS = sorted(set(RIGID + [338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 132, 93, 234,
                                   127, 162, 21, 54, 103, 67, 109]))

# Named measurements: (id, label, low-end word, high-end word, function of a 468x3 shape).
def d(s, a, b):
    return float(np.hypot(*(s[a, :2] - s[b, :2])))

def face_h(s):
    return d(s, 10, 152)

def eye_w(s):
    return (d(s, 33, 133) + d(s, 362, 263)) / 2

FEATURES = [
    ('faceLength', 'Face length', 'round, wide face', 'long, narrow face',
     lambda s: face_h(s) / d(s, 234, 454)),
    ('jawWidth', 'Jaw width', 'tapered jaw', 'broad, square jaw',
     lambda s: d(s, 172, 397) / d(s, 234, 454)),
    ('eyeSpacing', 'Eye spacing', 'close-set eyes', 'wide-set eyes',
     lambda s: d(s, 133, 362) / eye_w(s)),
    ('eyeSize', 'Eye size', 'small eyes', 'large eyes',
     lambda s: eye_w(s) / d(s, 234, 454)),
    ('eyeOpen', 'Eye openness', 'narrow, hooded eyes', 'round, open eyes',
     lambda s: (d(s, 159, 145) / d(s, 33, 133) + d(s, 386, 374) / d(s, 362, 263)) / 2),
    ('eyeTilt', 'Eye tilt', 'down-turned eyes', 'up-turned eyes',
     lambda s: float(np.degrees(np.arctan2(s[133, 1] - s[33, 1], s[133, 0] - s[33, 0])
                                + np.arctan2(s[362, 1] - s[263, 1], s[263, 0] - s[362, 0])) / 2)),
    ('browHeight', 'Brow height', 'low, heavy brows', 'high-set brows',
     lambda s: ((s[159, 1] - s[105, 1]) + (s[386, 1] - s[334, 1])) / 2 / face_h(s)),
    ('noseLength', 'Nose length', 'short nose', 'long nose',
     lambda s: d(s, 168, 2) / face_h(s)),
    ('noseWidth', 'Nose width', 'narrow nose', 'broad nose',
     lambda s: d(s, 129, 358) / d(s, 133, 362)),
    ('mouthWidth', 'Mouth width', 'small mouth', 'wide mouth',
     lambda s: d(s, 61, 291) / d(s, 234, 454)),
    ('lipFullness', 'Lip fullness', 'thin lips', 'full lips',
     lambda s: (d(s, 0, 13) + d(s, 14, 17)) / d(s, 61, 291)),
    ('philtrum', 'Nose-to-lip gap', 'short upper lip', 'long upper lip',
     lambda s: d(s, 2, 0) / face_h(s)),
    ('chinLength', 'Chin length', 'short chin', 'long chin',
     lambda s: d(s, 17, 152) / face_h(s)),
]


def batched_umeyama(src, dst, w):
    """dst ~ s R src + t for each of N shapes. src (N,k,3), dst (k,3), w (k,)."""
    w = w / w.sum()
    mu_s = np.einsum('k,nkj->nj', w, src)
    mu_d = w @ dst
    xs = src - mu_s[:, None]
    xd = dst - mu_d
    cov = np.einsum('k,ki,nkj->nij', w, xd, xs)
    U, S, Vt = np.linalg.svd(cov)
    sign = np.sign(np.linalg.det(U) * np.linalg.det(Vt))
    D = np.ones((len(src), 3)); D[:, 2] = sign
    R = np.einsum('nij,nj,njk->nik', U, D, Vt)
    var_s = np.einsum('k,nkj->n', w, xs ** 2)
    s = (S * D).sum(1) / var_s
    t = mu_d - s[:, None] * np.einsum('nij,nj->ni', R, mu_s)
    return s, R, t


def apply(s, R, t, X):
    return s[:, None, None] * np.einsum('nij,nkj->nki', R, X) + t[:, None]


def wquantiles(x, w, qs):
    o = np.argsort(x)
    cw = np.cumsum(w[o]); cw /= cw[-1]
    return np.interp(qs, cw, x[o])


def main():
    src, out_dir = sys.argv[1], sys.argv[2]
    diag = sys.argv[3] if len(sys.argv) > 3 else None
    z = np.load(src)
    X = z['landmarks'][:, :N_MESH].astype(np.float64)
    bs = z['blendshapes'].astype(np.float64)
    names = [str(n) for n in z['blendshape_names']]
    age, gender, race = z['labels'].T.astype(int)
    N = len(X)

    # Balanced weights: adults/teens only (age bucket >= 10-19), equal mass per race x gender.
    adult = age >= 2
    cell = race * 2 + gender
    w = np.zeros(N)
    for c in np.unique(cell[adult]):
        m = adult & (cell == c)
        w[m] = 1.0 / m.sum()
    w /= w.sum()
    print(f'{N} faces, {adult.sum()} aged 10+, {len(np.unique(cell[adult]))} race x gender cells')

    # 1. Generalized Procrustes on the rigid subset.
    rw = np.ones(len(RIGID))
    ref = X[0, RIGID] - X[0, RIGID].mean(0)
    for it in range(8):
        s, R, t = batched_umeyama(X[:, RIGID], ref, rw)
        A = apply(s, R, t, X)
        new = np.einsum('n,nkj->kj', w, A[:, RIGID])
        new -= new.mean(0)
        new /= np.sqrt((new ** 2).sum(1).mean())
        delta = np.abs(new - ref).max(); ref = new
        if delta < 1e-7:
            break
    # Frontal frame: x along the outer eye corners, y from forehead to chin, then
    # scale so the outer eye corners are exactly 1 apart in the average face.
    m = np.einsum('n,nkj->kj', w, A)
    ex = m[263] - m[33]; ex /= np.linalg.norm(ex)
    vy = m[152] - m[10]; ey = vy - ex * (vy @ ex); ey /= np.linalg.norm(ey)
    ez = np.cross(ex, ey)
    Rf = np.stack([ex, ey, ez])
    ref = (ref @ Rf.T)
    m2 = m @ Rf.T
    ref = (ref - ref.mean(0)) / np.linalg.norm(m2[263] - m2[33])
    s, R, t = batched_umeyama(X[:, RIGID], ref, rw)
    A = apply(s, R, t, X)
    resid = np.sqrt(((A[:, RIGID] - ref) ** 2).sum(2).mean(1))
    print(f'alignment: rigid-point RMS residual median {np.median(resid):.4f} (eye-corner units)')

    # Head pose of each face. R maps the face into the frontal frame, so the head's own
    # rotation is R^T. yaw = turn left/right (about y), pitch = nod (about x).
    Rh = np.transpose(R, (0, 2, 1))
    yaw = np.arcsin(np.clip(Rh[:, 0, 2], -1, 1))
    pitch = np.arctan2(-Rh[:, 1, 2], Rh[:, 2, 2])
    pose = np.stack([yaw, pitch, yaw ** 2, pitch ** 2, yaw * pitch], 1)
    print(f'pose: |yaw| median {np.degrees(np.median(np.abs(yaw))):.1f} deg, '
          f'|pitch| median {np.degrees(np.median(np.abs(pitch))):.1f} deg')

    # Drop gross failures (bad detections) and strongly turned heads before fitting.
    ok = (resid < np.quantile(resid, 0.995)) & (np.abs(yaw) < np.radians(35)) & (np.abs(pitch) < np.radians(30))
    print(f'kept {ok.sum()} faces within 35 deg yaw / 30 deg pitch')
    Y = A.reshape(N, -1)

    # 2. Expression + pose model, fitted landmark by landmark: each landmark may only be
    # explained by the blendshapes whose reach covers it, plus the pose terms. Identity is
    # a confounder (MediaPipe reads a naturally down-turned mouth as a little "frown"), so
    # we alternate: fit, estimate identity scores from the neutralised faces, refit with
    # those scores as covariates. Without this, browDown came out pointing upwards.
    expr = [j for j, n in enumerate(names) if n != '_neutral']
    ename = [names[j] for j in expr]
    wf = w * ok; wf /= wf.sum()
    mY = wf @ Y; Yc = Y - mY
    ref_m = mY.reshape(N_MESH, 3)
    taper = np.zeros((len(expr), N_MESH))
    for k, n in enumerate(ename):
        centres, r = REACH[n]
        dist = np.min(np.linalg.norm(ref_m[None, :, :2] - ref_m[centres][:, None, :2], axis=2), 0)
        x = np.clip((dist - r) / (0.6 * r), 0, 1)
        taper[k] = 0.5 * (1 + np.cos(np.pi * x))

    def fit(identity):
        Z = np.concatenate([bs[:, expr], pose, identity], 1)
        Zc = Z - wf @ Z
        G = (Zc * wf[:, None]).T @ Zc
        C = (Zc * wf[:, None]).T @ Yc
        lam = 1e-4 * np.trace(G) / len(G)
        coef = np.zeros((len(Z[0]), N_MESH * 3))
        for l in range(N_MESH):
            allowed = [k for k in range(len(expr)) if taper[k, l] > 0] + list(range(len(expr), len(Z[0])))
            Ga = G[np.ix_(allowed, allowed)] + lam * np.eye(len(allowed))
            coef[allowed, 3 * l:3 * l + 3] = np.linalg.solve(Ga, C[allowed, 3 * l:3 * l + 3])
        return coef, Zc @ coef

    # Camera distance is a nuisance too: up close the nose is magnified and the face edges
    # shrink (x_seen ~ x (1 - z/D)). Its footprint on a face is G = z * (x, y), so each
    # face gets a least-squares kappa along G (fitted on points that expressions barely
    # move) and is corrected to the dataset's average viewing distance.
    G = np.zeros_like(A)
    G[:, :, 0] = A[:, :, 2] * A[:, :, 0]
    G[:, :, 1] = A[:, :, 2] * A[:, :, 1]
    G = G.reshape(N, -1)
    psel = np.zeros((N_MESH, 3), bool); psel[PERSP_POINTS, :2] = True; psel = psel.reshape(-1)
    Y0 = Y.copy()
    kappa = np.zeros(N)

    identity = np.zeros((N, 0))
    med = np.median(bs[ok], 0)[expr]
    for it in range(6):
        Y = Y0 + kappa[:, None] * G
        mY = wf @ Y; Yc = Y - mY
        coef, pred = fit(identity)
        B = coef[:len(expr)] * np.repeat(taper, 3, axis=1)    # (51, 1404), smooth edges
        P = coef[len(expr):len(expr) + N_POSE]               # (5, 1404)
        Dn = Y - (bs[:, expr] - med) @ B - pose @ P
        Dn -= wf @ Dn
        kappa -= (G[:, psel] * Dn[:, psel]).sum(1) / (G[:, psel] ** 2).sum(1)
        _, _, Vt = np.linalg.svd(Dn * np.sqrt(wf)[:, None], full_matrices=False)
        identity = Dn @ Vt[:30].T
    print(f'perspective kappa: median {np.median(kappa[ok]):.3f}, 5-95% [{np.quantile(kappa[ok], .05):.3f}, {np.quantile(kappa[ok], .95):.3f}]')
    r2 = 1 - (wf @ ((Yc - pred) ** 2)) / (wf @ (Yc ** 2))
    r2pt = r2.reshape(N_MESH, 3)[:, :2].mean(1)
    print('expression+pose+identity R^2 by region:',
          {k: round(float(r2pt[v].mean()), 3) for k, v in {
              'mouth': [0, 13, 14, 17, 61, 291, 37, 267, 84, 314], 'jaw/chin': [152, 148, 377, 176, 400],
              'brows': [105, 334, 66, 296, 70, 300], 'lids': [159, 145, 386, 374],
              'rigid': RIGID}.items()})
    Xb = bs[:, expr]

    # Neutral reference: median blendshapes of the calmest 10% of faces.
    key = [names.index(n) for n in [
        'mouthSmileLeft', 'mouthSmileRight', 'jawOpen', 'mouthFrownLeft', 'mouthFrownRight',
        'browInnerUp', 'browDownLeft', 'browDownRight', 'eyeWideLeft', 'eyeWideRight',
        'noseSneerLeft', 'noseSneerRight', 'mouthPucker', 'mouthFunnel', 'mouthStretchLeft',
        'mouthStretchRight', 'cheekSquintLeft', 'cheekSquintRight', 'mouthUpperUpLeft',
        'mouthUpperUpRight', 'mouthLowerDownLeft', 'mouthLowerDownRight', 'eyeBlinkLeft',
        'eyeBlinkRight']]
    zsc = (bs[:, key] - bs[adult][:, key].mean(0)) / bs[adult][:, key].std(0)
    calm = adult & ok & (zsc.sum(1) < np.quantile(zsc[adult & ok].sum(1), 0.10))
    b0 = np.median(bs[calm], axis=0)
    print(f'neutral reference from {calm.sum()} calm faces; smile={b0[key[0]]:.3f} jawOpen={b0[key[2]]:.3f}')

    # 3. Identity: neutralise expression, pose (to frontal) and camera distance, balanced
    # mean, PCA. Y already carries each face's perspective correction.
    Nn = Y - (Xb - b0[expr]) @ B - pose @ P
    M = wf @ Nn
    D = Nn - M
    sw = np.sqrt(wf)[:, None]
    U, S, Vt = np.linalg.svd(D * sw, full_matrices=False)
    var = S ** 2
    frac = np.cumsum(var) / var.sum()
    K = int(np.searchsorted(frac, 0.95) + 1)
    K = max(20, min(K, 60))
    sd = S[:K]
    pcs = Vt[:K]
    print(f'identity PCA: K={K} components explain {frac[K-1]*100:.1f}% (first 5: {np.round(var[:5]/var.sum()*100,1)}%)')
    sc = D[ok] @ pcs[:6].T
    print('corr(PC, yaw/pitch):', [(round(float(np.corrcoef(sc[:, k], yaw[ok])[0, 1]), 2),
                                    round(float(np.corrcoef(sc[:, k], pitch[ok])[0, 1]), 2)) for k in range(6)])

    # Look-alike sample: PCA coefficients of a balanced subset, int8 per-component scale.
    rng = np.random.default_rng(7)
    pool = np.where(adult & ok)[0]
    p = wf[pool] / wf[pool].sum()
    sample = rng.choice(pool, size=min(4000, len(pool)), replace=False, p=p)
    coef = D[sample] @ pcs.T
    cscale = np.abs(coef).max(0) / 127
    coef_q = np.clip(np.round(coef / cscale), -127, 127).astype(np.int8)

    # 4. Percentiles.
    qs = np.linspace(0.01, 0.99, 99)
    Ns = Nn.reshape(N, N_MESH, 3)
    feats = []
    sel = np.where(adult & ok)[0]
    for fid, label, lo, hi, f in FEATURES:
        vals = np.array([f(Ns[i]) for i in sel])
        feats.append({'id': fid, 'label': label, 'low': lo, 'high': hi,
                      'mean': float(np.average(vals, weights=wf[sel])),
                      'q': [round(float(v), 5) for v in wquantiles(vals, wf[sel], qs)]})
    mean_feats = {fid: round(f(M.reshape(N_MESH, 3)), 5) for fid, _, _, _, f in FEATURES}
    bsq = {names[j]: [round(float(v), 4) for v in wquantiles(bs[sel, j], wf[sel], qs)]
           for j in range(len(names))}

    # Export.
    arrays = [('mean', M.astype(np.float32)), ('B', B.astype(np.float32)),
              ('P', P.astype(np.float32)), ('pcs', pcs.astype(np.float32))]
    layout, blobs, off = {}, [], 0
    for name, a in arrays:
        layout[name] = {'offset': off, 'shape': list(a.shape), 'dtype': 'f32'}
        blobs.append(a.tobytes()); off += a.nbytes
    layout['sample'] = {'offset': off, 'shape': list(coef_q.shape), 'dtype': 'i8'}
    blobs.append(coef_q.tobytes()); off += coef_q.nbytes
    with open(f'{out_dir}/facespace.bin', 'wb') as fh:
        fh.write(b''.join(blobs))
    meta = {
        'version': 1,
        'source': {'dataset': 'FairFace (Karkkainen & Joo, WACV 2021), padding 0.25, validation + train shard 0',
                   'license': 'CC BY 4.0', 'images': int(N + 0), 'facesUsed': int((adult & ok).sum()),
                   'balance': 'equal weight per race x gender cell (7 x 2), ages 10+',
                   'landmarker': 'MediaPipe Face Landmarker (float16), 468 mesh points'},
        'units': 'frontal canonical frame; outer eye corners (33, 263) are 1 apart in the average face',
        'rigid': RIGID, 'blendshapeNames': names, 'exprIdx': expr,
        'pose': 'P rows = landmark shift per radian of [yaw, pitch, yaw^2, pitch^2, yaw*pitch]',
        'perspPoints': PERSP_POINTS,
        'b0': [round(float(v), 4) for v in b0],
        'pcaSd': [float(v) for v in sd], 'sampleScale': [float(v) for v in cscale],
        'features': feats, 'meanFeatures': mean_feats, 'bsQuantiles': bsq,
        'layout': layout}
    with open(f'{out_dir}/facespace.json', 'w') as fh:
        json.dump(meta, fh, separators=(',', ':'))
    print(f'wrote {out_dir}/facespace.bin ({off/1e3:.0f} kB) and facespace.json')

    if diag:
        diagnostics(diag, M.reshape(N_MESH, 3), B.reshape(len(expr), N_MESH, 3),
                    [names[j] for j in expr], pcs.reshape(K, N_MESH, 3), sd, feats)


def diagnostics(out, M, B, enames, pcs, sd, feats):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    show = ['mouthSmileLeft', 'jawOpen', 'browInnerUp', 'browDownLeft', 'eyeWideLeft',
            'noseSneerLeft', 'mouthFrownLeft', 'cheekSquintLeft', 'mouthPucker',
            'mouthStretchLeft', 'eyeBlinkLeft', 'mouthUpperUpLeft']
    fig, axs = plt.subplots(3, 4, figsize=(16, 13))
    for ax, n in zip(axs.flat, show):
        v = B[enames.index(n)]
        ax.scatter(M[:, 0], M[:, 1], s=1, c='#999')
        ax.quiver(M[:, 0], M[:, 1], v[:, 0], v[:, 1], angles='xy', scale_units='xy', scale=1,
                  color='crimson', width=0.003)
        ax.set_title(f'{n} (x1.0)'); ax.invert_yaxis(); ax.set_aspect('equal'); ax.axis('off')
    fig.tight_layout(); fig.savefig(f'{out}/expression_bases.png', dpi=70)
    fig, axs = plt.subplots(2, 6, figsize=(18, 7))
    for k in range(6):
        for r, sgn in enumerate((-3, 3)):
            s = M + sgn * sd[k] * pcs[k]
            ax = axs[r, k]
            ax.scatter(M[:, 0], M[:, 1], s=1, c='#bbb')
            ax.scatter(s[:, 0], s[:, 1], s=1.5, c='navy')
            ax.set_title(f'PC{k+1} {sgn:+d} sd'); ax.invert_yaxis(); ax.set_aspect('equal'); ax.axis('off')
    fig.tight_layout(); fig.savefig(f'{out}/identity_pcs.png', dpi=70)
    print(f'diagnostics in {out}')


if __name__ == '__main__':
    main()

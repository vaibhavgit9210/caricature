"""Does photo resolution shift the named-feature percentiles? Runs MediaPipe on each image at
full size and downscaled so the face is FairFace-sized (~150 px wide), then measures."""
import json, sys, glob, os
import numpy as np
from PIL import Image
import mediapipe as mp
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision
sys.path.insert(0, 'tools')
from fit_facespace import FEATURES, batched_umeyama, apply
meta = json.load(open('data/facespace.json')); raw = open('data/facespace.bin', 'rb').read()
def arr(k):
    L = meta['layout'][k]; return np.frombuffer(raw, np.float32, int(np.prod(L['shape'])), L['offset']).reshape(L['shape']).astype(float)
M, B, P = arr('mean'), arr('B'), arr('P'); expr = meta['exprIdx']; b0 = np.array(meta['b0']); rigid = meta['rigid']
q = {f['id']: np.array(f['q']) for f in meta['features']}
lm = vision.FaceLandmarker.create_from_options(vision.FaceLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_path='models/face_landmarker.task'),
     running_mode=vision.RunningMode.IMAGE, num_faces=1, output_face_blendshapes=True))
def measure(im):
    r = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(im)))
    if not r.face_landmarks: return None
    w, h = im.size
    X = np.array([[p.x * w, p.y * h, p.z * w] for p in r.face_landmarks[0]])[:468]
    bs = np.array([c.score for c in r.face_blendshapes[0]])
    s, R, t = batched_umeyama(X[None, rigid], M.reshape(468, 3)[rigid], np.ones(len(rigid)))
    S = apply(s, R, t, X[None])[0].reshape(-1)
    Rh = R[0].T; yaw = np.arcsin(np.clip(Rh[0, 2], -1, 1)); pitch = np.arctan2(-Rh[1, 2], Rh[2, 2])
    Nn = S - np.clip(bs[expr] - b0[expr], -.5, 1) @ B - np.array([yaw, pitch, yaw**2, pitch**2, yaw*pitch]) @ P
    G = np.zeros((468, 3)); S3 = S.reshape(468, 3); G[:, 0] = S3[:, 2] * S3[:, 0]; G[:, 1] = S3[:, 2] * S3[:, 1]
    sel = meta['perspPoints']; Gs = G[sel, :2]; Ds = (Nn.reshape(468, 3) - M.reshape(468, 3))[sel, :2]
    kappa = -(Gs * Ds).sum() / (Gs ** 2).sum(); Nn = Nn + kappa * G.reshape(-1)
    fw = np.hypot(*(X[454, :2] - X[234, :2]))
    print(f'   kappa {kappa:.3f}', end='')
    return fw, {fid: int(100 * np.interp(f(Nn.reshape(468, 3)), q[fid], np.linspace(.01, .99, 99))) for fid, *_, f in FEATURES}
for f in sorted(glob.glob(sys.argv[1] + '/*.jpg')):
    im = Image.open(f).convert('RGB')
    full = measure(im)
    k = 150 / full[0]
    small = im.resize((int(im.width * k), int(im.height * k)), Image.BILINEAR)
    pad = Image.new('RGB', (small.width + 96, small.height + 96), (128, 128, 128)); pad.paste(small, (48, 48))
    low = measure(pad)
    print(os.path.basename(f), f'face {full[0]:.0f}px', ' '.join(f"{k_}:{full[1][k_]}/{low[1][k_] if low else '-'}" for k_ in ['faceLength', 'eyeOpen', 'eyeSize', 'jawWidth', 'noseWidth', 'mouthWidth']))

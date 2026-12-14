"""Step 1 of the face-space pipeline: run MediaPipe Face Landmarker over FairFace.

For every image we keep the 478 landmarks (pixel units, z scaled like x), the 52
blendshape scores, the facial transformation matrix and the FairFace labels
(age bucket, gender, race), which are used only to balance the average face.

    python -I extract_landmarks.py MODEL.task OUT.npz A.parquet [B.parquet ...]
"""
import io
import json
import sys
from multiprocessing import Pool

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

PAD = 48  # gray border: FairFace crops are tight, the detector wants some margin

_landmarker = None


def _init(model_path):
    global _landmarker
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    opts = vision.FaceLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=model_path),
        running_mode=vision.RunningMode.IMAGE, num_faces=1,
        output_face_blendshapes=True, output_facial_transformation_matrixes=True,
        min_face_detection_confidence=0.3, min_face_presence_confidence=0.3)
    _landmarker = vision.FaceLandmarker.create_from_options(opts)


def _run(job):
    import mediapipe as mp
    idx, img_bytes = job
    im = Image.open(io.BytesIO(img_bytes)).convert('RGB')
    canvas = Image.new('RGB', (im.width + 2 * PAD, im.height + 2 * PAD), (128, 128, 128))
    canvas.paste(im, (PAD, PAD))
    w, h = canvas.size
    res = _landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(canvas)))
    if not res.face_landmarks:
        return idx, None
    pts = np.array([[p.x * w, p.y * h, p.z * w] for p in res.face_landmarks[0]], np.float32)
    bs = np.array([c.score for c in res.face_blendshapes[0]], np.float32)
    names = [c.category_name for c in res.face_blendshapes[0]]
    mat = np.array(res.facial_transformation_matrixes[0], np.float32).reshape(4, 4)
    return idx, (pts, bs, mat, names, im.width)


def main():
    model, out, parquets = sys.argv[1], sys.argv[2], sys.argv[3:]
    jobs, labels = [], []
    for path in parquets:
        t = pq.read_table(path, columns=['image', 'age', 'gender', 'race'])
        for r in t.to_pylist():
            labels.append((r['age'], r['gender'], r['race']))
            jobs.append((len(jobs), r['image']['bytes']))
    print(f'{len(jobs)} images', flush=True)

    keep, pts_all, bs_all, mat_all, lab_all, src_w = [], [], [], [], [], []
    names = None
    with Pool(8, initializer=_init, initargs=(model,)) as pool:
        for n, (idx, r) in enumerate(pool.imap_unordered(_run, jobs, chunksize=64)):
            if r is not None:
                pts, bs, mat, names, w = r
                keep.append(idx); pts_all.append(pts); bs_all.append(bs); mat_all.append(mat)
                lab_all.append(labels[idx]); src_w.append(w)
            if n % 5000 == 0:
                print(f'  {n}/{len(jobs)}  kept {len(keep)}', flush=True)

    order = np.argsort(keep)
    np.savez_compressed(
        out,
        index=np.array(keep)[order],
        landmarks=np.stack(pts_all)[order],
        blendshapes=np.stack(bs_all)[order],
        matrices=np.stack(mat_all)[order],
        labels=np.array(lab_all, np.int16)[order],
        src_width=np.array(src_w, np.int16)[order],
        blendshape_names=np.array(names),
        meta=json.dumps({'pad': PAD, 'parquets': [p.split('/')[-1] for p in parquets]}))
    print(f'kept {len(keep)}/{len(jobs)} -> {out}')


if __name__ == '__main__':
    main()

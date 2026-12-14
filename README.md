# caricature

**A face reader that draws.** Take a photo with your phone's selfie or main camera, or your laptop's webcam, or upload one. The app:

1. finds 478 points on your face;
2. splits your face shape from your expression;
3. measures what is distinctive about you against **38,327 real faces**;
4. draws a caricature that pushes those differences and turns up your expression;
5. explains what your face is signalling, and measures whether the caricature makes it easier to read.

Live: **https://vaibhavkumar.is-a.dev/caricature/** · Runs entirely in the browser. The photo is never uploaded.

![Four caricatures](og.jpg)

## How it works

```
photo ─► MediaPipe Face Landmarker ─► 478 landmarks + 52 blendshapes
      │                                  │
      │        face space (FairFace)  ◄──┤  align (Procrustes), remove head pose,
      │        tools/fit_facespace.py    │  camera distance and expression
      │                                  ▼
      │                       identity = neutral face − balanced average face
      │                       expression = learned landmark motion × blendshapes
      │                                  │
      │   caricature shape = photo + k_id·identity (PCA, per-region) + k_ex·expression (capped)
      │                                  │
      └─► selfie segmenter ─► TPS warp (+ bigger head, smaller body) ─► WebGL ink / pop / pencil / photo
                                         │
           HSEmotion CNN (AffectNet) ◄───┴─► "how people would read it", photo vs caricature
           FACS Action Units (from blendshapes) ─► the evidence, in muscles
```

- **Caricature = exaggerate the difference from the average.** This is Brennan's 1985 method in face-space terms (Valentine 1991). The average face comes from FairFace: equal weight for each of 7 race groups × 2 genders, ages 10+, faces within 35° yaw and 30° pitch. Deviations are projected onto 22 identity principal components (95% of variance) to drop landmark noise. A region whose named feature stands out (|z| > 1) is pushed up to 45% harder: the artist's "lean on what makes the face theirs".
- **Expression caricature = exaggerate the difference from neutral**, as in Calder et al. 1997/2000. A per-landmark ridge regression on 45k faces learned how each blendshape moves the face. Each blendshape may only move its own region, and identity and head pose are controlled for. Without that control, `browDown` came out pointing *up*. Each movement is softly capped at 130% of its full range, so a grin stays a grin instead of turning into a grimace.
- **Things that are not identity get removed before comparing:**
  - head pose (yaw/pitch regression);
  - camera distance: a phone selfie magnifies the nose and shrinks the face's edges, which otherwise made 6 of 7 test selfies "long, narrow face, 90th percentile+";
  - expression itself.

  Where the expression moves the face a lot, the identity estimate there is trusted less.
- **Emotion.** [HSEmotion](https://github.com/sb-ai-lab/EmotiEffLib) `enet_b0_8_va_mtl` (61.9% on AffectNet's 8 classes, plus valence and arousal) is run with ONNX Runtime Web. It is blended with EMFACS-style rules over FACS Action Units. The rules get 5–30% weight, more when the network is unsure. The caricature is then rendered as a plain warped photo and run through the same network, so the page shows *measured* readability: photo vs caricature.
- **"Ask the AI"** sends only the numbers on the page to `worker/` (Cloudflare Workers AI, Llama 3.3 70B, no key). The worker rebuilds the facts from whitelists, so no free text reaches the model.

### Why not a fine-tuned LLM?

The work that decides quality is perception: landmarks, expression and identity. Specialised models trained on real data do that better than any LLM, and they run free in the visitor's browser:
- MediaPipe for landmarks;
- an AffectNet-trained CNN for the expression;
- a statistical face model fitted here on FairFace for identity.

A small fine-tuned LLM would need paid hosting and would read faces worse. The LLM's only job is to turn the measurements into words, and a large hosted model on a free tier does that better than a small tuned one.

## Validation

| Check | Result |
|---|---|
| JS face math vs an independent numpy implementation (5 FairFace faces) | max difference 1e-14; a caricature at 1× reproduces the photo exactly |
| Emotion network on FairFace faces with landmark crops | 95% Happiness when smile > 0.6; valence r = 0.79 with smile |
| int8-quantised network | 20% agreement with fp32, so it ships fp32 (16 MB) |
| 7 synthetic test selfies (joy, surprise, anger, sadness, disgust, neutral, smirk) | caricature read as the same emotion or more strongly; ambiguous disgust photo (anger 52 / disgust 32) became disgust 56% in the caricature |
| Camera flow (Chrome fake camera, iPhone 13 emulation) | live AU read-out, capture, result; no page errors |

```bash
node tools/test/test_facespace.mjs          # JS vs numpy (needs tools/.cache/ref_analysis.json)
node tools/test/test_worker.mjs             # worker logic with a fake AI + KV
node tools/test/run.mjs <imgDir>            # full pipeline in headless Chrome, writes tools/.cache/shots/
node tools/test/ui.mjs                      # landing + live camera flow
```

## Rebuilding the face model

```bash
cd tools && uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install mediapipe numpy pillow pyarrow onnx onnxruntime scipy
# FairFace parquet (CC BY 4.0) from huggingface.co/datasets/HuggingFaceM4/FairFace -> .cache/fairface/
python -I extract_landmarks.py ../models/face_landmarker.task .cache/fairface_landmarks.npz .cache/fairface/*.parquet
python -I fit_facespace.py .cache/fairface_landmarks.npz ../data .cache/diag
```

## Limitations

- **Faces signal; they don't confess.** Across studies, the textbook expression appears in about 22% of real emotional episodes (Barrett et al. 2019). The app says how people would likely *read* a face, never what someone feels.
- **Blendshape gaps.** MediaPipe never outputs `cheekSquint` or `noseSneer`, so AU6 is read together with AU7 and AU9 can't be measured. Contempt and disgust are rare in the data.
- **The expression model is linear.** It can't fully remove extreme expressions, so features those expressions move are left out of the "what makes you yours" list.
- **One photo only.** The neutral face is estimated statistically; Calder's method used a real neutral photo of the same person.
- **Licensing of the network.** The network's weights were trained on AffectNet, which is research-only. Fine for this non-commercial demo, but clear it before any commercial use.

## Credits

- FairFace: Kärkkäinen & Joo, WACV 2021 (CC BY 4.0).
- HSEmotion / EmotiEffLib: A. Savchenko (Apache-2.0).
- MediaPipe: Google (Apache-2.0).
- ONNX Runtime Web: Microsoft (MIT).
- Sample faces generated with Magnific; they are not real people.

Full reference list on the page (**How it works**).

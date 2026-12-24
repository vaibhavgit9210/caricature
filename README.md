# caricature

**A face reader that draws.** Take a photo with your phone's selfie or main camera, or your laptop's webcam, or upload one. The app:

1. finds 478 points on your face;
2. splits your face shape from your expression;
3. measures what is distinctive about you against **38,327 real faces**;
4. pushes your three most distinctive features the way a caricaturist would (by a share of the feature itself, not of its tiny statistical difference), makes the expression people read unmistakable, and gives you a big head on a small body;
5. **draws** that caricature from scratch: skull, jaw, ears, eyes, nose, mouth and clothes built as shapes from the landmarks, inked and shaded, and hair painted lock by lock. No pixel of the photo is copied;
6. when you tap **Paint it**, has the same caricature painted (FLUX.2 [klein] on Cloudflare Workers AI), from a brief built only from the measurements;
7. explains what your face is signalling, and measures the caricature and the painting the same way: how they read, and whether they are a caricature *of you*.

Live: **https://vaibhavkumar.is-a.dev/caricature/** · Everything is measured in the browser. The photo leaves it only when you tap Paint it: a 512-pixel copy goes to Workers AI (zero data retention) and nothing is stored.

![Caricature drawings with the photos they came from](og.jpg)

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
      │   caricature shape = photo + k_id·identity (PCA, top features pushed hardest) + k_ex·expression (capped)
      │                                  │
      │   + caricaturist's push: top 3 features by 28-50% of the feature (Classic), textbook cues of the read emotion
      │                                  │
      └─► person + hair segmenters ─► study: colours, hair outline and flow, creases, ears, beard, glasses, light
                                         │
                    TPS warp (+ bigger head, smaller body) ─► the drawing: every shape constructed on a 2D canvas
                                         │
           HSEmotion CNN (AffectNet) ◄───┼─► "how people would read it", photo vs the caricature (as a warped photo)
           FACS Action Units (from blendshapes) ─► the evidence, in muscles
                                         │  tap "Paint it"
                                         ▼
           worker/ /paint: brief from whitelisted phrases + warp + photo ─► FLUX.2 [klein] 4B
                                         │
           the painting, measured: skin colour put back (white-balanced on the eyes),
           same CNN (readability), same face space (likeness direction, distance from average)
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

### The caricaturist's push

Multiplying a face's difference from the average (Brennan's method, kept as the *Lab* preset) is true but invisible. Across the 38,327 faces a named feature varies by only 3–10% of its size (one standard deviation: jaw 2.8%, nose length 3.5%, mouth 4.2%, chin 7.1%, eye spacing 7.3%), so even a 97th-percentile nose is about 7% longer than average, and +50% of that difference changes the drawing by 3%. Artists push the feature itself (Richmond; the research brief behind this version). So, in `js/facespace.js` (`hooks`):

- **Which features:** the three most distinctive reliable ones, one per face region (eye openness never: wide eyes read as surprise).
- **How far:** at *Classic*, the first by 50% of the feature times `min(1, |z| / 1.5)` and at least 20%, the second and third by 28% × the same; each op scales that into its own geometry, with limits so a face keeps working. *Wild* roughly doubles it; the Features slider sets it.
- **In the measured direction**, through region-weighted moves of the landmarks: a longer nose pushes the mouth down and the chin gives back half (Richmond's string and pulleys), starting below the lower lids; close-set eyes slide in with their brows; a tapered jaw narrows to the chin; and so on.
- **The expression:** when the reading is clear, the caricature adds the read emotion's textbook movements (for anger: brows down, lids tightened, lips pressed), scaled by how clearly it wins, and movements that signal *other* emotions are pushed less. A caricaturist makes the reading unmistakable; the reading card measures whether it worked.

Two things went wrong on the way and are guarded against: stretching the nose from between the eyes opened the lower lids, and the caricature of a smile read as fear; and a longer face with a faint smile can still read as sad (see Limitations).

### The drawing

A warped photo looks like a filtered photo however good the measurements behind it, and so did tracing it: the first drawing filled the photo's own colour regions and inked their edges, which gave ragged outlines and flat faces. Since 24 Dec 2026 the face is *constructed*, the way an artist builds one up:

- **Study the photo once** (`js/study.js`): the colours of skin, hair, clothes, lips, irises (corrected for a dark photo by the whites of the eyes); the outline of the hair (MediaPipe's hair segmenter) and which way it falls, followed as locks; which creases the face has; the ears, a beard, glasses, the neckline, bared teeth; where the light comes from.
- **Build every shape** (`js/drawing.js`) from the exaggerated landmarks and those notes: a skull and jaw in one clean curve, ears, neck, shoulders and collar, eyes with lids, lashes, iris and glint, a nose modelled by its wings, tip and shadow side, lips, teeth and tongue, brows hair by hair. Skin gets soft light and shade, a blush and visible brush marks; the ink swells and thins.
- **Hair** is painted in three layers of locks, dark to light, along the way it grows in the photo, with strays past the outline. If the photo cuts the head off, the hair is domed over; hair that falls past the chin is redrawn as clean, tapering falls, whole behind a tucked ear.
- **Expression** is drawn, not only moved: the pushed emotion and the Action Units decide the frown, crow's feet, forehead lines, folds and how far the mouth opens. *Wild* goes on to remodel the whole head: a laugh swells the jaw and mouth, anger the brow, sadness the eyes, and what was measured as yours (a tapered jaw, a long face) is taken much further; the head tips and the neck and shoulders shrink under it.
- A brushed disc in the colour of the reading sits behind the head.

### The painter

A warped photo still looks like a filtered photo, however good the measurements behind it. Caricaturists *draw*. So when you tap **Paint it**, an image model repaints the warp, and the numbers stay in charge:

- **What it gets:** two JPEGs of 410×512, framed alike. One is the measured warp (the same caricature as the drawing), cut out onto paper. The other is your unexaggerated photo, as the likeness reference. It also gets a brief that `worker/worker.js` assembles from fixed phrases. The brief covers:
  - your three most distinctive features, one per face region (eye openness is left out because wide eyes read as surprise);
  - how to push the expression, from the emotion reading and the Action Units;
  - the skin colour measured on your cheeks.

  No free text from the page reaches the model.
- **How far it goes** follows the preset: *Lab* keeps every proportion, *Classic* pushes the same exaggerations a little further, *Wild* much further. Wild is closest to a hand-drawn caricature, but the likeness can drift.
- **The model:** FLUX.2 [klein] 4B on Workers AI, in oil paint by default (also gouache, ink & wash, pop art). It takes about 3 seconds and costs about 120 neurons a painting, so the 10,000-neuron free allowance covers about 70 a day. The worker allows 8 a day per visitor and 70 in total. The 9B model kept likeness somewhat better at 12 times the cost, and FLUX.2 [dev] costs about 50 times as much.
- **Skin colour is corrected.** Measured raw, every painting's skin came out 24–36 L* (CIELAB lightness) lighter than the photo's, even when the painter was told the hex colour. So the page measures the painting's skin at the same landmarks as the photo's and moves it back:
  - **Lightness** comes from the skin's luminance relative to the whites of the eyes, which works like a white balance. Without that, a fair face photographed in a dim room was darkened.
  - **Colour** is the photo's skin colour, minus the colour cast of its eye whites.
  - **Where:** pixels close to the painting's skin colour inside the person (segmentation mask) are shifted in CIELAB, so the painted shading survives. Scaling the RGB channels instead turned light areas orange.

  The page shows the before and after colours and says how much it changed.
- **The painting is then measured:** the same expression network gives its readability. Its landmarks go into the same face space, which gives two numbers:
  - how closely its face-shape direction matches yours, ranked against 4,000 other faces;
  - how much further from the average it sits.

  That pair is the textbook definition of a caricature (Benson & Perrett 1991).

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
| Paintings of 5 test faces (Classic, gouache) | face-shape direction closer to the photo's than 95–100% of 4,000 other faces; 1.2–1.9× as far from the average for 4 of 5 (surprise 1.0×). Laughter, anger and sadness read as strongly as the photo or more (happy 99 → 98%, angry 87 → 93%, sad 86 → 99%). Surprise reads as fear (60–73%), and a smirk as mixed |
| Skin colour, painter vs photo | raw: 24–36 L* lighter on every face. Judged against the eye whites: 11–22 L* too light on three faces, 8 too dark on a fair face in a dim room. All corrected |

Set `CHROME=/path/to/chrome` if Chrome is not in the usual place on a Mac.

```bash
node tools/test/test_facespace.mjs          # JS vs numpy (needs tools/.cache/ref_analysis.json)
node tools/test/test_worker.mjs             # worker logic with a fake AI + KV, /notes and /paint
node tools/test/run.mjs <imgDir>            # full pipeline in headless Chrome, writes tools/.cache/shots/
node tools/test/ui.mjs                      # landing, live camera flow, a sample with its painting
node tools/test/paint.mjs <imgDir> [name]   # real paintings via `wrangler dev` in worker/ (PAINTED=... reuses old ones)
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
- **The drawing simplifies.** Hats, headscarves and earrings are not drawn, hands in front of the face are ignored, and glasses are drawn as one plain frame when the photo clearly shows them.
- **A long face reads sad.** Pushing a long nose or chin makes the face longer, and the expression network reads long faces with a faint smile as sad, even when the drawing smiles. The reading card shows it when it happens.
- **The painter is a small model.** It can change how an expression reads: exaggerated surprise reads as fear, and a smirk comes out mixed or smiling. It can also age a face, and at Wild the likeness can drift. Every painting is a new random take, and the page measures each one rather than trusting it.
- **Free tier.** About 70 paintings a day for the whole site, then the page says so until midnight UTC. Workers Paid ($5 a month) lifts that at roughly $0.0013 a painting.

## Credits

- FairFace: Kärkkäinen & Joo, WACV 2021 (CC BY 4.0).
- HSEmotion / EmotiEffLib: A. Savchenko (Apache-2.0).
- MediaPipe (face landmarks, selfie and hair segmenters): Google (Apache-2.0). The library reports its own usage counts and timings to Google, without any image.
- ONNX Runtime Web: Microsoft (MIT).
- Painter: FLUX.2 [klein] 4B by Black Forest Labs, on Cloudflare Workers AI.
- Sample faces generated with Magnific; they are not real people.

Full reference list on the page (**How it works**).

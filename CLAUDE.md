# caricature

Selfie → caricature that exaggerates what is distinctive about the face (vs a balanced FairFace average) and amplifies the expression, then explains what the face signals (FACS AUs, AffectNet CNN, circumplex). On request an image model paints the measured warp ("Paint it"), and the painting is measured the same way (readability, face-space likeness, skin colour). Repo `vaibhavgit9210/caricature`, live at https://vaibhavkumar.is-a.dev/caricature/ (Pages from `gh-pages`: push BOTH `main` and `main:gh-pages`). No build step, no CDN: runtimes vendored in `vendor/`, models in `models/`.

## Files
- `index.html`: layout, CSS, science section with verified references, privacy text (the photo leaves the device only on Paint it), site-analytics beacon.
- `js/app.js`:
  - camera (facingMode flip, device picker on desktop, mirrored front cam), upload, samples;
  - pipeline, sliders and presets (identity/expression/head/focus: Lab 1.25/1.5/1.0/0 photo, Classic 1.6/1.8/1.3/1.5, Wild 2.2/2.4/1.5/3);
  - painting: `paintIt` sends two 410×512 JPEGs (style-4 cut-out of the warp, and the unexaggerated photo framed alike) + `paintFacts()`. `adoptPainting` finds the face in the painting, runs `matchSkin`, then classifies and `analyze`s it. `likeness()` ranks the painting's face-shape direction against the 4,000 sample faces. Shown in the "artist's brief" card. Presets map to painter strength: Lab → likeness, Classic → bold, Wild → wild;
  - insight cards, local notes and "Ask the AI".
- `js/facespace.js`: alignment (Horn), expression/pose/camera-distance removal, PCA identity, named features. `caricature()` has soft caps, `keepAnatomy` (lids keep 45% opening, lips never cross) and `focus` (extra push on the regions of the top-3 features, `regionBoost`). **Must mirror `tools/fit_facespace.py`**; `tools/test/test_facespace.mjs` checks parity against `tools/test/ref_analysis.py`.
- `js/emotion.js`: AU table (MediaPipe never outputs cheekSquint/noseSneer: AU6 read from eyeSquint, AU9 unmeasurable), EMFACS-style rules, clarity weights, ORT wrapper, `ruleWeight` (5–30%, more when the CNN is unsure).
- `js/warp.js`: TPS backward map on a 96×120 grid; head rings only above the jaw (lower rings smeared shoulders into "wings"); body `max(0.55, 1 - 0.75*(head-1))` plus a neck stretch; framing.
- `js/render.js`: WebGL2. Kuwahara + XDoG + silhouette once in photo space, then one mesh pass per change; styles 0 ink, 1 pop (emotion-coloured halftone), 2 pencil, 3 photo, 4 cut-out photo on paper (the painter's input); photo edges fade into paper.
- `data/facespace.{json,bin}`: built by `tools/extract_landmarks.py` + `tools/fit_facespace.py` from FairFace (50,055 faces detected, 38,327 used). `tools/.venv` and `tools/.cache` are gitignored.
- `worker/`: `caricature-brain` Cloudflare Worker (vaibhavpro9210 account) at https://caricature-brain.vaibhavpro9210.workers.dev, live since 16 Dec 2026. Deploy: `cd worker && npx wrangler@4.156.0 deploy` (a git push does not update it).
  - **POST `/notes`**: numbers only, whitelisted into facts, Workers AI cascade (Llama 3.3 70B first), 30/IP/day, 400/day.
  - **POST `/paint`**: multipart `warp` + `photo` (JPEG ≤ 512 px, checked) + `facts`. The prompt is assembled only from the `STYLES`/`PUSH`/`STRENGTH`/`EXPR`/`FAINT` tables. FLUX.2 [klein] 4B, 768×960. 8/IP/day, 70/day. Only the app's origin or localhost (403 otherwise).
  - **Storage and secrets:** binding `LIMITS` = KV namespace `CARICATURE_LIMITS` (the account's plain `LIMITS` namespace belongs to another worker: never share it). `IP_SALT` is a secret.
  - **Fallbacks:** the page falls back to built-in notes if the worker is down. The painter URL can be overridden with `?paintUrl=` only on a localhost page.
- `samples/`: 4 Magnific-generated faces (not real people), each with `*-painted.jpg` (painter output at Classic/gouache; skin uncorrected except `smirk`, whose raw file was lost) and its brief in `samples.json`. Clicking a sample adopts that painting without calling the painter.

## Gotchas
- Selfie perspective: without the camera-distance (kappa) correction, 6/7 test selfies came out "long, narrow face, 90%+". Keep it in both the fit and the app.
- The expression bases need the identity-covariate (alternating) fit; a plain regression made browDown point upwards.
- Over-amplifying a maxed-out grin reads as anger/fear: the 1.3 activation cap and the 0.6 clarity factor fix it. Clarity is off for Neutral or mixed readings.
- int8 quantisation breaks the emotion CNN (20% agreement): keep fp32.
- **Warp border:** the TPS frame border maps output → photo, so it needs the inverse transform. Use the head's scale near the head and the body's below the chin (`toPhoto`). Using the body's everywhere folded the spline into a band of forehead above the hair.
- **Image models lighten skin:** raw, by 24–36 L* on every test face, even when told the hex colour. `matchSkin` puts it back:
  - lightness from luminance relative to the eye whites (`scleraAt`), so a dim room does not darken a fair face (it did with raw colour);
  - colour shifted in CIELAB with the whites' cast removed. Per-channel RGB gains, or dividing by the whites' colour, gave orange skin;
  - only inside the person mask.
- **Painter prompt traps:**
  - negations backfire ("not a smile" makes smiles);
  - eye openness in the brief reads as surprise, so it is left out, as is more than one feature per region;
  - an open-mouthed laugh reads as surprise unless the corners go up;
  - exaggerated surprise still reads as fear.
- **Workers AI budget:** 10,000 neurons/day free, account-wide (every worker on the account). klein-4b costs ~120 a painting, klein-9b ~1,450, dev ~6,300. Prototyping on 16 Dec used ~8,000. `wrangler dev` uses the REMOTE AI binding (real neurons) but LOCAL KV: when the local 8/day limit trips, delete `worker/.wrangler/state/v3/kv`.
- Headless tests: `node tools/test/run.mjs <imgDir>` (hook `?demo=<url>&preset=&style=&pushes=1&norm=&id=&ex=&head=&focus=`), `node tools/test/ui.mjs` (fake camera y4m from `tools/.cache/fakecam.y4m`, recreate with ffmpeg; also a sample with its painting), `node tools/test/test_worker.mjs`, `node tools/test/paint.mjs <imgDir> [name]` (real paintings via `wrangler dev` on :8787, each costs neurons; `PAINTED='/path/{name}.jpg'` adopts existing ones for free), `node tools/test/live.mjs` (the live site, including one real "Ask the AI" call). puppeteer-core lives in `tools/test/node_modules` (`npm i` there).
- Notes prompt: when the page sends no reliable features, `facts()` says so outright. A prompt rule alone did not stop Llama inventing features ("your brows and jawline").
- Wrangler: use `npx wrangler@4.156.0` (newer 4.17x crashes on this machine's Node 23.1). When the login expires, `npx wrangler@4.156.0 login --device --browser=false` prints a code the user enters at dash.cloudflare.com/oauth2/device/verify in Brave (valid 5 minutes).

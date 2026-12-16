# caricature

Selfie → caricature that exaggerates what is distinctive about the face (vs a balanced FairFace average) and amplifies the expression, then explains what the face signals (FACS AUs, AffectNet CNN, circumplex) and measures readability (the same CNN on the caricature). Repo `vaibhavgit9210/caricature`, live at https://vaibhavkumar.is-a.dev/caricature/ (Pages from `gh-pages`: push BOTH `main` and `main:gh-pages`). No build step, no CDN: runtimes vendored in `vendor/`, models in `models/`.

## Files
- `index.html`: layout, CSS, science section with verified references, site-analytics beacon.
- `js/app.js`:
  - camera (facingMode flip, device picker on desktop, mirrored front cam), upload, samples;
  - pipeline, sliders and presets (Lab strength 1.25/1.5/1.0 photo, Classic 1.5/1.7/1.2, Wild 2.1/2.4/1.38);
  - insight cards, local notes and "Ask the AI".
- `js/facespace.js`: alignment (Horn), expression/pose/camera-distance removal, PCA identity, named features, `caricature()` with soft caps + `keepAnatomy` (lids keep 45% opening, lips never cross). **Must mirror `tools/fit_facespace.py`**; `tools/test/test_facespace.mjs` checks parity against `tools/test/ref_analysis.py`.
- `js/emotion.js`: AU table (MediaPipe never outputs cheekSquint/noseSneer: AU6 read from eyeSquint, AU9 unmeasurable), EMFACS-style rules, clarity weights, ORT wrapper, `ruleWeight` (5–30%, more when the CNN is unsure).
- `js/warp.js`: TPS backward map on a 96×120 grid; head rings only above the jaw (lower rings smeared shoulders into "wings"); body shrink `1 - 0.3*(head-1)`; framing.
- `js/render.js`: WebGL2. Kuwahara + XDoG + silhouette once in photo space, then one mesh pass per change; styles 0 ink, 1 pop (emotion-coloured halftone), 2 pencil, 3 photo; photo edges fade into paper.
- `data/facespace.{json,bin}`: built by `tools/extract_landmarks.py` + `tools/fit_facespace.py` from FairFace (50,055 faces detected, 38,327 used). `tools/.venv` and `tools/.cache` are gitignored.
- `worker/`: `caricature-brain` Cloudflare Worker (vaibhavpro9210 account), live at https://caricature-brain.vaibhavpro9210.workers.dev since 16 Dec 2026. POST `/notes` with numbers only, whitelisted into facts, Workers AI cascade (Llama 3.3 70B first). Binding `LIMITS` = KV namespace `CARICATURE_LIMITS` (the account's plain `LIMITS` namespace belongs to another worker: never share it), 30/IP/day, 400 global/day; `IP_SALT` is a secret. `NOTES_URL` in `js/app.js` points at it; the page falls back to built-in notes if it is down. Deploy: `cd worker && npx wrangler@4.156.0 deploy` (a git push does not update it).
- `samples/`: 4 Magnific-generated faces (not real people) + `samples.json`.

## Gotchas
- Selfie perspective: without the camera-distance (kappa) correction, 6/7 test selfies came out "long, narrow face, 90%+". Keep it in both the fit and the app.
- The expression bases need the identity-covariate (alternating) fit; a plain regression made browDown point upwards.
- Over-amplifying a maxed-out grin reads as anger/fear: the 1.3 activation cap and the 0.6 clarity factor fix it. Clarity is off for Neutral or mixed readings.
- int8 quantisation breaks the emotion CNN (20% agreement): keep fp32.
- Headless tests: `node tools/test/run.mjs <imgDir>` (hook `?demo=<url>&preset=&style=&pushes=1&norm=`), `node tools/test/ui.mjs` (fake camera y4m from `tools/.cache/fakecam.y4m`, recreate with ffmpeg), `node tools/test/test_worker.mjs`, `node tools/test/live.mjs` (the live site, including one real "Ask the AI" call). puppeteer-core lives in `tools/test/node_modules` (`npm i` there).
- Notes prompt: when the page sends no reliable features, `facts()` says so outright. A prompt rule alone did not stop Llama inventing features ("your brows and jawline").
- Wrangler: use `npx wrangler@4.156.0` (newer 4.17x crashes on this machine's Node 23.1). When the login expires, `npx wrangler@4.156.0 login --device --browser=false` prints a code the user enters at dash.cloudflare.com/oauth2/device/verify in Brave (valid 5 minutes).

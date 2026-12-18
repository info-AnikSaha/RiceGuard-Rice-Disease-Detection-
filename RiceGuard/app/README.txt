RiceGuard (Rice Disease Detection)
=====================================================

WHAT IT IS
  A single-page web app that runs the RiceGuard model entirely in the
  browser. No server, no upload, no internet needed after first load.
  Model: MobileNetV2, config C2_modaug, 13 rice classes + a 14th
  "not rice" class, with open-set rejection and a CAM bounding box.

HOSTING ON NETLIFY (drag and drop — easiest)
  1. Unzip this folder.
  2. Go to https://app.netlify.com/drop
  3. Drag the WHOLE unzipped folder onto the page.
  4. Netlify gives you a URL in a few seconds. Done.
  The site is static; netlify.toml is already included and sets the
  right content types and caching for the model and WASM files.

HOSTING VIA GITHUB (if you want a repo)
  1. Push this folder to a GitHub repo.
  2. Netlify -> Add new site -> Import an existing project.
  3. Build command: leave empty.  Publish directory: /
  Note: riceguard.onnx is 8.6 MB, under GitHub's 100 MB limit, so a
  plain git push works (no Git LFS needed).

RUNNING IT LOCALLY
  Do NOT open index.html by double-clicking (file:// blocks fetch).
  Run a local server from this folder instead:
      python3 -m http.server 8000
  then open http://localhost:8000

FILES
  index.html              the whole app (UI + decision rule + CAM box)
  web/riceguard.onnx      the model, float32, 8.6 MB
  web/model_meta.json     classes, temperature T, thresholds
  lib/                    ONNX Runtime Web, bundled locally (offline)
  netlify.toml            content types + caching

THE DECISION RULE (same as the notebook)
  p  = softmax(logits / T)
  rice = 1 - p[13]
  rice < t_rice            -> "this is not a rice leaf"
  pk = softmax(logits[:13] / T)
  max(pk) < t_conf         -> "not sure, ask an expert"
  otherwise                -> show argmax(pk) + CAM box

  T = 2.2916, t_rice = 0.99804, t_conf = 0.83739

WHY FLOAT32 AND NOT THE SMALLER INT8 FILE
  t_rice is 0.998, which is extremely tight. On a 1132-image check the
  float32 ONNX matched the original Keras model exactly (max logit
  difference 0.0000, 100% decision agreement), while both int8 versions
  flipped a decision. Correctness was chosen over the smaller download;
  the file is cached by the browser after the first visit.

LIMITS — PLEASE READ
  - Advice is generic. Always confirm with the Upazila Agriculture Officer.
  - Bacterial leaf blight is weak outside the training domain
    (0.6% recall on the Rimi set). Treat a BLB "no" as unreliable.
  - The app refuses images it does not recognise as rice; that is on
    purpose, and it will sometimes refuse real rice photos too.

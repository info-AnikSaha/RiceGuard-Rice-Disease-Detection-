<div align="center">

<img src="assets/hero.svg" alt="RiceGuard — Leakage-Free Benchmarking and Open-Set Rejection for Bangladeshi Rice Fields" width="100%"/>

<a href="https://ricegaurd.netlify.app/">
<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=21&duration=2800&pause=700&color=00C7B7&center=true&vCenter=true&width=780&height=50&lines=%F0%9F%94%8D+It+audits+before+it+trains;%F0%9F%9A%AB+It+can+say+%22this+is+not+a+rice+leaf%22;%F0%9F%A4%94+It+can+say+%22I+am+not+sure%22;%F0%9F%93%8D+It+shows+the+region+it+used+to+decide;%F0%9F%93%B1+Runs+offline+%E2%80%94+nothing+is+uploaded" alt="Typing animation"/>
</a>

<br/><br/>

<p>
<a href="https://ricegaurd.netlify.app/"><img src="https://img.shields.io/badge/%E2%96%B6_Live_Demo-ricegaurd.netlify.app-00C7B7?style=for-the-badge&logo=netlify&logoColor=white" alt="Live demo"/></a>
<a href="docs/RiceGuard_Report.pdf"><img src="https://img.shields.io/badge/Report-PDF-B31B1B?style=for-the-badge&logo=adobeacrobatreader&logoColor=white" alt="Report"/></a>
<a href="docs/RiceGuard_Presentation.pdf"><img src="https://img.shields.io/badge/Slides-PDF-D24726?style=for-the-badge&logo=microsoftpowerpoint&logoColor=white" alt="Slides"/></a>
</p>

<p>
<img src="https://img.shields.io/badge/Python-3.11-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python"/>
<img src="https://img.shields.io/badge/TensorFlow-2.21-FF6F00?style=flat-square&logo=tensorflow&logoColor=white" alt="TensorFlow"/>
<img src="https://img.shields.io/badge/ONNX_Runtime-Web-005CED?style=flat-square&logo=onnx&logoColor=white" alt="ONNX Runtime Web"/>
<img src="https://img.shields.io/badge/params-2.28M-success?style=flat-square" alt="Parameters"/>
<img src="https://img.shields.io/badge/int8-2.44_MB-success?style=flat-square" alt="Quantised size"/>
<img src="https://img.shields.io/badge/license-MIT-blue?style=flat-square" alt="MIT licence"/>
</p>

<p>
<a href="https://github.com/info-AnikSaha/RiceGuard-Rice-Disease-Detection-/stargazers"><img src="https://img.shields.io/github/stars/info-AnikSaha/RiceGuard-Rice-Disease-Detection-?style=flat-square&logo=github" alt="Stars"/></a>
<a href="https://github.com/info-AnikSaha/RiceGuard-Rice-Disease-Detection-/commits"><img src="https://img.shields.io/github/last-commit/info-AnikSaha/RiceGuard-Rice-Disease-Detection-?style=flat-square" alt="Last commit"/></a>
<a href="https://github.com/info-AnikSaha/RiceGuard-Rice-Disease-Detection-"><img src="https://img.shields.io/github/repo-size/info-AnikSaha/RiceGuard-Rice-Disease-Detection-?style=flat-square" alt="Repository size"/></a>
</p>

</div>

<img src="assets/divider.svg" width="100%" alt=""/>

<div align="center">
<img src="assets/stats.svg" alt="Key numbers: 39.5% leakage, 95.68 to 92.04 accuracy, 8.9% to 0.05% confident nonsense, 99.9% non-rice rejected" width="100%"/>
</div>

<br/>

> ### 💡 In one paragraph
>
> Lightweight rice-disease models routinely report **95 %+** accuracy. We audited one of them and found that **39.5 % of its test images have a near-duplicate in its own training set**. On a leakage-free split the same recipe scores **92.04 %**, not 95.68 %. We then rebuilt the system so that it can say *"this is not a rice leaf"* and *"I am not sure"* — which cut confident misdiagnosis of non-rice photos from **8.9 % to 0.05 %** — and shipped it as an **offline web app** that shows the region it used to decide.

<img src="assets/divider.svg" width="100%" alt=""/>

### 🧭 Contents

<div align="center">

[🌱 Why](#-why-this-exists) &nbsp;·&nbsp; [📊 Results](#-headline-results) &nbsp;·&nbsp; [🔬 Findings](#-four-findings) &nbsp;·&nbsp; [⚖️ Decision](#%EF%B8%8F-how-the-decision-is-made) &nbsp;·&nbsp; [📱 App](#-the-app) &nbsp;·&nbsp; [🗂️ Layout](#%EF%B8%8F-repository-layout) &nbsp;·&nbsp; [🗃️ Datasets](#%EF%B8%8F-datasets) &nbsp;·&nbsp; [📦 Models](#-models) &nbsp;·&nbsp; [⚠️ Limits](#%EF%B8%8F-what-does-not-work--read-this) &nbsp;·&nbsp; [🔁 Reproduce](#-reproducing) &nbsp;·&nbsp; [🎓 Course](#-course)

</div>

<img src="assets/divider.svg" width="100%" alt=""/>

## 🌱 Why this exists

We built a rice-disease app, deployed it, and watched it confidently diagnose a photograph of a brick.

That bug became the project. A softmax over 13 diseases has no way to say *none of these*, and the benchmark we trusted had a large fraction of its test set duplicated in training. Four things follow from fixing those two problems.

<div align="center">
<img src="assets/fig0_architecture.png" alt="RiceGuard architecture" width="88%"/>
<br/>
<sub>One backbone, two heads: fourteen logits for the decision, and a class-activation map over the same features for the explanation.</sub>
</div>

<br/>

<table>
<tr>
<td width="50%" valign="top">

<h3>🔍 It audits before it trains</h3>
<p>Perceptual hashing plus union&ndash;find finds near-duplicate groups, and every split is <b>group-aware and asserted in code</b>. No image's twin can sit on the other side of the split.</p>

</td>
<td width="50%" valign="top">

<h3>🚫 It can refuse</h3>
<p>A 14th <i>not rice</i> class with outlier exposure, energy-bounded fine-tuning and two calibrated thresholds. Show it a flower and it says so.</p>

</td>
</tr>
<tr>
<td width="50%" valign="top">

<h3>🔥 Its explanation is tested</h3>
<p>An <b>exact</b> class-activation map &mdash; no gradients &mdash; verified by a deletion test with a bootstrap confidence interval, not just a pretty heat map.</p>

</td>
<td width="50%" valign="top">

<h3>📱 It actually ships</h3>
<p>An 8.6 MB ONNX graph running in the browser with <b>no server and no upload</b>. The photograph never leaves the phone.</p>

</td>
</tr>
</table>

<img src="assets/divider.svg" width="100%" alt=""/>

## 📊 Headline results

| Test set | n | Accuracy | **Accuracy when it answers** | Declines |
|:--|--:|--:|--:|--:|
| 🌾 Paddy Doctor | 1,015 | 93.50 % | **98.36 %** | 15.8 % |
| 🇧🇩 RiceLeafBD *(Bangladeshi field)* | 3,913 | 82.78 % | **93.17 %** | 30.8 % |
| 📷 Rimi *(unseen camera, held out)* | 1,432 | 42.95 % | 66.08 % | 84.1 % |
| 🌸 Non-rice *(6,000 images)* | 6,000 | — | — | **99.9 % rejected** |

<sub>The system may answer <i>"not sure"</i> or <i>"not a rice leaf"</i>. The bolded column is what a farmer actually experiences.</sub>

<img src="assets/divider.svg" width="100%" alt=""/>

## 🔬 Four findings

<details open>
<summary><b>1 &nbsp;·&nbsp; 🧬 Near-duplicate leakage inflates the published number by 3.61 points</b></summary>

<br/>

| Protocol | Accuracy |
|:--|--:|
| Reported in the base paper | 95.68 % |
| Our rerun, random split | 95.65 ± 0.40 % |
| Our rerun, **leakage-free split** | **92.04 ± 0.90 %** |

**Δ = −3.61 pp**, bootstrap 95 % CI `[2.41, 4.85]`.

Within the random split the mechanism is visible directly: test images **with** a twin in training score **98.4 %**, those without score **94.0 %**.

<img src="assets/fig2_leakage.png" width="540"/>

</details>

<details>
<summary><b>2 &nbsp;·&nbsp; 🏁 The proposed attention module loses to a plain pretrained backbone</b></summary>

<br/>

| Backbone | Params | MACs | int8 | Accuracy (3 seeds) |
|:--|--:|--:|--:|--:|
| LiSA-MobileNetV2 *(base paper)* | 0.58 M | — | 0.71 MB | 92.04 ± 0.90 |
| MobileNetV3-Small | 0.95 M | 54.9 M | 1.13 MB | 91.93 ± 1.11 |
| **MobileNetV2 (pretrained)** | 2.28 M | 299.5 M | 2.54 MB | **93.99 ± 1.38** |
| MobileNetV3-Large | 3.01 M | 214.1 M | 3.31 MB | 93.79 |
| EfficientNet-B0 | 4.07 M | 384.6 M | 4.58 MB | 94.48 |

A stock ImageNet-pretrained MobileNetV2 beats the baseline by **1.95 pp**, CI `[0.66, 3.26]`. The base paper never compared against a pretrained network of similar size.

</details>

<details>
<summary><b>3 &nbsp;·&nbsp; 🛡️ Open-set rejection removes confident nonsense</b></summary>

<br/>

<img src="assets/fig4_nonrice.png" width="100%"/>

| Model | Non-rice images given a confident disease label |
|:--|--:|
| LiSA, closed-set | 44.0 % |
| EfficientNet-B0, closed-set | 22.8 % |
| MobileNetV2, closed-set | 7.9 % |
| **RiceGuard** | **0.05 %** |

Rejection AUROC **95.77 → 99.98**, with **no** loss of accuracy on rice.

</details>

<details>
<summary><b>4 &nbsp;·&nbsp; 💥 Augmentation strength — not extra data — caused a 16-point collapse</b></summary>

<br/>

<img src="assets/fig13_ablation.png" width="480"/>

| Training data | Augmentation | Paddy | RiceLeafBD | Rimi |
|:--|:--|--:|--:|--:|
| Paddy only | paper | 91.3 | 23.9 | — |
| Paddy + RiceLeafBD | paper | 91.76 | 82.43 | 32.1 |
| All four datasets | **strong** | 75.17 | 71.86 | 35.4 |
| Paddy + RiceLeafBD | **moderate** | **93.50** | **82.78** | **42.95** |

Vertical flips and aggressive crops destroy the spatial cue that distinguishes lesion types — a lesion's position relative to the midrib is informative.

</details>

<img src="assets/divider.svg" width="100%" alt=""/>

## ⚖️ How the decision is made

<div align="center">
<img src="assets/decision_anim.svg" alt="Animated three-way decision rule: not a rice leaf, not sure, or disease with confidence and bounding box" width="100%"/>
</div>

<br/>

```text
p     = softmax(logits / T)                    T       = 2.2916
rice  = 1 − p[not_rice]                        t_rice  = 0.9980
                                               t_conf  = 0.8374

rice < t_rice            →  "this is not a rice leaf"
max(p[:13]) < t_conf     →  "not sure, retake the photo"
otherwise                →  disease name + confidence + bounding box
```

Both thresholds are fitted on **validation data only** — `t_rice` at 95 % TPR, `t_conf` at 97 % selective accuracy with at least 80 % coverage. Temperature scaling leaves every prediction unchanged and only makes the confidences mean what they say: expected calibration error after scaling is **2.2 %**.

<div align="center">
<img src="assets/fig10_coverage_calibration.png" width="100%"/>
<br/>
<sub>Coverage–accuracy trade-off and reliability diagram. Lowering <code>t_conf</code> moves along the curve towards full coverage, so the operating point is a deployment choice, not a property of the model.</sub>
</div>

### 🎯 Is the box real?

<img src="assets/fig11_cam_boxes.png" width="100%"/>

A deletion test on 266 images: blurring the CAM box costs **0.732** confidence, blurring a random box of the same size costs **0.588**. Paired difference **0.144**, 95 % CI `[0.113, 0.178]` — it excludes zero, so the region is load-bearing rather than decorative.

<img src="assets/divider.svg" width="100%" alt=""/>

## 📱 The app

<div align="center">
<img src="assets/app_answer.png" width="265"/>&nbsp;&nbsp;&nbsp;&nbsp;<img src="assets/app_reject.png" width="265"/>
<br/>
<sub><b>Left:</b> disease, confidence and the region used &nbsp;·&nbsp; <b>Right:</b> refusing an image it does not recognise</sub>
<br/><br/>
<a href="https://ricegaurd.netlify.app/">
<img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=700&size=20&duration=2200&pause=600&color=2E7D32&center=true&vCenter=true&width=420&height=40&lines=%E2%96%B6+Try+it+live;%E2%96%B6+No+install%2C+no+upload;%E2%96%B6+Bangla+%26+English" alt="Try it live"/>
</a>
</div>

<br/>

Or run it yourself:

```bash
git clone https://github.com/info-AnikSaha/RiceGuard-Rice-Disease-Detection-.git
cd RiceGuard-Rice-Disease-Detection-/app
python3 -m http.server 8000     # then open http://localhost:8000
```

> **Note** — opening `index.html` by double-clicking will not work; `file://` blocks the model fetch.

🇧🇩 Bangla and English · ✈️ works offline after the first load · 🔒 nothing is uploaded.

### 🌐 Project page

`index.html` in the repository root is a **single self-contained page** — every style inline, every figure embedded, no external request of any kind. Open it straight from disk, or turn on *Settings → Pages → Deploy from branch* to serve it at `https://info-aniksaha.github.io/RiceGuard-Rice-Disease-Detection-/`.

<img src="assets/divider.svg" width="100%" alt=""/>

## 🗂️ Repository layout

```
RiceGuard/
├── notebooks/        Kaggle notebooks, in execution order
│   ├── 01_data_audit.ipynb                 duplicate groups, leakage-free splits
│   ├── 02a_baseline_reproduction.ipynb     base paper under both protocols
│   ├── 02b_backbone_comparison.ipynb       five backbones, one recipe, three seeds
│   ├── 03_open_set_and_calibration.ipynb   not-rice class, T, both thresholds
│   ├── 04_generalisation_and_cam.ipynb     external sets, CAM, deletion test
│   └── 05_ablation_and_final_model.ipynb   augmentation ablation, final export
├── app/              offline web application (HTML + ONNX Runtime Web)
├── models/           float32 ONNX, int8 TFLite, calibration constants
├── results/          every CSV and figure produced by the notebooks
├── docs/             report and slides
└── assets/           images used by this README
```

Each notebook reads the previous one's output as a Kaggle input dataset, and every notebook **asserts that a GPU is attached** before training — a silent CPU fallback once cost us ten hours.

<img src="assets/divider.svg" width="100%" alt=""/>

## 🗃️ Datasets

| Dataset | Images | Role |
|:--|--:|:--|
| [Paddy Doctor](https://www.kaggle.com/competitions/paddy-disease-classification) | 10,407 | Train / val / test — the base paper's dataset |
| [RiceLeafBD](https://data.mendeley.com/datasets/kx9rx8p2mz) | 9,769 | Train / val / test — Bangladeshi field data |
| [Dhan-Shomadhan](https://arxiv.org/abs/2309.07515) | 762 | Ablation arm |
| Sethy et al. | 5,932 | Ablation arm + external test |
| RiceLeafBD-Rimi | 1,432 | **External test only** — unseen smartphone |
| Cassava · DeepWeeds · Caltech-101 | 3,600 | Outlier exposure |
| DTD · Flowers-102 · [PlantDoc](https://github.com/pratikkayal/PlantDoc-Dataset) | 6,000 | Rejection test — never seen in training |

<img src="assets/divider.svg" width="100%" alt=""/>

## 📦 Models

| File | Size | Notes |
|:--|--:|:--|
| `models/riceguard_float32.onnx` | 8.6 MB | **Deployed.** Reproduces the trained logits exactly |
| `models/riceguard_int8.tflite` | 2.4 MB | Used for the size and latency measurements |
| `models/model_meta.json` | — | 13 classes + `not_rice`, `T`, `t_rice`, `t_conf` |

<details>
<summary><b>❓ Why ship the larger float32 model?</b></summary>

<br/>

Because `t_rice = 0.998` sits very close to 1, a small logit perturbation moves the rice score across the threshold. Over 1,132 images:

| Build | Max logit diff vs Keras | Decision agreement |
|:--|--:|--:|
| **float32 ONNX** | **0.0000** | **100 %** |
| int8 ONNX | 4.53 | 99.91 % |
| int8 TFLite | 1.41 | 99.91 % |

Where a calibrated threshold is this close to a probability bound, quantisation error stops being a rounding detail and becomes a change in behaviour. The browser caches the model after the first load, so the size is paid once.

</details>

<img src="assets/divider.svg" width="100%" alt=""/>

## ⚠️ What does *not* work — read this

We report the failures as plainly as the wins.

| | Problem | Evidence |
|:--|:--|:--|
| 🔴 | **Bacterial leaf blight does not transfer** | 82.6 % recall on Paddy Doctor → **0.6 %** on an unseen camera (3.9 % even with a restricted argmax) |
| 🔴 | **Rejection is too aggressive outside the training regions** | 78 % of *genuine* rice photographs refused on the external smartphone set |
| 🟡 | **One ablation arm was never run** | The GPU quota ran out before the fourth configuration |
| 🟡 | **Label noise bounds the ceiling** | 187 near-duplicate pairs in Paddy Doctor carry *conflicting* labels |
| 🟡 | **No photographs of our own** | The deployment condition is tested by proxy, through a published smartphone dataset |

Three suspicions we held about the base paper were tested and **rejected**: the 95.68 % figure does reproduce, oversampling has no measurable effect, and the released checkpoint is genuinely trained (98.49 %).

<img src="assets/divider.svg" width="100%" alt=""/>

## 🔁 Reproducing

The notebooks were run on Kaggle with 2 × NVIDIA T4 and are committed **with their outputs**, so every number in the report can be checked without re-running anything.

To re-run, open them on Kaggle in order and attach the previous notebook's output as an input dataset:

```
01_data_audit  →  02a / 02b  →  03_open_set  →  04_generalisation  →  05_ablation
```

```bash
pip install -r requirements.txt   # for local inspection of the exported models
```

<img src="assets/divider.svg" width="100%" alt=""/>

## 🎓 Course

<div align="center">

**CSE475 — Machine Learning**

Department of Computer Science and Engineering, East West University, Dhaka

</div>

---

## 📝 Citation

```bibtex
@misc{riceguard2026,
  title  = {RiceGuard: Leakage-Free Benchmarking and Open-Set Rejection
            for Bangladeshi Rice Fields},
  year   = {2026},
  note   = {CSE475 Mini Project, Department of CSE, East West University, Dhaka.
            Live demo: https://ricegaurd.netlify.app/},
  url    = {https://github.com/info-AnikSaha/RiceGuard-Rice-Disease-Detection-}
}
```

**Base paper.** Xu et al., *LiSA-MobileNetV2*, Frontiers in Plant Science, 2025. [doi:10.3389/fpls.2025.1619365](https://doi.org/10.3389/fpls.2025.1619365)

<br/>

<div align="center">

**MIT licensed** · Datasets remain under their original licences

<sub>⚕️ Research code. Any diagnosis should be confirmed with your Upazila Agriculture Officer.</sub>

<img src="https://capsule-render.vercel.app/api?type=waving&color=0:00C7B7,100:2E7D32&height=130&section=footer&animation=fadeIn" width="100%" alt=""/>

</div>

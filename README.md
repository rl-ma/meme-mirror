<p align="center">
  <img src="./assets/readme/hero.svg" width="100%" alt="meme-mirror: real-time facial expression and hand-pose meme matcher">
</p>

<h3 align="center">Make a face at your webcam, summon the matching internet meme</h3>

<p align="center">
  Real-time deep learning pose matching running 24/7 — 100% in your browser via ONNX.<br>
  <a href="https://rl-ma-meme-mirror.hf.space"><strong>Live Web App</strong></a> · <a href="https://huggingface.co/spaces/rl-ma/meme-mirror">Hugging Face Space</a> · <a href="https://colab.research.google.com/github/rl-ma/meme-mirror/blob/main/MGSC673_Meme_Driven_IDE.ipynb">Open Notebook in Colab</a>
</p>

<br>

<p align="center">
  <img src="./assets/readme/section-what.svg" width="100%" alt="01 What it does: live webcam pose in, instant side-by-side meme match out">
</p>

- **Zero-install browser inference.** Runs locally on your device via ONNX Runtime Web — webcam frames never leave your laptop.
- **Zero false triggers while working.** Trained with a dedicated `neutral` coding posture class, reaching **`100.00%` unseen-session accuracy** and **`0.00%` Neutral False-Trigger Rate**.
- **Two deep learning paradigms head-to-head.** Benchmarks end-to-end CNN transfer learning (`ResNet-50` / `ResNet-18` + Grad-CAM) against lightweight geometric landmark networks (`0.28 MB` PyTorch MLP & temporal LSTM).
- **Zero-leakage evaluation.** All splits are strictly session-disjoint across `1,744` balanced webcam frames and `8` classes so the model cannot memorize lighting or background.

<br>

<p align="center">
  <img src="./assets/readme/section-how.svg" width="100%" alt="02 How it works: ResNet transfer learning vs 104-dim MediaPipe landmarks">
</p>

1. **Capture multi-session poses.** Record `1,744` balanced frames across `8` classes (`neutral` + `7` iconic meme poses) across separate sessions to isolate generalization from background cues.
2. **Solution 1 — Image Transfer Learning (`ResNet-50` & `ResNet-18`).** Fine-tune pretrained CNN backbones directly on `224×224` RGB frames with **Grad-CAM** explainability overlays — achieving `100.00%` unseen-session accuracy.
3. **Solution 2 — Geometric Landmarks (`MLP` & `LSTM`).** Extract `104`-dim scale- and background-invariant 3D MediaPipe facial blendshapes + hand-to-face geometry, classifying with a `0.28 MB` PyTorch MLP (`96.83%` tuned accuracy) and a 2-layer temporal LSTM.
4. **Export to ONNX & deploy.** Ship quantized browser inference to Hugging Face Spaces alongside a local Cover Flow webcam demo (`Apple MPS / CUDA / CPU`).

<br>

<p align="center">
  <img src="./assets/readme/section-start.svg" width="100%" alt="03 Get started: try it live in your browser, or run locally on MPS or CUDA">
</p>

### Option 1 · Try it live (zero install)

Open [**rl-ma-meme-mirror.hf.space**](https://rl-ma-meme-mirror.hf.space) and allow webcam access.

### Option 2 · Run locally or record your own poses

```bash
git clone https://github.com/rl-ma/meme-mirror.git
cd meme-mirror
pip install -r requirements.txt

# Launch the local Cover Flow webcam demo (Apple MPS / CUDA / CPU)
python src/demo_web_app.py

# Optional: record 3 fresh webcam sessions per pose (~2 min, zero-leakage splits)
python src/collect_poses_web.py

# Optional: run the full 5-experiment GPU ablation suite (19 runs on Colab L4/A100)
python colab_run_a100.py
```

<details>
<summary><strong>Target meme classes (8 classes)</strong></summary>
<br>

| ID | File | Meme Displayed | Target Webcam Pose / Expression |
| :---: | :--- | :--- | :--- |
| `0` | *(none)* | **Neutral** | Normal coding posture / relaxed face |
| `1` | [`black-guy-pointing-at-head.png`](Memes/black-guy-pointing-at-head.png) | **Roll Safe** | Index finger pointing to temple + smirk |
| `2` | [`cat.webp`](Memes/cat.webp) | **Woman Yelling at a Cat** | Finger pointing forward/side + yelling open mouth |
| `3` | [`clarkson.jpg`](Memes/clarkson.jpg) | **Jeremy Clarkson** | Wide-open shocked/grimace mouth + squinting |
| `4` | [`eminem.jpeg`](Memes/eminem.jpeg) | **Eminem Throwing** | Hand reaching/throwing forward toward camera |
| `5` | [`red-angry-bird.webp`](Memes/red-angry-bird.webp) | **Angry Bird Ear** | Hand cupped behind ear (listening pose) |
| `6` | [`shock.webp`](Memes/shock.webp) | **Disintegrating Emoji** | Both hands raised up + screaming mouth + eyes closed |
| `7` | [`shocked-black-guy.jpg`](Memes/shocked-black-guy.jpg) | **Shocked Black Guy** | Both hands on sides/back of head + wide eyes + jaw dropped |

</details>

<details>
<summary><strong>Files &amp; inspiration</strong></summary>
<br>

```text
MGSC673_Meme_Driven_IDE.ipynb   master submission notebook (Colab-ready)
MGSC673_Final_Report.pdf        compiled final report (+ .html)
src/demo_web_app.py             local Cover Flow + webcam inference app
src/collect_poses_web.py        multi-session zero-leakage pose collector
colab_run_a100.py               full 5-experiment GPU ablation suite (19 runs)
hf_space/                       24/7 in-browser ONNX Hugging Face Space deployment
Memes/                          target meme asset library
results/                        saved metrics, Grad-CAM visuals & checkpoints
```

Inspired by [this Instagram Reel](https://www.instagram.com/reel/Ddm5NJHvjQU/?rpxt=MTR3NWJjd2htemNpMw==) and open-source webcam-to-meme projects (`razancodes/emote-meme`, `kristelTech/make_me_a_meme`, `reinesana/MeowCV`).

</details>

<br>

<p align="center">
  MGSC 673 · McGill Desautels MMA · Individual Deep Learning Project (Ruilei Ma)
</p>

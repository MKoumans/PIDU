---
title: PIDU live demo
emoji: 🔬
colorFrom: blue
colorTo: gray
sdk: gradio
sdk_version: 6.30.0
python_version: "3.13"
app_file: app.py
license: mit
models:
  - MKoumans/pidu-optical-parameter-extraction
datasets:
  - MKoumans/pidu-data
short_description: Live PIDU inference on simulated optical spectra
---

# PIDU Live Demo

Interactive Gradio demo for [Physics-infused Deep Unfolding (PIDU)](https://github.com/MKoumans/PIDU). Pick a simulated optical spectrum and inspect how the released PIDU model refines its Drude-Lorentz parameter fit across three unfolding stages (runs on CPU).

## Run locally

From the repository root:

```bash
pip install gradio
python hf-space/app.py
```

Checkpoints and test spectra are downloaded automatically from Hugging Face on startup.

## Deploy to Hugging Face Spaces

Create a Gradio Space (e.g. `MKoumans/pidu-demo`) and push the files in `hf-space/`:

```bash
git clone https://huggingface.co/spaces/MKoumans/pidu-demo
cp hf-space/{app.py,requirements.txt,README.md} pidu-demo/
cd pidu-demo && git add . && git commit -m "Deploy PIDU demo" && git push
```

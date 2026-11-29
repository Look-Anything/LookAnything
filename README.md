<div align="center">

<img src="assets/logo.png" alt="LookAnything logo" width="260">

<h3>A Foundation Model for Holistic Gaze Following</h3>

<p><strong>Jiayu Tang</strong><sup>1,2,*</sup> · <strong>Yuchen Zhou</strong><sup>2,*,†</sup> · Hongsheng Wu<sup>3</sup> · Hanjing Ye<sup>2</sup> · Ke Huang<sup>4</sup><br>
Cheng Wang<sup>1</sup> · Yuqin Dai<sup>5</sup> · Yufei Huang<sup>2</sup> · Yonggen Ling<sup>2</sup> · <strong>Chao Gou</strong><sup>1,†</sup></p>

<p><sup>1</sup>Sun Yat-Sen University · <sup>2</sup>Tencent Robotics X · <sup>3</sup>Futian Laboratory<br>
<sup>4</sup>Hong Kong Polytechnic University · <sup>5</sup>Tsinghua University<br>
<sup>*</sup>Equal contribution · <sup>†</sup>Corresponding authors</p>

<p>
  <a href="https://look-anything.github.io/"><img src="https://img.shields.io/badge/Project-Page-8A2BE2?style=flat&amp;labelColor=555" alt="Project Page" height="28"></a>
  <a href="https://arxiv.org/abs/2611.32351"><img src="https://img.shields.io/badge/arXiv-2611.32351-B31B1B?style=flat&amp;labelColor=555" alt="arXiv paper 2611.32351" height="28"></a>
  <a href="https://look-anything.github.io/#demo"><img src="https://img.shields.io/badge/Watch-Demo-EA7B39?style=flat&amp;labelColor=555" alt="Watch Demo" height="28"></a>
  <a href="https://github.com/Look-Anything/LookAnything"><img src="https://img.shields.io/badge/GitHub-Code-0969DA?style=flat&amp;labelColor=555" alt="GitHub Code" height="28"></a>
  <a href="https://huggingface.co/JYT4chenxiyuxi/LookAnything"><img src="https://img.shields.io/badge/Hugging%20Face-Model-FFD21E?style=flat&amp;labelColor=555" alt="Hugging Face Model" height="28"></a>
  <img src="https://img.shields.io/badge/Hugging%20Face-Dataset%20Coming%20Soon-A66B00?style=flat&amp;labelColor=555" alt="Hugging Face Dataset coming soon" height="28">
</p>

</div>

## 🔍 Overview

**LookAnything** brings gaze target localization, description, and reasoning into one instruction-following vision-language model. Its learnable **gaze-prior queries** capture scene depth, source-head information, and target geometry through auxiliary supervision, removing the need for external head crops or depth maps at inference. The model supports **points, boxes, heatmaps, and natural-language answers** across diverse scenes and tasks.

The accompanying **HoliGaze** dataset contains **311K question-answer pairs**: a **303K-sample training corpus** and **HoliGaze-Bench**, an **8K-sample human-verified evaluation set**. Together they span **nine gaze-centric tasks** in **five capability dimensions**.

<div align="center">
  <a href="assets/overview.webp"><img src="assets/overview.webp" alt="Overview of the HoliGaze dataset, LookAnything model, and benchmark results" width="100%"></a>
  <br>
  <sub>LookAnything unifies gaze-centric tasks with the HoliGaze data engine and benchmark. Click to view the full-size figure.</sub>
</div>

## ✨ Highlights

- **One model, many gaze tasks.** LookAnything handles gaze target and source understanding, spatial reasoning, social interaction, and query answerability in a unified framework.
- **Gaze-aware representations.** Learnable queries are trained with depth, head, and target geometry supervision; auxiliary decoders can be skipped during inference.
- **Broad evaluation.** The paper compares LookAnything with 33 vision-language models on HoliGaze-Bench, evaluates it on five conventional gaze-following benchmarks, and demonstrates real-world deployment on a Unitree G1 robot.

## 🧭 HoliGaze at a glance

<div align="center">
  <a href="assets/holigaze-figure2.webp"><img src="assets/holigaze-figure2.webp" alt="Figure 2: HoliGaze task taxonomy and question-answer examples across five capability dimensions and nine gaze-centric tasks" width="100%"></a>
  <br>
  <sub>Figure 2 from the paper: HoliGaze task taxonomy and Q&amp;A examples. Click to view the full-size figure.</sub>
</div>

| Capability | Tasks |
| :-- | :-- |
| Gaze target understanding | Target localization and description |
| Gaze source understanding | Source localization and description |
| Gaze spatial reasoning | Depth orientation and direction recognition |
| Gaze social interaction | Gaze contact detection |
| Gaze query answerability | Ambiguous reference recognition and presence verification |

HoliGaze-Bench combines open-ended questions and multiple-choice questions. Its 8K evaluation pairs cover 6,143 images and are verified at the instance level.

## 🚀 Quick Start

### 1. Environment Setup

Run these commands from the repository root.

```bash
conda create -n lookanything python=3.12 -y
conda activate lookanything
pip install -r requirements.txt
```

### 2. Model Weights

Download the LA-2B inference checkpoint (4.15 GiB) from [Hugging Face](https://huggingface.co/JYT4chenxiyuxi/LookAnything/tree/main/LA-2B).

```bash
hf download JYT4chenxiyuxi/LookAnything --include "LA-2B/*" --local-dir checkpoints
```

Both inference scripts load `checkpoints/LA-2B/` by default. If you download the files manually, keep this layout.

```text
checkpoints/LA-2B/
├── backbone/
│   ├── config.json
│   ├── generation_config.json
│   └── model.safetensors
├── attend_thing_aux.pt
├── chat_template.jinja
├── config.json
├── processor_config.json
├── tokenizer.json
└── tokenizer_config.json
```

### 3. Inference

Replace `path/to/image.jpg` with the image you want to process.

```bash
python predict.py --image path/to/image.jpg
```

The default task (`GTL`) predicts a gaze target point and prints the result as JSON. To change the task, prompt, or output fields, edit [`inference_config.json`](inference_config.json).

### 4. Web Deployment

Start the browser demo and HTTP API with `serve.py`.

```bash
python serve.py --host 127.0.0.1 --port 8000
```

Open the demo at [http://127.0.0.1:8000](http://127.0.0.1:8000). The API provides `GET /health` for readiness and `POST /predict` for inference.

To deploy online, run the same command on your server and point an authenticated HTTPS reverse proxy to `127.0.0.1:8000`.

## 🛠️ To-Do List

We are actively preparing the public release. Resources will be added here as they become available.

- [x] Release pre-trained **model weights**.
- [ ] Release **cleaned code** for training and inference, with setup instructions.
- [ ] Release **HoliGaze-Bench**.

We will update this README with download links and reproducibility instructions as each resource becomes available.

## 📚 Citation

If LookAnything or HoliGaze is useful for your research, please cite:

```bibtex
@article{tang2026lookanything,
  title   = {LookAnything: A Foundation Model for Holistic Gaze Following},
  author  = {Tang, Jiayu and Zhou, Yuchen and Wu, Hongsheng and Ye, Hanjing and Huang, Ke and Wang, Cheng and Dai, Yuqin and Huang, Yufei and Ling, Yonggen and Gou, Chao},
  journal = {arXiv preprint arXiv:2611.32351},
  year    = {2026},
  url     = {https://arxiv.org/abs/2611.32351}
}
```

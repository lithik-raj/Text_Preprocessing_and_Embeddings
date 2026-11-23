# ⚡ Text Preprocessing & 768-D Embedding Generation (Hugging Face)

<p align="center">
  <strong>NLP Tokenization and Dense Semantic Representation Pipeline powered by DistilBERT and PyTorch.</strong>
</p>

<p align="center">
  <a href="https://github.com/lithik-raj/Text_Preprocessing_and_Embeddings"><img src="https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github" alt="GitHub Repo" /></a>
  <a href="https://vercel.com/new/clone?repository-url=https://github.com/lithik-raj/Text_Preprocessing_and_Embeddings"><img src="https://img.shields.io/badge/Deploy%20with-Vercel-black?style=for-the-badge&logo=vercel" alt="Deploy on Vercel" /></a>
  <a href="https://text-preprocessing-and-embeddings-lithik-raj.vercel.app"><img src="https://img.shields.io/badge/Live%20Demo-Vercel%20Production-00ffc8?style=for-the-badge&logo=vercel" alt="Live Demo" /></a>
  <img src="https://img.shields.io/badge/License-MIT-blue.svg?style=for-the-badge" alt="License: MIT" />
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10%2B-3776AB?style=flat-square&logo=python&logoColor=white" />
  <img src="https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" />
  <img src="https://img.shields.io/badge/Transformers-HuggingFace-FFD21E?style=flat-square&logo=huggingface&logoColor=black" />
  <img src="https://img.shields.io/badge/Model-DistilBERT--Base-008080?style=flat-square" />
  <img src="https://img.shields.io/badge/Dimension-768--D-6366F1?style=flat-square" />
</p>

---

## 📌 Live Deployments & Quick Links

| Resource | Direct Link | Description |
|---|---|---|
| 🐙 **GitHub Repository** | [github.com/lithik-raj/Text_Preprocessing_and_Embeddings](https://github.com/lithik-raj/Text_Preprocessing_and_Embeddings) | Source code, tokenizer pipeline, and notebooks |
| ⚡ **Vercel 1-Click Deploy** | [Deploy to Vercel](https://vercel.com/new/clone?repository-url=https://github.com/lithik-raj/Text_Preprocessing_and_Embeddings) | Instant cloud web deployment |
| 🌐 **Vercel Live Application** | [text-preprocessing-and-embeddings-lithik-raj.vercel.app](https://text-preprocessing-and-embeddings-lithik-raj.vercel.app) | Live interactive tokenization & similarity studio |

---

## 📖 Executive Summary

Natural Language descriptions must be transformed into continuous, dense mathematical spaces before modern Generative AI systems (such as Text-to-Image models and semantic search engines) can interpret conceptual intent.

This project implements an end-to-end **NLP Representation Pipeline** utilizing **DistilBERT (Distilled Bidirectional Encoder Representations from Transformers)**. Text prompts undergo cleaning, normalization, WordPiece tokenization with special boundary tokens (`[CLS]`, `[SEP]`), and forward pass through 6 multi-head self-attention transformer layers to produce rich, 768-dimensional contextual embeddings formatted as `torch.Size([1, 768])`.

---

## 🧠 Pipeline Architecture

```mermaid
flowchart LR
    InputText["Raw Text Prompt\n'a cute white cat on green grass'"] --> Cleaner["Text Normalization\n(Lowercasing, Cleaning)"]
    Cleaner --> Tokenizer["DistilBERT Tokenizer\n(WordPiece Subwords)"]
    Tokenizer --> InputIDs["Input IDs & Attention Masks\n[CLS] + Tokens + [SEP]"]
    InputIDs --> Transformer["DistilBERT Backbone\n(6 Transformer Blocks, 768-D)"]
    Transformer --> Pooler["Mean / CLS Pooling\n(Context Condensation)"]
    Pooler --> VectorOutput["Dense Vector Tensor\ntorch.Size([1, 768])"]
    VectorOutput --> Downstream["Downstream Text-to-Image / CLIP Alignment"]
```

---

## 🖼️ Sample Outputs & Visualizations

| Feline Context Sample | Sunset Context Sample |
|:---:|:---:|
| ![Cat Sample](output_cat.png) | ![Sunset Sample](output_sunset.png) |
| *768-D Vector: Feline entity alignment* | *768-D Vector: Atmospheric color spectrum* |

---

## 🚀 Execution & Colab Reproduction

1. Open `Text_Embedding_Pipeline_HuggingFace.ipynb` in [Google Colab](https://colab.research.google.com).
2. Install requirements:
   ```bash
   pip install -r requirements.txt
   ```
3. Run all cells to observe tokenization, hidden-state extraction, and vector normalization.

---

## ☁️ Vercel Web Deployment

This repository includes an interactive **NLP Embedding Studio** featuring a live in-browser WordPiece tokenizer, 768-D tensor matrix visualization, and a real-time Semantic Cosine Similarity calculator.

1. Open **[vercel.com/new](https://vercel.com/new)**
2. Select `Text_Preprocessing_and_Embeddings`
3. Click **Deploy**!

---

## 📄 License & Author

- **Author**: [Lithik Raj](https://github.com/lithik-raj)
- **License**: [MIT](LICENSE)

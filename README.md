# Text Preprocessing, Semantic Retrieval & 768-D Embeddings Studio

<p align="center">
  <strong>Applied NLP Representation, Hybrid RAG Search, Corpus Similarity Matrix, and Resume-JD Alignment Workbench.</strong>
</p>

<p align="center">
  <a href="https://github.com/lithik-raj/Text_Preprocessing_and_Embeddings"><img src="https://img.shields.io/badge/GitHub-Repository-181717?style=for-the-badge&logo=github" alt="GitHub Repo" /></a>
  <a href="https://text-preprocessing-and-embeddings.vercel.app"><img src="https://img.shields.io/badge/Live%20Demo-Vercel%20Production-1d4ed8?style=for-the-badge&logo=vercel" alt="Live Demo" /></a>
</p>

---

## Live Application & Repository

| Resource | Direct Link | Description |
|---|---|---|
| **GitHub Repository** | [github.com/lithik-raj/Text_Preprocessing_and_Embeddings](https://github.com/lithik-raj/Text_Preprocessing_and_Embeddings) | NLP preprocessing pipeline, semantic search engine & notebooks |
| **Vercel Live Studio** | [text-preprocessing-and-embeddings.vercel.app](https://text-preprocessing-and-embeddings.vercel.app) | Live crisp white interactive NLP workbench |

---

## Core Interactive Capabilities

1. **Semantic Passage Search & RAG Retriever (`/api/search`)**: Ranks multi-document corpus chunks using configurable hybrid BM25 + TF-IDF + 768-D WordPiece dense vector similarity, with matched term highlights and JSON export.
2. **Pairwise Corpus Similarity & Duplicate Detector (`/api/matrix`)**: Generates an interactive `N x N` cosine similarity heatmap matrix and detects near-duplicate clusters across clauses or FAQs.
3. **Resume vs Job Description Alignment (`/api/resume-match`)**: Evaluates semantic vector fit, keyword coverage, matched skills, missing requirements, and conceptually related concepts.
4. **WordPiece Tokenizer & 768-D Vector Inspector (`/api/embed`, `/api/similarity`)**: Normalizes contractions and punctuation, maps DistilBERT WordPiece vocabulary IDs with `[CLS]`/`[SEP]` boundaries and attention masks, and computes pairwise negation-aware cosine similarity.

---

## Execution & Notebooks

1. Open `Text_Embedding_Pipeline_HuggingFace.ipynb` in [Google Colab](https://colab.research.google.com).
2. Install requirements: `pip install -r requirements.txt`.
3. Run locally with `python app.py` and visit `http://127.0.0.1:5000`.

- **Author**: [Lithik Raj B G](https://github.com/lithik-raj)
- **License**: [MIT](LICENSE)

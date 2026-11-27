# Topic-Aware Multi-Agent System for Multimodal JEE Main Chemistry Question Generation

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![Qdrant](https://img.shields.io/badge/Qdrant-Vector%20Store-dc2626.svg)](https://qdrant.tech/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20Dashboard-ff4b4b.svg)](https://streamlit.io/)
[![RDKit](https://img.shields.io/badge/RDKit-Cheminformatics-green.svg)](https://www.rdkit.org/)
[![NetworkX](https://img.shields.io/badge/NetworkX-Knowledge%20Graph-blueviolet.svg)](https://networkx.org/)

A neuro-symbolic, multi-agent pipeline that generates JEE Main / NEET style Chemistry multiple-choice questions. A NetworkX **knowledge graph** and a **Qdrant** vector store supply syllabus-grounded examples, a four-agent pipeline turns a natural-language request into questions, **RDKit** and **Matplotlib** build diagram questions whose answers are computed by code, an optional quantized **Qwen3-8B** writes text questions, and a **deterministic validator** recomputes answer keys. A Streamlit app and a vision notebook (U-Net + Swin Transformer) complete the project.

---

## Problem and idea

Plain LLMs are unreliable for exam-grade chemistry questions: they hallucinate chemistry, drift outside the syllabus, produce wrong answer keys, cannot draw exact diagrams, and tend to reproduce known questions.

The core idea is that **the LLM writes, but code decides what is correct**:

- **Diagram questions are built by code.** RDKit draws molecules and computes the answers (hybridisation, shape, chiral centres, sigma/pi bonds, and so on). Matplotlib draws kinetics and Arrhenius plots with computed answers. The image and the answer come from the same data, so they always match.
- **Retrieval grounds generation.** A symbolic knowledge graph (Subject → Chapter → Topic → Subtopic → Question → Option) and a Qdrant vector store provide syllabus-aligned exemplars.
- **A deterministic validator** recomputes answer keys (no LLM) and triggers a revision loop on failure.

---

## Architecture

```mermaid
flowchart TD
    User["User request<br/>'Generate 5 moderate MCQs on Chemical Kinetics'"]

    subgraph Pipeline ["pipeline.py"]
        A1["Agent 1: Requirement Analysis<br/>topic, difficulty, count, format"]
        A2["Agent 2: Retrieval<br/>Hybrid GraphRAG (Qdrant dense + fuzzy rerank, RRF)<br/>syllabus pruning, cross-chapter coupling for Hard"]
        A3["Agent 3: Prompt Construction<br/>JEE format rules, few-shot exemplars, JSON schema"]
        A4["Agent 4: Multimodal Generation"]
        IE["Image engine<br/>RDKit + Matplotlib, computed answers"]
        TE["Text engine<br/>KG source question -> Qwen3-8B (4-bit)"]
        VG["Deterministic validator + revision loop (max 3)"]
        EXP["Export: JSON, HTML, DOCX, PKL, SFT JSONL, ZIP"]
    end

    KG[("Knowledge Graph (NetworkX)")]
    QD[("Qdrant (3 collections)")]

    User --> A1 --> A2 --> A3 --> A4
    KG --> A2
    QD --> A2
    A4 --> IE --> VG
    A4 --> TE --> VG
    VG --> EXP
```

Agents communicate through JSON artifacts in `outputs/` (`requirements.json`, `kg_retrieved_context.json`, `question_generation_prompt.json`, `generated_chemistry_questions.json`), so every stage can be inspected or run separately.

---

## Components

| Component | Module | What it does |
|---|---|---|
| Agent 1: Requirement Analysis | `agent_1_requirement_analysis.py` | Parses the natural-language request into topic, subtopic, difficulty, count and question format. |
| Agent 2: Retrieval | `agent_2_kg_retrieval.py`, `hybrid_graph_rag.py` | Loads the knowledge graph (RapidFuzz concept matching) and calls the hybrid retriever. Prunes topics deleted from the JEE syllabus and, for Hard questions, finds cross-chapter concept pairs (`cross_chapter_pairer.py`). |
| Agent 3: Prompt Construction | `agent_3_prompt_construction.py` | Builds the prompt: requirements, few-shot reference questions, rules, output JSON schema. |
| Agent 4: Generation | `agent_4_question_generation.py`, `specialized_agents.py` | Image engine, text engine, specialized sub-agents (constraint, formulation, distractor, verification), assertion-reason transformer, exporters. |
| Validator | `verification/deterministic_validator.py` | Recomputes answer keys without an LLM (kinetics, Arrhenius, molar mass, hybridisation, shape and others). |
| Vector store | `vector_store.py`, `populate_vector_db.py` | Embedded Qdrant with three collections (below). |
| Vision | `Unet+Swin.ipynb`, `vision_engine.py` | U-Net denoising and Swin-based 128-D diagram features (see limitations). |
| NCERT retriever | `textbook_retrieval.py` | ChromaDB retriever over a built-in NCERT syllabus reference set. |
| Web app | `app.py` | Streamlit studio with five modes. |
| Export | `export_outputs.py` | Zips generated outputs. |

### Hybrid retrieval

`HybridGraphRAGEngine.retrieve` runs three steps: (1) dense search in Qdrant over question embeddings, optionally filtered by topic and difficulty; (2) a fuzzy lexical re-ranking (RapidFuzz) of those same candidates; (3) **Reciprocal Rank Fusion** (k = 60) of the two ranked lists. The knowledge graph contributes through Agent 2's graph traversal, syllabus pruning and cross-chapter pairing rather than through a separate ranked list inside the fusion step. Retrieved exemplars get a correct-answer consistency clean-up before use.

### Vector store (Qdrant, embedded)

| Collection | Vectors | Contents |
|---|---|---|
| `chemistry_questions` | 384-D text embeddings | JEE Chemistry questions (794 indexed) |
| `diagram_embeddings` | 128-D visual features | 2,005 exam diagrams (`outputs/chemistry_swin_mlp_features.csv`) |
| `molecular_structures` | 1024-D fingerprints | Morgan fingerprints via RDKit |

Text embeddings use FastEmbed `BAAI/bge-small-en-v1.5` when available. The embedder falls back to SentenceTransformers (`all-MiniLM-L6-v2`) and then to a deterministic hashing vectorizer, so retrieval quality depends on which backend loaded.

### Question generation (Agent 4)

**Image questions** are produced by code in three groups of families:

- Organic (RDKit): sp2/sp3 carbon counts, chiral centres, sigma/pi bonds, rings, formula, functional groups, degree of unsaturation, combustion, molar mass.
- Inorganic (RDKit): hybridisation, shape, lone pairs.
- Graphs (Matplotlib): first-order, zero-order, exponential decay, Arrhenius, and two-step variants.

**Text questions** take a source question from the knowledge graph and ask Qwen3-8B (default `Qwen/Qwen3-8B`, overridable with `CHEM_AGENT_MODEL`, 4-bit NF4 when a CUDA GPU is available) to write a new one. Each result gets a structural pre-check (required fields, length, no reference to a missing figure) and duplicate detection (`difflib.SequenceMatcher` ratio > 0.85). If the LLM is unavailable or fails, a template-based fallback generates a first-order kinetics question.

Supported formats: MCQ, Numerical, and Assertion-Reason.

**Verification loop.** Each candidate passes through `DeterministicValidator`. On failure, the revision step adjusts the numerical answer, resynchronises distractors, or fixes a missing key, for up to 3 attempts per question. Validators exist for specific question families; for patterns a validator does not recognise it can return a structural pass, so verification is strongest for the computed image families.

### Vision subsystem

`Unet+Swin.ipynb` (run on Colab):

- Loads the `eQOURSE/jee-main-questions` chemistry split and collects its diagram images.
- Defines a U-Net (3-level encoder, bottleneck, decoder with skip connections) and trains it on synthetically noised images (128×128, noise level 0.08, 35–45 epochs depending on device).
- Extracts features with a **frozen, pretrained Swin-Tiny** (`swin_tiny_patch4_window7_224`, 224×224 input), global-average-pools the final stage (768-D), and projects it to 128-D with a 768→512→256→128 MLP. The notebook contains no training loop for this MLP, so it acts as a fixed random projection.
- Saves 2,005 feature vectors to `outputs/chemistry_swin_mlp_features.csv`, which are indexed into Qdrant for reverse diagram search.

---

## Streamlit app

```bash
python -m streamlit run app.py     # or run_dashboard.bat on Windows
```

Modes: **Multimodal Question Generator**, **Fullstack Computer Vision Studio**, **Tri-Modal Vector DB Search**, **Hybrid GraphRAG Inspector**, and **System Architecture & Metrics**. The generator mode exports HTML, DOCX, JSON and ZIP.

---

## Installation

```bash
git clone https://github.com/yogananda151/Multi-agent-system.git
cd Multi-agent-system
python -m venv venv && source venv/bin/activate     # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` does not list every package the code imports. Install these as needed:

- `timm` (Swin features, vision studio)
- `scikit-learn` (hashing-embedder fallback)
- `chromadb` (NCERT retriever, `test_14`)
- `sentence-transformers` (optional embedding fallback)

A CUDA GPU with `bitsandbytes` is only needed for the local Qwen text engine. Image-mode generation runs on CPU.

---

## Usage

```bash
# Full pipeline, computed-diagram questions (fast, CPU-friendly)
python pipeline.py --request "Generate 5 moderate MCQs on Chemical Kinetics" --mode image

# Mixed text + image questions (text needs the LLM)
python pipeline.py --request "Generate 10 hard MCQs on Chemical Bonding" --mode mixed

# Interactive prompt
python pipeline.py --interactive
```

CLI flags: `--request`, `--mode {image,text,mixed}`, `--count`, `--image-count`, `--topic`, `--difficulty`, `--interactive`.

Individual stages:

```bash
python agent_1_requirement_analysis.py --request "10 questions on Chemical Kinetics, moderate"
python agent_2_kg_retrieval.py --requirements outputs/requirements.json
python agent_3_prompt_construction.py --requirements outputs/requirements.json --context outputs/kg_retrieved_context.json
python agent_4_question_generation.py --count 5 --mode image --topic "Chemical Kinetics"
```

Utilities:

```bash
python populate_vector_db.py        # (re)index Qdrant
python data_preprocessing.py        # clean the raw dataset
python knowledge_graph.py --visualize
python export_outputs.py            # zip all outputs
```

### Tests

```bash
python -m unittest test_system.py
```

The suite has 15 tests covering requirement parsing, vector store collections, hybrid retrieval, prompt construction, multimodal generation, the end-to-end pipeline, cross-chapter coupling, multi-format generation, the vision suite, knowledge-graph answer propagation, deterministic validators, specialized agents, NTA corpus preprocessing, the NCERT retriever, and SFT export.

---

## Outputs

Written to `outputs/`:

- `generated_chemistry_questions.json`: question, options A–D, correct answer, explanation, topic, difficulty, verification status
- `.html`: standalone review page with embedded Base64 diagrams
- `.docx`: formatted Word paper
- `.pkl`: Python pickle
- `sft_synthetic.jsonl`: verified questions as a fine-tuning dataset
- `chemistry_outputs.zip`: bundle of the above
- `chemistry_knowledge_graph.html`: interactive graph visualisation

The committed outputs are a small sample run (2 questions), not a full question bank.

---

## Limitations

- **Verification is deterministic, not an LLM solver.** Coverage is strongest for the computed image families and for the kinetics and molecular-property validators. LLM-written text questions get structural and duplicate checks plus whichever validator matches.
- **No automatic visual deduplication.** Swin features are indexed for similarity search, but the code does not run optimal-transport deduplication on generated diagrams.
- **The vision app wiring is a demo.** `vision_engine.py` does not load trained weights, so the U-Net and MLP run with random initialisation there. Training and feature extraction happen in the notebook.
- **Text-question quality is not formally evaluated.** The repository includes no human or automatic quality metrics.
- **Question families are finite.** Image questions come from a fixed set of molecule banks and graph templates.
- **Retrieval quality depends on the embedding backend** (FastEmbed, SentenceTransformers or the hashing fallback).

---

## References

1. eQOURSE Dataset: `eQOURSE/jee-main-questions` (Chemistry split).
2. Edge, D., et al. (2024). *From Local to Global: A Graph RAG Approach to Query-Focused Summarization*. arXiv:2404.16130.
3. Liu, Z., et al. (2021). *Swin Transformer: Hierarchical Vision Transformer using Shifted Windows*. ICCV 2021.
4. Ronneberger, O., et al. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI 2015.
5. Qwen Team. *Qwen3 Technical Report*.

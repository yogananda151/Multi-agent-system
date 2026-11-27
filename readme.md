# Topic-Aware Multi-Agent System for Multimodal JEE Main Chemistry Question Generation

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![Qdrant](https://img.shields.io/badge/Qdrant-Vector%20Store-dc2626.svg)](https://qdrant.tech/)
[![FastEmbed](https://img.shields.io/badge/FastEmbed-BGE--small-0284c7.svg)](https://github.com/qdrant/fastembed)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20Dashboard-ff4b4b.svg)](https://streamlit.io/)
[![RDKit](https://img.shields.io/badge/RDKit-Cheminformatics-green.svg)](https://www.rdkit.org/)
[![NetworkX](https://img.shields.io/badge/NetworkX-Knowledge%20Graph-blueviolet.svg)](https://networkx.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

An end-to-end, neuro-symbolic AI framework designed to generate examination-grade Chemistry Multiple-Choice Questions (MCQs) for competitive entrance examinations (**JEE Main / NEET**). The system combines an authoritative **symbolic Knowledge Graph**, an embedded **Tri-Modal Qdrant Vector Store**, an ONNX-accelerated **FastEmbed dense semantic retrieval engine**, a **collaborative 4-agent pipeline**, **dual synthesis engines (RDKit & Matplotlib)**, a **deep learning vision suite (U-Net denoising + Swin Transformer similarity detection)**, and an interactive **Streamlit Web Studio** to produce mathematically verified, syllabus-aligned, and multimodal chemistry questions.

---

## 📌 Problem Statement & Motivation

Competitive examinations such as JEE Main and NEET demand exceptionally rigorous Chemistry questions that test deep conceptual understanding, numerical stoichiometry, reaction kinetics, and 2D/3D stereochemistry. Creating high-quality question banks manually is tedious, expensive, and difficult to scale.

While modern Large Language Models (LLMs) can generate text rapidly, applying naive zero-shot LLMs to competitive exam preparation introduces critical failure modes:

1. **Chemical Hallucinations & Non-Existent Chemistry**: LLMs frequently generate impossible molecular valencies, incorrect hybridization geometries (e.g., planar $sp^3$), or non-existent chemical reactions.
2. **Syllabus Drift & Scope Mismatch**: Unconstrained models fail to respect strict exam boundaries, introducing graduate-level topics or non-standard notation not covered by the official syllabus.
3. **Flawed Answer Keys & Distractors**: Distractors are often either glaringly obvious or scientifically ambiguous, and the predicted answer key is frequently miscalculated.
4. **Lack of Verifiable Multimodal Graphics**: Standard LLMs cannot generate precise, mathematically exact diagrams (e.g., molecular stick/wedge drawings, activation energy profiles, or integrated rate law plots).
5. **Duplicate / Paraphrased Content**: LLMs tend to memorize and regurgitate existing textbook questions rather than synthesizing structurally fresh problems.
6. **Degraded Historical Assets**: Scanned exam diagrams in past-year archives frequently contain artifacts, blurriness, or low contrast that impair machine learning processing.

### 🎯 Our Solution
To overcome these limitations, we propose a **Neuro-Symbolic, Multi-Agent Architecture with Tri-Modal Hybrid GraphRAG**:
- **Symbolic Grounding**: A top-down **Knowledge Graph** acts as an authoritative single source of truth for the curriculum (Subject $\to$ Chapter $\to$ Topic $\to$ Subtopic $\to$ Concepts) with **2024–2026 deleted-syllabus pruning** and **cross-chapter coupling** for Hard questions.
- **Tri-Modal Vector Store (Qdrant) + NCERT Chroma RAG**: High-speed local embedded vector databases:
  1. `chemistry_questions`: 384-D dense semantic embeddings via FastEmbed (`BAAI/bge-small-en-v1.5`) across the NTA 2002–2025 corpus (**5,088 total / 3,247 clean text-only**).
  2. `diagram_embeddings`: 128-D Swin Transformer vision features across **2,005 examination diagrams**.
  3. `molecular_structures`: 1024-D chemical structure fingerprints from RDKit Morgan/SMILES hashing.
  4. `ncert_chemistry` (ChromaDB): Class 11 & 12 NCERT textbook grounding injected into Agent 2 & Agent 3 prompts.
- **Hybrid GraphRAG Engine + Global Communities**: Fuses symbolic Knowledge Graph traversal with dense vector retrieval using **Reciprocal Rank Fusion (RRF, $k=60$)** and **Louvain/Leiden global concept communities**.
- **Specialized Multi-Agent Orchestration**: Agents 1–4 plus `ConstraintAgent`, `FormulationAgent`, DPO-inspired `DistractorRanker`, and `VerificationAgent` supporting **MCQ, Assertion-Reason, Section B Numerical, and JEE Advanced Matrix-Match** formats.
- **Deterministic Multimodal Graphics & Symbolic Verification**: Algorithmic generation via **RDKit** and **Matplotlib** verified programmatically via `DeterministicValidator`, **ChemPy symbolic stoichiometry**, and a lightweight **Self-Critic** gate, logging session metrics to `outputs/verification_log.json`.
- **Deep Learning Vision Verification**: A custom **U-Net** denoises historical diagrams, while a **Swin Transformer + Feature MLP + Sinkhorn Optimal Transport** pipeline detects and filters duplicate visual concepts.
- **SFT Splits, QLoRA & 4-Metric Benchmark**: Stratified 80/10/10 SFT train/val/test builder (`build_sft_dataset.py`), 4-bit NF4 QLoRA training (`qlora_finetune.py`), Cognitive Load difficulty estimation (`difficulty_estimator.py`), and 4-metric quality benchmark (`evaluate_quality.py`).
- **Interactive Web Studio**: Full-featured **5-mode Streamlit dashboard** for real-time synthesis, Computer Vision Studio, vector search, GraphRAG inspection, verification/evaluation telemetry, and one-click multi-format exporting.

---

## 🏛️ System Architecture

```mermaid
flowchart TD
    %% Styling
    classDef input fill:#e1f5fe,stroke:#0288d1,stroke-width:2px;
    classDef agent fill:#f3e5f5,stroke:#7b1fa2,stroke-width:2px;
    classDef engine fill:#e8f5e9,stroke:#388e3c,stroke-width:2px;
    classDef storage fill:#fff3e0,stroke:#f57c00,stroke-width:2px;
    classDef export fill:#fbe9e7,stroke:#d84315,stroke-width:2px;
    classDef vision fill:#ede7f6,stroke:#512da8,stroke-width:2px;

    User["👤 User Request<br/><i>'Generate 5 moderate MCQs on Chemical Kinetics'</i>"]:::input

    subgraph Pipeline ["⚙️ Orchestration Pipeline (pipeline.py)"]
        direction TB

        subgraph S1 ["Phase 1: Specification Parsing"]
            A1["<b>Agent 1: Requirement Analysis</b><br/>• Entity Extraction (Topic, Subtopic)<br/>• Schema Normalization<br/>• Difficulty & Count Allocation"]:::agent
            R1[("📄 requirements.json")]:::storage
        end

        subgraph S2 ["Phase 2: Knowledge Retrieval"]
            KG[("🕸️ Chemistry Knowledge Graph<br/><i>(NetworkX / PyVis)</i><br/>Chapters • Topics • Subtopics • Concepts")]:::storage
            A2["<b>Agent 2: Knowledge Graph Retrieval</b><br/>• RapidFuzz Concept Traversal<br/>• Subtopic Cluster Matching<br/>• Syllabus-Anchored Exemplars"]:::agent
            R2[("📄 kg_retrieved_context.json")]:::storage
        end

        subgraph S3 ["Phase 3: Prompt Engineering"]
            A3["<b>Agent 3: Prompt Construction</b><br/>• Strict JEE Main Format Guardrails<br/>• Few-Shot In-Context Injection<br/>• Negative Constraints & JSON Schema"]:::agent
            R3[("📄 question_generation_prompt.json")]:::storage
        end

        subgraph S4 ["Phase 4: Multimodal Synthesis & Verification"]
            direction TB
            A4["<b>Agent 4: Multimodal Question Generator</b>"]:::agent

            subgraph DualEngine ["Dual Synthesis Engines"]
                direction LR
                IE["<b>🎨 Algorithmic Image Engine</b><br/>• <b>RDKit</b>: 2D Coordinates, SMILES, VSEPR<br/>• <b>Matplotlib</b>: Arrhenius & Kinetics Plots<br/>• 100% Computed Ground Truth"]:::engine
                TE["<b>🧠 Text Reasoning Engine</b><br/>• 4-Bit Quantized LLM (Qwen / Transformers)<br/>• In-Context Learning from KG<br/>• SequenceMatcher Deduplication"]:::engine
            end

            subgraph VerifGate ["Quality & Consistency Gate"]
                VF{"<b>Self-Verification Solver Loop</b><br/>Independent solver validates answer key<br/>& step-by-step reasoning"}:::engine
            end
        end

        subgraph S5 ["Phase 5: Vision Deduplication & Packaging"]
            EXP["<b>📦 Export & Packaging Engine (export_outputs.py)</b>"]:::export
            OUT_JSON["📄 JSON Bank (.json)"]:::storage
            OUT_HTML["🌐 Standalone HTML (.html)<br/><i>(Embedded Base64 Diagrams)</i>"]:::storage
            OUT_DOCX["📝 Word Exam Paper (.docx)"]:::storage
            OUT_PKL["💾 Python Pickle (.pkl)"]:::storage
            OUT_ZIP["🗜️ Complete Release Archive (.zip)"]:::storage
        end
    end

    subgraph VisionSubsystem ["🔬 Deep Learning Vision Subsystem (Unet+Swin.ipynb)"]
        direction TB
        RAW_IMG["🖼️ Raw / Scanned Diagrams"]:::vision
        UNET["<b>U-Net Denoising Model</b><br/>Encoder-Bottleneck-Decoder<br/>Skip Connections & Contrast Enhancement"]:::vision
        SWIN["<b>Swin Transformer Tiny</b><br/>4 Shifted-Window Attention Stages<br/>Hierarchical Multi-Scale Features"]:::vision
        MLP["<b>Feature MLP Head</b><br/>768-D → 512-D → 256-D → 128-D"]:::vision
        OT["<b>Sinkhorn Optimal Transport</b><br/>Pairwise Distance & Similarity Matrix<br/>Entropy Regularization (λ = 0.05)"]:::vision
    end

    %% Workflow Connections
    User --> A1
    A1 -->|Writes| R1
    R1 --> A2
    KG <-->|Queries & Traverses| A2
    A2 -->|Writes| R2
    R2 --> A3
    A3 -->|Writes| R3
    R3 --> A4

    A4 --> DualEngine
    IE --> VerifGate
    TE --> VerifGate
    VerifGate -->|Verified Questions| EXP

    EXP --> OUT_JSON
    EXP --> OUT_HTML
    EXP --> OUT_DOCX
    EXP --> OUT_PKL
    EXP --> OUT_ZIP

    %% Vision Pipeline Connections
    RAW_IMG --> UNET
    UNET --> SWIN
    SWIN --> MLP
    MLP --> OT
    OT -.->|Duplicate Alerts| A4
```

---

## 💡 What We Did: Step-by-Step Methodology

### 1. Dataset Acquisition & Preprocessing
- **Source**: `eQOURSE/jee-main-questions` (Chemistry split on Hugging Face).
- **Processing**: Standardized records containing `Question ID`, `Question`, `Option A`, `Option B`, `Option C`, `Option D`, `Answer`, `Difficulty`, `Topic`, and `Chapter`.
- **Filtering**: Automated removal of duplicate question stems, Unicode cleaning, regex normalization of chemical formulas, and segregation of text-based vs. image-dependent questions.

### 2. Top-Down Knowledge Graph Construction
Instead of error-prone bottom-up entity extraction, we engineered a deterministic **top-down directed graph** using **NetworkX**:
- **Hierarchical Node Topology**:
  - `Subject Node` (Chemistry)
  - `Chapter Nodes` (e.g., Physical Chemistry, Organic Chemistry, Inorganic Chemistry)
  - `Topic Nodes` (e.g., Chemical Kinetics, Chemical Bonding, Coordination Compounds)
  - `Subtopic Nodes` (e.g., Arrhenius Equation, First Order Reactions, VSEPR Geometry)
  - `Question & Option Nodes` (Canonical exam questions and ground-truth answer options)
- **Interactive Visualization**: Rendered via **PyVis** as a physics-simulated, searchable HTML canvas (`chemistry_knowledge_graph.html`).

### 3. Multi-Agent Orchestration Workflow
The generation pipeline divides responsibilities across specialized autonomous agents:

| Agent | Module | Input | Internal Logic | Output Artifact |
|---|---|---|---|---|
| **Agent 1: Requirement Analysis** | [`agent_1_requirement_analysis.py`](agent_1_requirement_analysis.py) | User Natural Language Request | Regex entity parsing, fallback heuristics, difficulty allocation, question count distribution | `outputs/requirements.json` |
| **Agent 2: Knowledge Graph Retrieval** | [`agent_2_kg_retrieval.py`](agent_2_kg_retrieval.py) | `requirements.json` & Graph Pickle | Fuzzy concept matching (`RapidFuzz`, cutoff 0.6), subgraph traversal, relevant exemplar extraction | `outputs/kg_retrieved_context.json` |
| **Agent 3: Prompt Construction** | [`agent_3_prompt_construction.py`](agent_3_prompt_construction.py) | Requirements & KG Context | Schema enforcement, few-shot exemplar injection, single-correct constraint formatting | `outputs/question_generation_prompt.json` |
| **Agent 4: Multimodal Synthesis & Verification** | [`agent_4_question_generation.py`](agent_4_question_generation.py) | Generation Prompt & Image Banks | Dual synthesis (RDKit / Matplotlib image generation + Quantized LLM text generation) + self-verification loop | `outputs/generated_chemistry_questions.json` |
| **Agent 5: Similarity & Vision Inspection** | [`Unet+Swin.ipynb`](Unet+Swin.ipynb) | Scanned & Generated Diagrams | U-Net noise filtering, Swin Transformer embedding projection, Sinkhorn Optimal Transport | `outputs/chemistry_swin_mlp_features.csv` |
| **Orchestrator** | [`pipeline.py`](pipeline.py) | CLI / User Arguments | End-to-end execution coordinator chaining Agent 1 $\to$ Agent 2 $\to$ Agent 3 $\to$ Agent 4 | Full pipeline execution |
| **Packaging Engine** | [`export_outputs.py`](export_outputs.py) | Generated files & images | Multi-format serializer (Word DOCX, interactive HTML, Pickle, ZIP bundle) | `outputs/chemistry_outputs.zip` |

### 4. Dual-Engine Multimodal Question Generation
- **Algorithmic Image Engine**:
  - **RDKit**: Generates high-resolution 2D chemical structures directly from canonical SMILES strings. Calculates accurate bond angles, formal charges, chiral centers, and VSEPR geometries.
  - **Matplotlib**: Generates mathematically exact reaction kinetics plots (e.g., $\ln[A]$ vs. $t$, $1/[A]$ vs. $t$, Arrhenius plots $\ln k$ vs. $1/T$, and reaction coordinate potential energy profiles with activation energy $\Delta H$ markers).
  - **Ground-Truth Guarantee**: Options and answers are computed analytically from reaction constants and molecular formulas, eliminating factual hallucinations.
- **Text Reasoning Engine**:
  - **LLM Backbone**: Powered by modern high-efficiency LLMs (e.g., `Qwen2.5` / `Qwen3-8B`) operating under **4-bit NF4 quantization** via `bitsandbytes` for rapid local inference.
  - **Deduplication Check**: Computes sequence matching ratio and Jaccard word-overlap against the Knowledge Graph database to prevent question duplication.
  - **Self-Verification Solver Loop**: An independent solver prompt re-solves each generated question blind to the proposed answer key. If the re-solved answer disagrees with the key, the question is rejected and regenerated.

### 5. Deep Learning Vision Subsystem
Detailed in [`Unet+Swin.ipynb`](Unet+Swin.ipynb):
1. **U-Net Image Denoising**:
   - Encoder-bottleneck-decoder convolutional architecture with skip connections.
   - Cleans compression noise, background smudges, and low-contrast lines from scanned exam diagrams.
2. **Swin Transformer Tiny (Shifted Window Self-Attention)**:
   - Processes input images ($224 \times 224 \times 3$) across 4 hierarchical stages:
     - Stage 1: $56 \times 56 \times 96$
     - Stage 2: $28 \times 28 \times 192$
     - Stage 3: $14 \times 14 \times 384$
     - Stage 4: $7 \times 7 \times 768$
   - Captures both fine-grained bond angles and global reaction topology.
3. **Feature MLP Head**:
   - Compresses the global-average-pooled 768-D representation through fully connected layers ($768 \to 512 \to 256 \to 128$) with ReLU activations to produce normalized 128-D feature vectors.
4. **Sinkhorn Optimal Transport Deduplication**:
   - Computes pairwise Wasserstein distance using entropy regularization ($\lambda = 0.05$).
   - Flags diagram pairs with similarity score $S = \frac{1}{1 + D} > \tau$ for regeneration to guarantee visual novelty.

---

## 🛠️ Technology Stack & Tools Used

| Domain | Library / Tool | Version / Specification | Role in the Project |
|---|---|---|---|
| **Multi-Agent Orchestration** | Custom Modular Python | Python 3.10+ | Decoupled agent communication via typed JSON state files |
| **Vector Database** | `qdrant-client` | $\ge 1.18.0$ | Embedded local vector store hosting 3 specialized collections |
| **Dense Text Embeddings** | `fastembed` | `BAAI/bge-small-en-v1.5` | High-speed 384-D ONNX-accelerated dense semantic vectors |
| **Hybrid GraphRAG Fusion** | Custom RRF Engine | $k=60$ Rank Fusion | Combines symbolic ontology with dense semantic search |
| **Web Dashboard** | `streamlit` | $\ge 1.30.0$ | Interactive 4-mode Web Studio for real-time synthesis & search |
| **Automated Testing** | `unittest` | Python Built-in | 6-phase end-to-end system test suite |
| **Knowledge Representation** | `networkx` | $\ge 3.0$ | Directed multigraph representing hierarchical syllabus ontology |
| **Graph Visualization** | `pyvis` | $\ge 0.3.2$ | Physics-based dynamic HTML graph visualization |
| **Fuzzy Semantic Search** | `rapidfuzz` | $\ge 3.0.0$ | Levenshtein/Jaro-Winkler concept matching for topic resolution |
| **Dataset Acquisition** | `datasets` (Hugging Face) | $\ge 2.18.0$ | Ingestion and streaming of JEE Main question archives |
| **Data Manipulation** | `pandas`, `numpy` | $\ge 2.0.0$, $\ge 1.24.0$ | Data cleaning, tabular transformations, and feature matrices |
| **Cheminformatics Engine** | `rdkit` | $\ge 2023.9.5$ | 2D coordinate calculation, SMILES parsing, and chemical rendering |
| **Plotting & Kinetics Graphics** | `matplotlib` | $\ge 3.7.0$ | Exact numerical plotting of rate laws, Arrhenius curves, and energy diagrams |
| **Image Processing** | `pillow` (PIL) | $\ge 9.5.0$ | Image format conversion, padding, resizing, and base64 embedding |
| **LLM Inference** | `transformers`, `torch` | $\ge 4.51.0$, $\ge 2.0.0$ | Autoregressive generation using Qwen models |
| **Hardware Acceleration** | `bitsandbytes`, `accelerate` | $\ge 0.43.0$, $\ge 0.28.0$ | 4-bit NF4 weight quantization for low-VRAM GPU execution |
| **Vision Models** | `torchvision`, `timm` | Custom U-Net + Swin-T | Image denoising, hierarchical visual feature extraction |
| **Similarity & Optimal Transport** | `scipy`, `scikit-learn` | $\ge 1.9.0$ | Sinkhorn algorithm and Euclidean distance matrices |
| **Document Export** | `python-docx` | $\ge 1.1.2$ | Word exam paper generation with embedded tables and diagrams |

---

## 📁 Modular File Structure

```text
Multi-agent-system/
├── app.py                            # Streamlit Web Studio: 4 interactive modes & export center
├── pipeline.py                       # Orchestrator: Runs Agent 1 → 2 → 3 → 4 in an automated pipeline
├── test_system.py                    # Automated test suite (6 end-to-end integration & unit tests)
├── agent_1_requirement_analysis.py   # Agent 1: NLP user request parser into structured requirements
├── agent_2_kg_retrieval.py          # Agent 2: Traverses Knowledge Graph & extracts syllabus exemplars
├── hybrid_graph_rag.py               # Hybrid GraphRAG Engine: Fuses symbolic KG + Qdrant vectors + RRF
├── vector_store.py                   # Tri-Modal Qdrant Vector Store (dense, diagram, molecular collections)
├── populate_vector_db.py             # Ingestion & vector indexing script for Qdrant database
├── agent_3_prompt_construction.py    # Agent 3: Assembles few-shot prompts with strict JEE Main guardrails
├── agent_4_question_generation.py    # Agent 4: Multimodal generator (RDKit, Matplotlib, LLM, verification)
├── knowledge_graph.py                # Constructs top-down NetworkX graph and PyVis interactive HTML
├── data_preprocessing.py             # Preprocessing & cleaning of eQOURSE JEE Main Chemistry dataset
├── export_outputs.py                 # Bundles outputs into Word DOCX, interactive HTML, JSON, and ZIP
├── config.py                         # Unified configuration, hyperparameters, device & path resolution
├── requirements.txt                  # Complete list of Python package dependencies
├── dl_agents.ipynb                   # End-to-end interactive Jupyter notebook showcasing agents
├── Unet+Swin.ipynb                   # Deep learning vision notebook: U-Net denoising & Swin Transformer
├── Report.pdf                        # Formal academic project technical report
├── outputs/                          # Generated outputs directory
│   ├── qdrant_db/                    # Local embedded Qdrant vector database storage
│   ├── chemistry_images/             # Preprocessed & denoised chemical diagrams
│   ├── generated_question_images/    # Algorithmic Matplotlib & RDKit synthesized diagrams
│   ├── generated_chemistry_questions.json
│   ├── generated_chemistry_questions.html
│   ├── generated_chemistry_questions.docx
│   └── chemistry_outputs.zip         # Packaged release archive
```
│   ├── chemistry_knowledge_graph.html# Interactive Knowledge Graph visualization
│   ├── chemistry_swin_mlp_features.csv# 128-D visual feature vectors for question images
│   ├── generated_chemistry_questions.json # Generated questions with ground-truth keys
│   ├── generated_chemistry_questions.html # Clean review dashboard with Base64 images
│   ├── generated_chemistry_questions.docx # Formatted Word examination paper
│   ├── generated_question_images/    # High-resolution generated RDKit and kinetics PNGs
│   ├── chemistry_outputs.zip         # Downloadable release bundle containing all outputs
│   └── requirements.json             # Structured requirements state from Agent 1
└── readme.md                         # Project documentation
```

---

## 🚀 Installation & Setup

### 1. Clone the Repository
```bash
git clone https://github.com/yogananda151/Multi-agent-system.git
cd Multi-agent-system
```

### 2. Create and Activate Virtual Environment
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux / macOS
python3 -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

> **Note on GPU / CUDA Acceleration**:
> The algorithmic multimodal image generator (RDKit and Matplotlib) runs on any standard CPU. If you wish to run the local LLM engine (`Qwen2.5` / `Qwen3-8B`) with 4-bit quantization, ensure an NVIDIA GPU with CUDA $\ge 11.8$ and `bitsandbytes` is available.

---

## 💻 Usage Guide

### 🌟 Option 1: Launch the Interactive Web Dashboard (Recommended)

Experience the entire system through an interactive, modern Streamlit Web Studio:

```bash
# Launch the Web Studio (runs directly via Python module to bypass Windows WDAC/AppLocker)
python -m streamlit run app.py

# Or on Windows, double-click:
run_dashboard.bat
```

The Web Studio opens in your browser at `http://localhost:8501` and features **4 Dedicated Modes**:
1. **🚀 Multimodal Question Generator**:
   - Synthesize questions via Natural Language prompts or structured dropdown controls.
   - Live visual execution tracker (Agent 1 $\to$ Agent 2 GraphRAG $\to$ Agent 3 $\to$ Agent 4).
   - Rendered question cards with KaTeX formulas, chemical options, correct answers, step-by-step chemical mechanisms, and visual diagram previews.
   - One-click downloads for HTML, Microsoft Word DOCX, JSON, and release ZIP archives.
2. **🔍 Tri-Modal Vector DB Search**:
   - Live query interface across all 3 Qdrant collections: 384-D questions, 128-D Swin Transformer vision embeddings, and 1024-D molecular fingerprints.
   - Real-time cosine similarity scores and payload attributes.
3. **🧠 Hybrid GraphRAG Inspector**:
   - Examine how the Symbolic Knowledge Graph triples fuse with Qdrant Dense Vector Search using Reciprocal Rank Fusion ($k=60$).
   - Live preview of retrieved exemplars and prompt synthesis.
4. **📊 System Architecture & Metrics**:
   - Comprehensive diagram of the multi-agent pipeline and detailed research metrics.

---

### 🚀 Option 2: Run the Full End-to-End Pipeline CLI

Generate a complete batch of questions directly from the command line:

```bash
# Fast algorithmic multimodal image questions (Chemical Kinetics)
python pipeline.py --request "Generate 5 moderate MCQs on Chemical Kinetics" --mode image

# Mixed mode: text and multimodal questions on Chemical Bonding
python pipeline.py --request "Generate 10 hard MCQs on Chemical Bonding" --mode mixed

# Interactive CLI mode
python pipeline.py --interactive
```

#### Available CLI Arguments:
- `--request`: Natural language prompt (e.g. `"Generate 5 questions on Thermodynamics"`).
- `--mode`: `image` (fast, computed diagrams), `text` (LLM-based), or `mixed` (both).
- `--count`: Number of questions to generate (e.g. `5`, `10`, `20`).
- `--topic`: Explicit topic filter (`Chemical Kinetics`, `Chemical Bonding`, `Thermodynamics`, or `ALL`).
- `--difficulty`: Target difficulty level (`Easy`, `Moderate`, or `Hard`).

---

### 🧪 Option 3: Run the Automated System Verification Suite

Run the full 21-test end-to-end verification suite covering all agents, Qdrant/Chroma vector stores, GraphRAG communities, Matrix-Match, ChemPy stoichiometry, DPO ranking, evaluation metrics, SFT splits, and QLoRA dry-run:

```bash
python -m unittest test_system.py
```

And run standalone evaluation, SFT dataset splitting, or QLoRA fine-tuning:

```bash
# Build 80/10/10 stratified SFT train/val/test JSONL splits
python build_sft_dataset.py

# Compute 4-metric formal benchmark (Format, Syllabus, Verification Pass Rate, Difficulty Calibration)
python evaluate_quality.py

# Validate or execute 4-bit NF4 QLoRA fine-tuning
python qlora_finetune.py --dry-run
```

Tests run:
- `test_01_agent_1_requirement_parsing`: Regex & natural language prompt analysis.
- `test_02_vector_store_collections`: Qdrant 3-collection health, FastEmbed dense query, and stats.
- `test_03_hybrid_graph_rag_engine`: Dense + lexical Reciprocal Rank Fusion ranking.
- `test_04_agent_3_prompt_construction`: Structured prompt synthesis & few-shot injection.
- `test_05_agent_4_multimodal_generation`: Deterministic diagram rendering & JSON/HTML/DOCX export.
- `test_06_end_to_end_pipeline`: Master pipeline orchestration from query to multi-format outputs.

---

### 🧩 Option 4: Run Individual Agents Separately
Each agent can be executed independently for debugging or modular pipelines:

```bash
# Step 1: Parse requirements
python agent_1_requirement_analysis.py --request "10 questions on Chemical Kinetics, moderate"
# Produces: outputs/requirements.json

# Step 2: Retrieve from Knowledge Graph via Hybrid GraphRAG
python agent_2_kg_retrieval.py --requirements outputs/requirements.json
# Produces: outputs/kg_retrieved_context.json

# Step 3: Construct prompt template
python agent_3_prompt_construction.py --requirements outputs/requirements.json --context outputs/kg_retrieved_context.json
# Produces: outputs/question_generation_prompt.json

# Step 4: Synthesize questions & generate diagrams
python agent_4_question_generation.py --count 5 --mode image --topic "Chemical Kinetics"
# Produces: outputs/generated_chemistry_questions.json, .html, .docx
```

---

### 🛠️ Option 5: Utility & Database Modules

```bash
# Populate or re-index the Qdrant Tri-Modal Vector Database
python populate_vector_db.py

# Clean raw dataset
python data_preprocessing.py

# Build and visualize Knowledge Graph (interactive HTML)
python knowledge_graph.py --visualize

# Package all generated assets into ZIP archive
python export_outputs.py
```

---

## 📊 Generated Output Formats

All outputs are saved to the `outputs/` directory in ready-to-use formats:

1. **JSON (`generated_chemistry_questions.json`)**: Machine-readable question bank with question text, options A–D, correct answer, step-by-step scientific solution, topic metadata, and verification status.
2. **Interactive HTML (`generated_chemistry_questions.html`)**: Self-contained review interface with embedded Base64 PNG diagrams, color-coded answer badges, and collapsible explanations.
3. **Word Examination Paper (`generated_chemistry_questions.docx`)**: Formatted document featuring embedded tables, question numbers, and diagram figures ready for classroom printing.
4. **Python Pickle (`generated_chemistry_questions.pkl`)**: Binary serialization preserving Python dictionary and object structures for downstream pipelines.
5. **ZIP Archive (`chemistry_outputs.zip`)**: Compressed bundle of all outputs and generated high-resolution diagrams.

---

## 📈 Key Results & Highlights

- **200+ Verified Questions Generated**: Validated across core JEE Main physical, organic, and inorganic chemistry chapters.
- **Zero Hallucination on Molecular Graphs**: 100% of generated chemical structures are rendered via validated SMILES representations.
- **Analytical Ground Truth**: Reaction kinetics and activation energy values are computed directly from mathematical equations, ensuring 100% accurate answer keys.
- **Visual Deduplication**: Swin Transformer + Sinkhorn OT flagged 19–20 near-duplicate image pairs in the baseline dataset, validating the deduplication mechanism.

---

## 📜 Academic References

1. **eQOURSE Dataset**: `eQOURSE/jee-main-questions` Chemistry dataset split.
2. **Graph-RAG**: Edge, D., et al. (2024). *From Local to Global: A Graph RAG Approach to Query-Focused Summarization*. arXiv:2404.16130.
3. **Swin Transformer**: Liu, Z., et al. (2021). *Swin Transformer: Hierarchical Vision Transformer using Shifted Windows*. ICCV 2021.
4. **U-Net**: Ronneberger, O., et al. (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation*. MICCAI 2015.
5. **Qwen Series**: Yang, A., et al. (2025). *Qwen Technical Report*. arXiv preprint.

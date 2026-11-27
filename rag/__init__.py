"""
RAG Package
===========
Hybrid Graph-RAG retrieval components combining:
- Knowledge Graph navigation (NetworkX, Louvain community detection)
- Dual vector search (Qdrant chemistry questions + Chroma NCERT textbook chunks)
- Cross-chapter concept pairing
"""

from .hybrid_graph_rag import HybridGraphRAGEngine
from .knowledge_graph import ChemistryKnowledgeGraph, propagate_correct_options
from .vector_store import ChemistryVectorStore, LightweightEmbedder
from .textbook_retrieval import NCERTTextbookRetriever
from .graph_communities import GraphCommunityDetector
from .cross_chapter_pairer import CrossChapterPairer

# Friendly aliases
HybridGraphRAG = HybridGraphRAGEngine
ChemistryCommunityGraph = GraphCommunityDetector

__all__ = [
    "HybridGraphRAGEngine",
    "HybridGraphRAG",
    "ChemistryKnowledgeGraph",
    "propagate_correct_options",
    "ChemistryVectorStore",
    "LightweightEmbedder",
    "NCERTTextbookRetriever",
    "GraphCommunityDetector",
    "ChemistryCommunityGraph",
    "CrossChapterPairer",
]

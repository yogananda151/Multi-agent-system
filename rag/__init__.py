"""
RAG Package
===========
Hybrid Graph-RAG retrieval components combining:
- Knowledge Graph navigation (NetworkX, Louvain community detection)
- Dual vector search (Qdrant chemistry questions + Chroma NCERT textbook chunks)
- Cross-chapter concept pairing
"""

try:
    from hybrid_graph_rag import HybridGraphRAG
    from knowledge_graph import ChemistryKnowledgeGraph
    from vector_store import ChemistryVectorStore
    from textbook_retrieval import NCERTTextbookRetriever
    from graph_communities import ChemistryCommunityGraph
    from cross_chapter_pairer import CrossChapterPairer
except ImportError:
    from .hybrid_graph_rag import HybridGraphRAG
    from .knowledge_graph import ChemistryKnowledgeGraph
    from .vector_store import ChemistryVectorStore
    from .textbook_retrieval import NCERTTextbookRetriever
    from .graph_communities import ChemistryCommunityGraph
    from .cross_chapter_pairer import CrossChapterPairer

__all__ = [
    "HybridGraphRAG",
    "ChemistryKnowledgeGraph",
    "ChemistryVectorStore",
    "NCERTTextbookRetriever",
    "ChemistryCommunityGraph",
    "CrossChapterPairer",
]

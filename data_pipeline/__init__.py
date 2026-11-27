"""
Data Pipeline Package
=====================
Data extraction, PDF chunking, and vector database population utilities:
- data_preprocessing.py: Cleans raw NTA chemistry questions
- populate_vector_db.py: Chunks and embeds NTA questions into Qdrant
"""

from .data_preprocessing import (
    ChemistryDataPreprocessor,
    load_full_nta_corpus,
    is_text_only,
    clean_dataset,
)
from .populate_vector_db import populate_database

__all__ = [
    "ChemistryDataPreprocessor",
    "load_full_nta_corpus",
    "is_text_only",
    "clean_dataset",
    "populate_database",
]

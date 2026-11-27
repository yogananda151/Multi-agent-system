"""
Evaluation Package
==================
Formal benchmarking and difficulty estimation:
- 4-metric evaluation (Relevance, Correctness, Distractor Quality, Cross-Domain Diversity)
- Automated Bloom's cognitive taxonomy & difficulty estimator
"""

from .evaluate_quality import QualityEvaluator, evaluate_questions
from .difficulty_estimator import DifficultyEstimator

__all__ = [
    "QualityEvaluator",
    "evaluate_questions",
    "DifficultyEstimator",
]

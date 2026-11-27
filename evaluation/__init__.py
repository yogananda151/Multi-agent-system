"""
Evaluation Package
==================
Formal benchmarking and difficulty estimation:
- 4-metric evaluation (Relevance, Correctness, Distractor Quality, Cross-Domain Diversity)
- Automated Bloom's cognitive taxonomy & difficulty estimator
"""

try:
    from evaluate_quality import QualityEvaluator
    from difficulty_estimator import DifficultyEstimator
except ImportError:
    from .evaluate_quality import QualityEvaluator
    from .difficulty_estimator import DifficultyEstimator

__all__ = [
    "QualityEvaluator",
    "DifficultyEstimator",
]

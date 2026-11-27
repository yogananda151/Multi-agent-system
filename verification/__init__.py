"""
Deterministic Verification Module for JEE Chemistry Multi-Agent System.
Recomputes answer keys programmatically without LLM dependency.
"""

from .deterministic_validator import DeterministicValidator
from .chempy_validator import ChempyValidator
from .self_critic import SelfCriticEvaluator

# Convenient aliases
ChemPyValidator = ChempyValidator
SelfCritic = SelfCriticEvaluator

__all__ = [
    "DeterministicValidator",
    "ChempyValidator",
    "ChemPyValidator",
    "SelfCriticEvaluator",
    "SelfCritic",
]

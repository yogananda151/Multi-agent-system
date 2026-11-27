"""
difficulty_estimator.py
Cognitive Load Theory Difficulty Estimator (Beyond Paper C).
Predicts Easy / Moderate / Hard difficulty from:
  1. Bloom's Taxonomy level (Remember, Understand, Apply, Analyze, Evaluate, Create)
  2. Distinct concept count (single = Easy, two = Moderate, three+ = Hard)
  3. Mathematical / formula derivation step count
"""

import re
from typing import Dict, Any


BLOOM_CUES = [
    ("Create", ["design", "synthesize", "propose", "formulate"], 5),
    ("Evaluate", ["assertion", "reason", "justify", "whether", "correct explanation", "compare"], 4),
    ("Analyze", ["match", "column i", "diagram", "plot", "graph", "cross-chapter", "coupled", "difference between"], 3),
    ("Apply", ["calculate", "determine", "find", "percentage", "rate constant", "activation energy", "mass", "moles", "reacted"], 2),
    ("Understand", ["explain", "predict", "hybridization", "shape", "geometry", "according to"], 1),
    ("Remember", ["formula", "state", "define", "name of"], 0),
]


class DifficultyEstimator:
    """Estimates question difficulty using Cognitive Load Theory heuristics."""

    @staticmethod
    def _detect_bloom_level(text: str) -> tuple:
        low = text.lower()
        for level, cues, weight in BLOOM_CUES:
            if any(c in low for c in cues):
                return level, weight
        return "Apply", 2

    @staticmethod
    def _count_concepts(q: Dict[str, Any]) -> int:
        text = f"{q.get('question', '')} {q.get('explanation', '')}".lower()
        concepts = 0

        concept_patterns = [
            r"first[- ]order|zero[- ]order|half[- ]life|rate constant",
            r"arrhenius|activation energy|1/t",
            r"gibbs|enthalpy|entropy|thermodynamic",
            r"nernst|cell potential|e°?cell|electrochem",
            r"equilibrium|k_?eq|k_?c|k_?p|van 't hoff",
            r"vsepr|hybridi[sz]ation|lone pair|molecular geometry",
            r"chiral|stereochem|enantiomer|sn1|sn2",
            r"combustion|stoichiometry|molar mass|mole",
            r"crystal field|ligand|magnetic moment|coordination",
            r"degree of unsaturation|dbe|aromatic|functional group",
        ]
        for pat in concept_patterns:
            if re.search(pat, text):
                concepts += 1

        if q.get("cross_chapter_coupling"):
            concepts = max(concepts + 1, 3)
        if isinstance(q.get("column_1"), dict):
            concepts = max(concepts, 3)
        if q.get("question_format") == "Assertion-Reason":
            concepts = max(concepts, 2)
        if q.get("image_path") or q.get("generated_image"):
            concepts = max(concepts, 2)

        return max(1, concepts)

    @staticmethod
    def _count_math_steps(q: Dict[str, Any]) -> int:
        expl = str(q.get("explanation", ""))
        # Count equation assignments, log evaluations, or explicit step markers (ignore unit slashes like mol/L)
        eq_steps = re.findall(r"(=|ln\s*\(|log\s*\(|sqrt|step\s*\d+)", expl, re.IGNORECASE)
        return min(len(eq_steps), 8)

    @classmethod
    def estimate(cls, q: Dict[str, Any]) -> Dict[str, Any]:
        """Returns estimated difficulty ('Easy'|'Moderate'|'Hard') plus cognitive load telemetry."""
        stem = str(q.get("question", ""))
        expl = str(q.get("explanation", ""))
        combined = f"{stem} {expl}"

        bloom_level, bloom_weight = cls._detect_bloom_level(combined)
        concept_count = cls._count_concepts(q)
        math_steps = cls._count_math_steps(q)

        # Cognitive load score combines intrinsic element interactivity + Bloom + derivation steps
        load_score = round(concept_count * 1.3 + bloom_weight * 0.50 + min(math_steps, 5) * 0.30, 2)

        if q.get("cross_chapter_coupling") or isinstance(q.get("column_1"), dict) or concept_count >= 3 or load_score >= 5.6:
            est = "Hard"
        elif concept_count == 2 or (3.2 <= load_score < 5.6):
            est = "Moderate"
        else:
            est = "Easy"

        requested = str(q.get("difficulty", "Moderate")).strip().title()
        # Normalize Medium -> Moderate
        if requested == "Medium":
            requested = "Moderate"

        return {
            "requested_difficulty": requested,
            "estimated_difficulty": est,
            "calibrated": (requested == est),
            "bloom_level": bloom_level,
            "concept_count": concept_count,
            "math_steps": math_steps,
            "cognitive_load_score": load_score,
        }

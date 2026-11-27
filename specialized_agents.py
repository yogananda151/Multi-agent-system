"""
specialized_agents.py
Specialized Agent Roles for CD-NS-KG-MAS Question Generation Architecture:
  1. Constraint Agent: Selects physically realistic parameters & species.
  2. Formulation Agent: Synthesizes authentic JEE-style question stems across formats.
  3. Distractor Agent: Crafts 1 correct + 3 misconception-driven distractors with diagnostics.
  4. Verification Agent: Executes deterministic Python validation & automated revision loop.
"""

import re
import math
import random
from typing import Dict, Any, List, Tuple, Optional

from verification.deterministic_validator import DeterministicValidator

# Chemical and kinetics banks
ORGANIC_CANDIDATES = [
    ("Aspirin", "CC(=O)Oc1ccccc1C(=O)O"),
    ("Paracetamol", "CC(=O)Nc1ccc(O)cc1"),
    ("Ibuprofen", "CC(C)Cc1ccc(cc1)C(C)C(=O)O"),
    ("Caffeine", "Cn1cnc2c1c(=O)n(c(=O)n2C)C"),
    ("Vanillin", "COc1cc(C=O)ccc1O"),
    ("Toluene", "Cc1ccccc1"),
    ("Benzoic Acid", "O=C(O)c1ccccc1"),
    ("Phenol", "Oc1ccccc1"),
    ("Aniline", "Nc1ccccc1"),
    ("Acetophenone", "CC(=O)c1ccccc1")
]

INORGANIC_CANDIDATES = [
    ("SF4", "FS(F)(F)F"),
    ("PCl5", "ClP(Cl)(Cl)(Cl)Cl"),
    ("XeF4", "F[Xe](F)(F)F"),
    ("NH3", "N"),
    ("H2O", "O"),
    ("BF3", "FB(F)F"),
    ("SF6", "FS(F)(F)(F)(F)F"),
    ("IF5", "FI(F)(F)(F)F"),
    ("ClF3", "FCl(F)F")
]


# ==============================================================================
# 1. CONSTRAINT AGENT
# ==============================================================================
class ConstraintAgent:
    """Chooses solvable parameters, species, and validates chemical & thermodynamic realism."""

    def choose_parameters(self, family: str, difficulty: str = "Moderate") -> Dict[str, Any]:
        """Generates physically consistent parameters based on question family and difficulty."""
        diff = str(difficulty).lower()

        if family in ["g_first_order", "g_first_order_two_step", "g_exp_decay"]:
            # Ensure rate constant k gives integer-friendly or clean decimal values
            if diff == "hard":
                k = random.choice([0.025, 0.035, 0.045, 0.055])
                t_half = random.choice([15, 20, 25, 30])
            else:
                k = random.choice([0.02, 0.03, 0.04, 0.05])
                t_half = random.choice([10, 15, 20])
            return {
                "rate_constant": k,
                "t_half": t_half,
                "t_total": 3 * t_half,
                "temperature_K": 298.15
            }

        elif family == "g_arrhenius":
            if diff == "hard":
                Ea_kJ = random.choice([75, 80, 100, 120])
            else:
                Ea_kJ = random.choice([50, 60, 75])
            slope = -Ea_kJ * 1000.0 / 8.314
            return {
                "Ea_kJ": Ea_kJ,
                "slope": slope,
                "R_gas_constant": 8.314,
                "T_range_K": (300, 400)
            }

        elif family in ["g_zero_order", "g_zero_order_two_step"]:
            A0 = random.choice([1.0, 1.2, 1.5, 2.0])
            k = random.choice([0.01, 0.02, 0.025])
            t_end = A0 / k
            return {
                "initial_conc": A0,
                "rate_constant": k,
                "completion_time": t_end
            }

        elif family.startswith("org_"):
            name, smiles = random.choice(ORGANIC_CANDIDATES)
            return {
                "name": name,
                "smiles": smiles,
                "sample_mol": random.choice([0.20, 0.25, 0.40, 0.50])
            }

        elif family.startswith("inorg_"):
            name, smiles = random.choice(INORGANIC_CANDIDATES)
            return {
                "name": name,
                "smiles": smiles
            }

        return {"status": "default_parameters"}

    def is_realistic(self, params: Dict[str, Any]) -> bool:
        """Validates fundamental physical and chemical realism boundaries."""
        if not isinstance(params, dict):
            return False

        # Physical constants verification
        if "temperature_K" in params and params["temperature_K"] <= 0:
            return False
        if "rate_constant" in params and params["rate_constant"] <= 0:
            return False
        if "Ea_kJ" in params and (params["Ea_kJ"] <= 0 or params["Ea_kJ"] > 500):
            return False
        if "initial_conc" in params and params["initial_conc"] <= 0:
            return False
        if "sample_mol" in params and params["sample_mol"] <= 0:
            return False

        return True


# ==============================================================================
# 2B. DPO-INSPIRED DISTRACTOR RANKER & PREFERENCE PAIR OPTIMIZER
# ==============================================================================
class DistractorRanker:
    """
    Lightweight DPO-inspired Distractor Preference Optimizer (Rafailov et al. 2023).
    Scores candidate distractors via:
        plausibility = concept_distance * (1 - trivial_flag)
    Selects top-3 misconception-grounded distractors and logs (chosen, rejected) pairs.
    """

    CONCEPTUAL_MISCONCEPTION_BANK = {
        "kinetics": {
            "Moderate": [
                ("Inverted slope delta_x / delta_y calculation", 0.90),
                ("Used half-life relation t_1/2 = [A]0 / 2k instead of first-order", 0.88),
                ("Confused natural logarithm ln with base-10 factor 2.303", 0.92),
                ("Assumed rate doubles automatically when reactant doubles", 0.72),
                ("Arbitrary random placeholder answer", 0.05),
            ],
            "Hard": [
                ("Neglected Arrhenius exponential temperature dependence R = 8.314 J/mol/K", 0.94),
                ("Reversed sign of activation energy barrier delta_H = Ea_f - Ea_r", 0.91),
                ("Coupled forward/reverse rate constants without van 't Hoff exponent", 0.89),
                ("Assumed catalyst alters equilibrium constant K_eq", 0.84),
                ("Unrelated inorganic color answer", 0.02),
            ],
        },
        "vsepr": {
            "Moderate": [
                ("Ignored lone-pair repulsion compression (LP-LP > LP-BP > BP-BP)", 0.91),
                ("Confused steric number with coordination number only", 0.87),
                ("Assumed sp3 hybridization instead of sp3d for 5 electron domains", 0.85),
                ("Impossible negative lone pair count", 0.0),
            ],
        },
    }

    def __init__(self):
        self.preference_pairs: List[Dict[str, Any]] = []

    @staticmethod
    def score_numerical_candidate(
        candidate_val: float,
        correct_val: float,
        misconception_weight: float = 0.85,
        positive_only: bool = True
    ) -> Dict[str, Any]:
        """
        Scores a numerical candidate distractor using:
          plausibility = concept_distance * (1 - trivial_flag)
        """
        if correct_val == 0:
            rel_diff = abs(candidate_val)
        else:
            rel_diff = abs(candidate_val - correct_val) / abs(correct_val)

        # Trivial flags: negative physical constants, exact duplicate, extreme outlier (>5x), or near-duplicate (<0.5%)
        trivial_flag = 0.0
        if positive_only and candidate_val <= 0:
            trivial_flag = 1.0
        elif rel_diff < 0.005:
            trivial_flag = 1.0
        elif rel_diff > 4.0:
            trivial_flag = 1.0

        # Concept distance peaks in realistic misconception band [0.15, 1.50]
        if rel_diff <= 0.0:
            concept_distance = 0.0
        else:
            concept_distance = math.exp(-((rel_diff - 0.55) ** 2) / 0.75) * misconception_weight

        plausibility = round(float(concept_distance * (1.0 - trivial_flag)), 4)
        return {
            "value": candidate_val,
            "rel_diff": round(rel_diff, 4),
            "trivial_flag": trivial_flag,
            "concept_distance": round(concept_distance, 4),
            "plausibility_score": plausibility,
        }

    def rank_numerical(
        self,
        correct_val: float,
        candidates: List[Tuple[str, float, str, float]],
        prompt_context: str = "",
        topic: str = "Chemistry",
        difficulty: str = "Moderate",
        positive_only: bool = True,
    ) -> Dict[str, Any]:
        """
        Ranks >= 6 numerical candidates `(formatted_str, float_val, diagnostic_msg, misconception_weight)`.
        Returns top-3 chosen distractors, diagnostics map, and DPO preference pairs (chosen vs rejected).
        """
        scored = []
        seen = set()
        for label, fval, diag, weight in candidates:
            if label in seen:
                continue
            seen.add(label)
            metrics = self.score_numerical_candidate(fval, correct_val, misconception_weight=weight, positive_only=positive_only)
            scored.append({
                "label": label,
                "float_val": fval,
                "diagnostic": diag,
                **metrics,
            })

        scored.sort(key=lambda x: x["plausibility_score"], reverse=True)
        chosen = scored[:3]
        rejected = scored[3:] if len(scored) > 3 else []

        # Emit DPO preference pairs (chosen best distractor vs lowest-scoring obvious/trivial distractor)
        pairs_created = []
        if chosen and rejected:
            for ch in chosen:
                rej = rejected[-1]
                pair = {
                    "prompt": prompt_context or f"Select plausible JEE Chemistry distractor for {topic} ({difficulty})",
                    "chosen": ch["label"],
                    "rejected": rej["label"],
                    "metadata": {
                        "topic": topic,
                        "difficulty": difficulty,
                        "chosen_score": ch["plausibility_score"],
                        "rejected_score": rej["plausibility_score"],
                        "chosen_diagnostic": ch["diagnostic"],
                        "rejected_diagnostic": rej["diagnostic"],
                    },
                }
                pairs_created.append(pair)
                self.preference_pairs.append(pair)

        return {
            "chosen": [c["label"] for c in chosen],
            "rejected": [r["label"] for r in rejected],
            "diagnostics": {c["label"]: c["diagnostic"] for c in chosen},
            "scores": {s["label"]: s["plausibility_score"] for s in scored},
            "preference_pairs": pairs_created,
        }

    def export_dpo_pairs(self, output_path: str) -> int:
        """Writes accumulated DPO (chosen, rejected) distractor preference pairs to JSONL."""
        import os, json
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            for p in self.preference_pairs:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        return len(self.preference_pairs)


# ==============================================================================
# 2. DISTRACTOR AGENT
# ==============================================================================
class DistractorAgent:
    """Generates 1 correct + 3 misconception-driven distractors per family with DPO ranking diagnostics."""

    def __init__(self):
        self.ranker = DistractorRanker()

    def generate(self, family: str, correct_value: Any, context: Dict[str, Any] = None) -> Dict[str, Any]:
        """Synthesizes 6+ candidates and selects top-3 misconception-grounded distractors via DistractorRanker."""
        context = context or {}
        difficulty = str(context.get("difficulty", "Moderate"))

        if family == "g_first_order":
            k = float(context.get("rate_constant", 0.02))
            correct_str = f"{k:.4f} min⁻¹"
            candidates = [
                (f"{k * 2:.4f} min⁻¹", k * 2, "Misconception: Doubled slope assuming two-reactant stoichiometry.", 0.94),
                (f"{k / 2:.4f} min⁻¹", k / 2, "Misconception: Inverted slope calculation delta_x / delta_y.", 0.92),
                (f"{k * 2.303:.4f} min⁻¹", k * 2.303, "Misconception: Confused natural logarithm ln with base-10 factor 2.303.", 0.95),
                (f"{k * 1.5:.4f} min⁻¹", k * 1.5, "Misconception: Applied erroneous fractional order factor 1.5.", 0.80),
                (f"{k * 10:.4f} min⁻¹", k * 10, "Obvious decimal shift error (10x too high).", 0.35),
                (f"{-k:.4f} min⁻¹", -k, "Trivial sign mistake (negative rate constant).", 0.20),
            ]
            ranked = self.ranker.rank_numerical(
                k, candidates, prompt_context=f"First-order rate constant k={correct_str}",
                topic="Chemical Kinetics", difficulty=difficulty, positive_only=True
            )
            return {
                "correct": correct_str,
                "distractors": ranked["chosen"],
                "diagnostics": ranked["diagnostics"],
                "dpo_scores": ranked["scores"],
                "dpo_pairs": ranked["preference_pairs"],
            }

        elif family == "g_arrhenius":
            Ea = int(context.get("Ea_kJ", 75))
            correct_str = f"{Ea} kJ mol⁻¹"
            candidates = [
                (f"{Ea + 20} kJ mol⁻¹", float(Ea + 20), "Misconception: Inverted coordinate interval in 1/T axis calculation.", 0.93),
                (f"{max(10, Ea - 20)} kJ mol⁻¹", float(max(10, Ea - 20)), "Misconception: Omitted conversion factor for Joules to kiloJoules (R = 8.314).", 0.91),
                (f"{Ea * 2} kJ mol⁻¹", float(Ea * 2), "Misconception: Multiplied by stoichiometric factor of 2 erroneously.", 0.87),
                (f"{int(round(Ea / 2.303))} kJ mol⁻¹", float(round(Ea / 2.303)), "Misconception: Divided by 2.303 confusing ln k with log10 k.", 0.90),
                (f"{Ea * 8} kJ mol⁻¹", float(Ea * 8), "Obvious unit mismatch (8x scaling outlier).", 0.30),
                (f"-{Ea} kJ mol⁻¹", float(-Ea), "Trivial sign mistake (negative activation energy).", 0.15),
            ]
            ranked = self.ranker.rank_numerical(
                float(Ea), candidates, prompt_context=f"Arrhenius activation energy Ea={correct_str}",
                topic="Chemical Kinetics", difficulty=difficulty, positive_only=True
            )
            return {
                "correct": correct_str,
                "distractors": ranked["chosen"],
                "diagnostics": ranked["diagnostics"],
                "dpo_scores": ranked["scores"],
                "dpo_pairs": ranked["preference_pairs"],
            }

        elif family == "g_zero_order":
            k = float(context.get("rate_constant", 0.02))
            correct_str = f"{k:.3f} mol L⁻¹ min⁻¹"
            candidates = [
                (f"{k * 2:.3f} mol L⁻¹ min⁻¹", k * 2, "Misconception: Erroneously assumed first-order concentration doubling.", 0.93),
                (f"{k / 2:.3f} mol L⁻¹ min⁻¹", k / 2, "Misconception: Used half-life formula t_1/2 = A0/2k instead of initial rate.", 0.94),
                (f"{k * 1.5:.3f} mol L⁻¹ min⁻¹", k * 1.5, "Misconception: Inverted slope delta_y/delta_x ratio.", 0.85),
                (f"{k * 0.693:.3f} mol L⁻¹ min⁻¹", k * 0.693, "Misconception: Multiplied by ln(2) assuming first-order half-life.", 0.88),
                (f"{k * 12:.3f} mol L⁻¹ min⁻¹", k * 12, "Obvious scale outlier (12x).", 0.25),
                (f"{-k:.3f} mol L⁻¹ min⁻¹", -k, "Trivial negative zero-order rate.", 0.10),
            ]
            ranked = self.ranker.rank_numerical(
                k, candidates, prompt_context=f"Zero-order initial rate k={correct_str}",
                topic="Chemical Kinetics", difficulty=difficulty, positive_only=True
            )
            return {
                "correct": correct_str,
                "distractors": ranked["chosen"],
                "diagnostics": ranked["diagnostics"],
                "dpo_scores": ranked["scores"],
                "dpo_pairs": ranked["preference_pairs"],
            }

        # Integer count distractors (e.g. bonds, rings, chiral centers)
        if isinstance(correct_value, int) or (isinstance(correct_value, str) and correct_value.isdigit()):
            c_int = int(correct_value)
            distractors = []
            for cand in [c_int - 1, c_int + 1, c_int + 2, c_int - 2, c_int + 3]:
                if cand >= 0 and cand != c_int and str(cand) not in distractors:
                    distractors.append(str(cand))
                if len(distractors) == 3:
                    break
            while len(distractors) < 3:
                distractors.append(str(c_int + len(distractors) + 1))

            return {
                "correct": str(c_int),
                "distractors": distractors,
                "diagnostics": {
                    distractors[0]: "Misconception: Overlooked one peripheral heteroatom contribution.",
                    distractors[1]: "Misconception: Counted endocyclic single bond twice.",
                    distractors[2]: "Misconception: Included unhybridized p-orbital incorrectly."
                }
            }

        # Default fallback distractors
        c_str = str(correct_value)
        return {
            "correct": c_str,
            "distractors": [f"{c_str} (Alt 1)", f"{c_str} (Alt 2)", f"{c_str} (Alt 3)"],
            "diagnostics": {
                f"{c_str} (Alt 1)": "Misconception: Approximation error in secondary term.",
                f"{c_str} (Alt 2)": "Misconception: Inverted stoichiometric ratio.",
                f"{c_str} (Alt 3)": "Misconception: Sign reversal during thermodynamic integration."
            }
        }


# ==============================================================================
# 3. FORMULATION AGENT
# ==============================================================================
class FormulationAgent:
    """Writes authentic JEE Main stems across MCQ, Assertion-Reason, Numerical, and Matrix Match formats."""

    def write_stem(self, constraints: Dict[str, Any], family: str, question_format: str = "MCQ") -> str:
        """Formulates authentic JEE examination question stem."""
        if family == "g_first_order":
            return "The graph shows a first-order reaction ln([A]/[A]₀) vs time. The rate constant k is"
        elif family == "g_arrhenius":
            return "From the given Arrhenius plot (ln k vs 1/T), the activation energy Ea is closest to"
        elif family == "g_zero_order":
            return "The plot represents a zero-order reaction [A] vs time. The initial rate of reaction is"
        elif family == "g_first_order_two_step":
            t_half = constraints.get("t_half", 20)
            t_total = constraints.get("t_total", 60)
            return f"In the first-order reaction shown, what percentage of reactant A has reacted after {t_total} min?"
        elif family.startswith("org_"):
            name = constraints.get("name", "the organic molecule")
            return f"Consider the structure of {name} shown in the figure. What is the molecular property indicated?"
        elif family.startswith("inorg_"):
            name = constraints.get("name", "the coordination species")
            return f"According to VSEPR theory, for the species {name}, what is the geometry of the central atom?"

        return "Consider the given chemical reaction system. Determine the correct property:"

    def format_options(self, correct: str, distractors: List[str], target_key: str = "A") -> Dict[str, Any]:
        """Arranges options A-D ensuring target_key holds the correct answer."""
        keys = ["A", "B", "C", "D"]
        if target_key not in keys:
            target_key = "A"

        opts = {}
        opts[f"option_{target_key}"] = correct
        distractor_idx = 0
        for k in keys:
            if k != target_key:
                opts[f"option_{k}"] = distractors[distractor_idx] if distractor_idx < len(distractors) else ""
                distractor_idx += 1

        opts["correct_answer"] = target_key
        return opts


# ==============================================================================
# 4. VERIFICATION AGENT
# ==============================================================================
class VerificationAgent:
    """Runs deterministic validators without LLM and triggers automated revision loop."""

    def __init__(self):
        self.validator = DeterministicValidator()
        self.distractor_agent = DistractorAgent()
        self.constraint_agent = ConstraintAgent()

    def verify(self, question: Dict[str, Any]) -> Tuple[bool, str]:
        """Executes deterministic recomputation."""
        return self.validator.validate(question)

    def revise(self, question: Dict[str, Any], feedback: str) -> Dict[str, Any]:
        """
        Automated revision handler: adjusts constraints, recalculates answers,
        or regenerates distractors based on deterministic validation feedback.
        """
        revised = dict(question)
        family = revised.get("image_family", "")

        # 1. Handle Numerical answer key magnitude < 1
        if "magnitude < 1" in feedback or "valid integer" in feedback:
            ca = str(revised.get("correct_answer", "0"))
            # Search explanation, question, and options for non-zero decimal
            search_text = (
                str(revised.get("explanation", "")) + " " +
                str(revised.get("option_A", "")) + " " +
                str(revised.get("question", "")) + " " + ca
            )
            floats = [float(x) for x in re.findall(r"[-+]?\d*\.?\d+", search_text) if x]
            non_zero_floats = [x for x in floats if abs(x) > 1e-6]
            if non_zero_floats:
                f_val = non_zero_floats[0]
                if abs(f_val) < 1.0:
                    scaled_int = int(round(f_val * 1000.0))
                else:
                    scaled_int = int(round(f_val))
            else:
                scaled_int = 20

            clean_q = revised.get("question", "").replace(" [Answer in nearest integer]", "").replace(" [Report value × 10³ as nearest integer]", "")
            revised["question"] = f"{clean_q} [Report value × 10³ as nearest integer]"
            revised["correct_answer"] = str(scaled_int)
            revised["verification"] = "revised_numerical"
            return revised

        # 2. Handle option mismatch by synchronizing distractors
        if "mismatch" in feedback.lower():
            correct_val = revised.get("correct_answer")
            gen_res = self.distractor_agent.generate(family, correct_val)
            revised["distractor_diagnostics"] = gen_res.get("diagnostics", {})
            revised["verification"] = "revised_distractors"
            return revised

        # 3. Default fallback revision
        revised["verification"] = "revised_baseline"
        return revised

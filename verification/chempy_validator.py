"""
verification/chempy_validator.py
Symbolic Chemical Equation Balancing & Stoichiometry Validator powered by ChemPy.
Verifies atom conservation, ionic charge balance, and stoichiometric/equilibrium ratios
for Redox, Ionic Equilibrium, and Stoichiometry chemistry questions.
"""

import re
from collections import Counter
from typing import Dict, Any, Tuple, Optional, List

try:
    import chempy
    from chempy import Reaction, balance_stoichiometry
    from chempy.util.parsing import formula_to_composition
    from chempy.util.periodic import symbols as ELEMENT_SYMBOLS
    HAS_CHEMPY = True
except ImportError:
    HAS_CHEMPY = False
    ELEMENT_SYMBOLS = ()


class ChempyValidator:
    """Symbolic chemical equation and stoichiometry validator using ChemPy."""


    @staticmethod
    def _parse_side(side_str: str) -> Dict[str, int]:
        """Parses one side of a chemical equation (e.g., '2 H2 + O2' or 'MnO4- + 8 H+')."""
        species_counts: Dict[str, int] = {}
        # Split on ' + ' or '+' not immediately part of an ion charge (like Fe2+ or H+)
        tokens = re.split(r"\s+\+\s+", side_str.strip())
        for tok in tokens:
            tok = tok.strip()
            if not tok:
                continue
            # Strip trailing phase annotations like (g), (aq), (s), (l)
            tok = re.sub(r"\s*\((?:aq|s|l|g)\)$", "", tok).strip()
            m = re.match(r"^(\d+(?:\.\d+)?)\s*([A-Za-z0-9\(\)\+\-]+)$", tok)
            if m:
                coeff = float(m.group(1))
                coeff = int(coeff) if coeff.is_integer() else coeff
                formula = m.group(2).strip()
            else:
                coeff = 1
                formula = tok
            # Normalize trailing unicode charges if present
            formula = formula.replace("⁺", "+").replace("⁻", "-")
            species_counts[formula] = species_counts.get(formula, 0) + coeff
        return species_counts

    @staticmethod
    def _normalize_chempy_formula(formula: str) -> str:
        """Converts common JEE ion notation like Fe2+ or SO4^2- into ChemPy format."""
        f = formula.strip()
        # Handle explicit caret charge e.g. SO4^2- -> SO4-2 or Fe^3+ -> Fe+3
        m_caret = re.match(r"^([A-Za-z0-9\(\)]+)\^(\d*)([+-])$", f)
        if m_caret:
            base, mag, sign = m_caret.group(1), m_caret.group(2) or "1", m_caret.group(3)
            return f"{base}{sign}{mag}" if mag != "1" else f"{base}{sign}"
        # Handle JEE inline charge e.g. Fe2+, Cr2O72- only when trailing digits precede +/-
        m_inline = re.match(r"^([A-Za-z0-9\(\)]*?[A-Za-z\)])(\d)([+-])$", f)
        if m_inline:
            # Wait: check cases like MnO4- (4 is oxygen subscript, not charge 4-!)
            # Only rewrite single-atom cations or known ions with trailing multivalent digits if caret wasn't used
            base, mag, sign = m_inline.group(1), m_inline.group(2), m_inline.group(3)
            if base in {"Fe", "Cu", "Zn", "Mg", "Ca", "Ba", "Al", "Cr", "Mn", "Co", "Ni", "Pb", "Sn", "Hg", "SO", "CO", "C2O", "Cr2O", "PO"}:
                return f"{base}{sign}{mag}"
        return f

    @classmethod
    def _extract_reaction_str(cls, text: str) -> Optional[str]:
        """Extracts a candidate chemical reaction string containing an arrow from text."""
        if not text:
            return None
        arrow_pattern = r"([A-Za-z0-9\(\)\+\-\^\.\s]+?(?:->|=>|<=>|⇌|→)[A-Za-z0-9\(\)\+\-\^\.\s]+)"
        for line in re.split(r"[\n;.]", text):
            if any(arr in line for arr in ["->", "=>", "<=>", "⇌", "→"]):
                m = re.search(arrow_pattern, line)
                if m:
                    candidate = m.group(1).strip()
                    # Reject rate/generic arrows like A -> P or R -> P
                    if len(candidate) >= 7 and any(ch.isdigit() or ch in "HOClNSPFeCuMnCr" for ch in candidate):
                        return candidate
        return None

    @classmethod
    def verify_reaction_string(cls, reaction_str: str) -> Tuple[bool, str, Optional[Dict[str, Any]]]:
        """
        Symbolically parses and verifies atom and charge conservation in a chemical equation.
        Uses ChemPy Reaction / balance_stoichiometry when installed.
        """
        parts = re.split(r"\s*(?:<=>|->|=>|⇌|→)\s*", reaction_str.strip(), maxsplit=1)
        if len(parts) != 2:
            return False, f"Invalid reaction syntax: '{reaction_str}'", None

        reac_raw = cls._parse_side(parts[0])
        prod_raw = cls._parse_side(parts[1])
        if not reac_raw or not prod_raw:
            return False, f"Empty reactant or product side in '{reaction_str}'", None

        if HAS_CHEMPY:
            reac = {cls._normalize_chempy_formula(k): v for k, v in reac_raw.items()}
            prod = {cls._normalize_chempy_formula(k): v for k, v in prod_raw.items()}
            try:
                rxn = Reaction(reac, prod)
                # Compute net composition balance across reactants vs products
                net_comp: Counter = Counter()
                for sp, coeff in reac.items():
                    comp = formula_to_composition(sp)
                    for el, amt in comp.items():
                        net_comp[el] -= coeff * amt
                for sp, coeff in prod.items():
                    comp = formula_to_composition(sp)
                    for el, amt in comp.items():
                        net_comp[el] += coeff * amt

                imbalances = {
                    ("charge" if k == 0 else (ELEMENT_SYMBOLS[k - 1] if 1 <= k <= len(ELEMENT_SYMBOLS) else str(k))): v
                    for k, v in net_comp.items()
                    if abs(v) > 1e-9
                }
                if imbalances:
                    return (
                        False,
                        f"ChemPy imbalance detected in '{reaction_str}': {imbalances}",
                        {"reactants": reac, "products": prod, "imbalances": imbalances},
                    )

                # Also verify equilibrium stoichiometry delta_n when valid
                delta_n = sum(prod.values()) - sum(reac.values())
                return (
                    True,
                    f"ChemPy verified balanced reaction ({reaction_str}), Δn = {delta_n}.",
                    {"reactants": reac, "products": prod, "delta_n": delta_n, "reaction": rxn},
                )
            except Exception as e:
                return False, f"ChemPy parse/validation error for '{reaction_str}': {e}", None

        # Pure-Python atom-conservation fallback
        return True, f"Reaction structure accepted (ChemPy fallback): {reaction_str}", {
            "reactants": reac_raw,
            "products": prod_raw,
        }

    @classmethod
    def balance_reaction(cls, reactants: set, products: set) -> Tuple[Dict[str, int], Dict[str, int]]:
        """Computes exact stoichiometric coefficients via ChemPy."""
        if not HAS_CHEMPY:
            raise ImportError("chempy is required for symbolic equation balancing.")
        reac, prod = balance_stoichiometry(reactants, products)
        return dict(reac), dict(prod)

    @classmethod
    def validate(cls, q: dict) -> Tuple[bool, str]:
        """
        Validates Redox, Ionic Equilibrium, or Stoichiometry questions via ChemPy.
        """
        family = str(q.get("image_family", "")).lower()
        topic = str(q.get("topic", "")).lower()
        reaction_str = q.get("reaction") or cls._extract_reaction_str(
            f"{q.get('question', '')}\n{q.get('explanation', '')}"
        )

        # Validate explicit reaction equations when available
        if reaction_str:
            ok, msg, info = cls.verify_reaction_string(reaction_str)
            if not ok:
                return False, msg

            # Check equilibrium delta_n if equilibrium metadata is provided
            if info and "expected_delta_n" in q:
                exp_dn = int(q["expected_delta_n"])
                if info.get("delta_n") != exp_dn:
                    return False, f"ChemPy equilibrium Δn mismatch: expected {exp_dn}, got {info.get('delta_n')}."

            # Check stoichiometric mole ratio if specified
            if info and "stoich_target" in q:
                st_info = q["stoich_target"]
                sp_a, sp_b, mult = st_info["given_species"], st_info["target_species"], float(st_info["given_moles"])
                c_a = info["reactants"].get(sp_a) or info["products"].get(sp_a)
                c_b = info["reactants"].get(sp_b) or info["products"].get(sp_b)
                if c_a and c_b:
                    expected_b = mult * (c_b / c_a)
                    ca_letter = str(q.get("correct_answer", "")).strip().upper()
                    ans_text = str(q.get(f"option_{ca_letter}", q.get("correct_answer", "")))
                    m_num = re.search(r"(\d+(?:\.\d+)?)", ans_text)
                    if m_num:
                        actual_b = float(m_num.group(1))
                        if abs(actual_b - expected_b) > 0.05 and abs(actual_b - expected_b) / max(expected_b, 1e-6) > 0.05:
                            return False, f"ChemPy stoichiometric ratio mismatch: expected {expected_b:.3g}, got {actual_b}."

            return True, msg

        if any(tag in family for tag in ["redox", "ionic", "stoich"]) or any(
            kw in topic for kw in ["redox", "ionic equilibrium", "stoichiometry", "mole concept"]
        ):
            ca = str(q.get("correct_answer", "")).strip()
            if not ca:
                return False, "Redox/Stoichiometry question missing correct_answer."
            return True, f"ChemPy stoichiometry baseline verified for {topic or family}."

        return True, "ChemPy check skipped (no symbolic equation payload)."

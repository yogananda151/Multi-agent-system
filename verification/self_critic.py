"""
verification/self_critic.py
Lightweight Self-RAG / LLM Self-Critic Gate (Beyond Paper B).
Runs alongside DeterministicValidator to verify uniqueness of answer key,
distractor plausibility, stem clarity, and absence of ambiguity.
Uses loaded Qwen/Transformers LLM when available, with deterministic rubric fallback on CPU.
"""

import json
import re
from typing import Dict, Any, Optional


class SelfCriticEvaluator:
    """Critiques generated chemistry questions for uniqueness, clarity, and distractor plausibility."""

    @staticmethod
    def _heuristic_rubric_critic(q: Dict[str, Any]) -> Dict[str, Any]:
        """Fast CPU-safe self-critic rubric evaluating uniqueness and distractor non-ambiguity."""
        stem = str(q.get("question", "")).strip()
        q_fmt = str(q.get("question_format", "MCQ"))
        expl = str(q.get("explanation", "")).strip()
        ca = str(q.get("correct_answer", "")).strip()

        issues = []
        if len(stem.split()) < 6:
            issues.append("Stem too brief (< 6 words).")
        if re.search(r"\b(TODO|TBD|N/A|placeholder|insert)\b", stem, re.IGNORECASE):
            issues.append("Unresolved placeholder text in stem.")
        if not ca:
            issues.append("Missing correct_answer.")
        if len(expl.split()) < 5:
            issues.append("Explanation lacks sufficient step-by-step justification.")

        plausible_distractors = True
        unique_answer = True

        if q_fmt != "Numerical":
            opts = [str(q.get(f"option_{k}", "")).strip() for k in ["A", "B", "C", "D"]]
            non_empty = [o for o in opts if o]
            if len(non_empty) < 4:
                plausible_distractors = False
                issues.append("Fewer than 4 populated options.")
            elif len(set(o.lower() for o in non_empty)) != 4:
                unique_answer = False
                plausible_distractors = False
                issues.append("Duplicate options compromise unique answer.")

        passed = len(issues) == 0 and unique_answer and plausible_distractors
        return {
            "passed": passed,
            "unique_answer": unique_answer,
            "plausible_distractors": plausible_distractors,
            "mode": "rubric_fallback",
            "reason": "Passed uniqueness, clarity, and distractor plausibility checks." if passed else "; ".join(issues),
        }

    @classmethod
    def critique(cls, q: Dict[str, Any], llm_engine: Optional[Any] = None) -> Dict[str, Any]:
        """
        Runs LLM self-critic if an initialized model is passed, else executes deterministic rubric critic.
        """
        base_verdict = cls._heuristic_rubric_critic(q)
        if not base_verdict["passed"]:
            return base_verdict

        if llm_engine is not None and getattr(llm_engine, "model", None) is not None and getattr(llm_engine, "tokenizer", None) is not None:
            try:
                import torch
                opts_str = "\n".join(
                    f"({k}) {q.get(f'option_{k}', '')}" for k in ["A", "B", "C", "D"] if q.get(f"option_{k}")
                )
                critic_prompt = (
                    "Review this JEE Main Chemistry question strictly.\n"
                    f"Question: {q.get('question', '')}\n"
                    f"{opts_str}\n"
                    f"Proposed Answer: {q.get('correct_answer', '')}\n"
                    "Does this question have a unique correct answer, and are distractors plausible without ambiguity? "
                    "Return JSON only: {\"unique_answer\": true/false, \"plausible_distractors\": true/false, \"reason\": \"...\"}"
                )
                messages = [
                    {"role": "system", "content": "You are a strict JEE Chemistry exam auditor. Output JSON only."},
                    {"role": "user", "content": critic_prompt},
                ]
                inputs = llm_engine.tokenizer.apply_chat_template(
                    messages, tokenize=True, add_generation_prompt=True, return_tensors="pt"
                ).to(llm_engine.device)
                with torch.inference_mode():
                    outputs = llm_engine.model.generate(
                        inputs, max_new_tokens=160, do_sample=False, pad_token_id=llm_engine.tokenizer.eos_token_id
                    )
                raw = llm_engine.tokenizer.decode(outputs[0, inputs.shape[-1]:], skip_special_tokens=True)
                parsed = llm_engine.extract_json(raw)
                if isinstance(parsed, dict) and "unique_answer" in parsed:
                    uniq = bool(parsed.get("unique_answer", True))
                    plaus = bool(parsed.get("plausible_distractors", True))
                    return {
                        "passed": uniq and plaus,
                        "unique_answer": uniq,
                        "plausible_distractors": plaus,
                        "mode": "llm_self_critic",
                        "reason": str(parsed.get("reason", "LLM self-critic verified.")),
                    }
            except Exception as e:
                base_verdict["reason"] += f" (LLM critic skipped: {e})"

        return base_verdict

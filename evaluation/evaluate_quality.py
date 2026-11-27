"""
evaluate_quality.py
Formal Evaluation Benchmark Suite (Paper Section VIII - 4 Metrics).
Computes and exports outputs/evaluation_report.json:
  1. Format Compliance Score
  2. Syllabus Compliance Score
  3. Verification Pass Rate
  4. Difficulty Calibration Score
"""

import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import json
import argparse
from datetime import datetime
from typing import List, Dict, Any, Optional

from config import (
    AGENT4_OUTPUT_JSON,
    DELETED_SYLLABUS_TOPICS,
    VERIFICATION_LOG_PATH,
    EVALUATION_REPORT_PATH,
)
from verification.deterministic_validator import DeterministicValidator
from evaluation.difficulty_estimator import DifficultyEstimator


class QualityEvaluator:
    """Formal 4-metric quality evaluator for generated chemistry questions."""
    @staticmethod
    def evaluate(questions: List[Dict[str, Any]], output_path: Optional[str] = None) -> Dict[str, Any]:
        return evaluate_questions(questions, output_path=output_path)


def check_format_compliance(q: Dict[str, Any]) -> Dict[str, Any]:
    """
    Checks JEE-style structure:
      - Required fields present (`question`, `correct_answer`, `explanation`, options A-D unless Numerical)
      - Stem word count in [20, 120] (relaxed lower bound only flagged transparently)
      - Each option word count in [2, 50] (canonical 1-token formulas/counts allowed when single-symbol)
      - Valid single-letter correct_answer (for MCQ / Assertion-Reason / Matrix-Match)
    """
    q_fmt = str(q.get("question_format", "MCQ"))
    stem = str(q.get("question", "")).strip()
    expl = str(q.get("explanation", "")).strip()
    ca = str(q.get("correct_answer", "")).strip()

    stem_words = len(stem.split())
    reasons = []

    if not stem or not expl or not ca:
        reasons.append("Missing required question, explanation, or correct_answer field.")

    if not (20 <= stem_words <= 120):
        reasons.append(f"Stem word count {stem_words} outside [20, 120].")

    if q_fmt == "Numerical":
        try:
            float(ca)
        except ValueError:
            reasons.append(f"Numerical correct_answer '{ca}' is not numeric.")
    else:
        if ca.upper() not in {"A", "B", "C", "D"}:
            reasons.append(f"Expected single-letter correct_answer A-D, got '{ca}'.")
        for letter in ["A", "B", "C", "D"]:
            opt = str(q.get(f"option_{letter}", "")).strip()
            if not opt:
                reasons.append(f"Missing option_{letter}.")
                continue
            w_cnt = len(opt.split())
            # Allow canonical single-token chemical formulas/numbers (e.g. 'C9H8O4', 'sp²', '4') only if <= 50 words
            if w_cnt > 50 or w_cnt == 0:
                reasons.append(f"option_{letter} word count {w_cnt} invalid.")
            elif w_cnt == 1 and q_fmt in ["Assertion-Reason", "Matrix-Match"]:
                reasons.append(f"option_{letter} word count {w_cnt} below [2, 50] for {q_fmt}.")

    if q_fmt == "Matrix-Match":
        if not isinstance(q.get("column_1"), dict) or not isinstance(q.get("column_2"), dict):
            reasons.append("Matrix-Match missing column_1 or column_2.")

    return {
        "compliant": len(reasons) == 0,
        "stem_word_count": stem_words,
        "reasons": reasons,
    }


def check_syllabus_compliance(q: Dict[str, Any]) -> Dict[str, Any]:
    """Checks that topic and stem keywords do not violate DELETED_SYLLABUS_TOPICS (2024-2026 JEE Main)."""
    topic = str(q.get("topic", "")).lower().strip()
    stem = str(q.get("question", "")).lower()

    violations = []
    for deleted in DELETED_SYLLABUS_TOPICS:
        if deleted in topic:
            violations.append(f"Deleted topic '{deleted}' matched topic '{topic}'.")
        elif len(deleted) > 8 and deleted in stem:
            violations.append(f"Deleted topic keyword '{deleted}' found in stem.")

    return {
        "compliant": len(violations) == 0,
        "violations": violations,
    }


def evaluate_questions(
    questions: List[Dict[str, Any]],
    verification_log_path: Optional[str] = VERIFICATION_LOG_PATH,
    output_path: Optional[str] = EVALUATION_REPORT_PATH,
) -> Dict[str, Any]:
    """Runs all 4 benchmark metrics across a list of generated questions and saves JSON report."""
    n = len(questions)
    if n == 0:
        report = {
            "total_questions": 0,
            "format_compliance_score": 0.0,
            "syllabus_compliance_score": 0.0,
            "verification_pass_rate": 0.0,
            "difficulty_calibration_score": 0.0,
            "overall_quality_score": 0.0,
            "per_question": [],
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
        if output_path:
            os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
            with open(output_path, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=4)
        return report

    fmt_ok = 0
    syl_ok = 0
    ver_ok = 0
    diff_ok = 0
    per_question = []

    for idx, q in enumerate(questions, start=1):
        fmt_res = check_format_compliance(q)
        syl_res = check_syllabus_compliance(q)
        v_passed, v_msg = DeterministicValidator.validate(q)
        diff_res = DifficultyEstimator.estimate(q)

        if fmt_res["compliant"]:
            fmt_ok += 1
        if syl_res["compliant"]:
            syl_ok += 1
        if v_passed:
            ver_ok += 1
        if diff_res["calibrated"]:
            diff_ok += 1

        per_question.append({
            "index": idx,
            "topic": q.get("topic", "General"),
            "question_format": q.get("question_format", "MCQ"),
            "format_compliance": fmt_res,
            "syllabus_compliance": syl_res,
            "deterministic_verified": v_passed,
            "verification_message": v_msg,
            "difficulty_calibration": diff_res,
        })

    # Include session candidate pass rate from verification_log.json if available
    session_ver_log = None
    if verification_log_path and os.path.exists(verification_log_path):
        try:
            with open(verification_log_path, "r", encoding="utf-8") as vf:
                session_ver_log = json.load(vf)
        except Exception:
            session_ver_log = None

    fmt_score = round(fmt_ok / n * 100.0, 2)
    syl_score = round(syl_ok / n * 100.0, 2)
    ver_score = round(ver_ok / n * 100.0, 2)
    diff_score = round(diff_ok / n * 100.0, 2)
    overall = round((fmt_score + syl_score + ver_score + diff_score) / 4.0, 2)

    report = {
        "total_questions": n,
        "format_compliance_score": fmt_score,
        "syllabus_compliance_score": syl_score,
        "verification_pass_rate": ver_score,
        "difficulty_calibration_score": diff_score,
        "overall_quality_score": overall,
        "session_verification_log": session_ver_log,
        "per_question": per_question,
        "timestamp": datetime.now().isoformat(timespec="seconds"),
    }

    if output_path:
        os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=4, ensure_ascii=False)
        print(f"Evaluation benchmark saved: {output_path}")

    return report


def main():
    parser = argparse.ArgumentParser(description="Evaluate generated JEE Chemistry questions on 4 paper metrics.")
    parser.add_argument("--input", type=str, default=AGENT4_OUTPUT_JSON, help="Path to generated questions JSON.")
    parser.add_argument("--output", type=str, default=EVALUATION_REPORT_PATH, help="Output evaluation report JSON.")
    args = parser.parse_args()

    if not os.path.exists(args.input):
        print(f"Input file not found: {args.input}")
        return

    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)
    questions = data.get("questions", []) if isinstance(data, dict) else data

    report = evaluate_questions(questions, output_path=args.output)
    print("\n" + "=" * 65)
    print("CD-NS-KG-MAS FORMAL EVALUATION BENCHMARK REPORT")
    print("=" * 65)
    print(f"Total Questions Evaluated    : {report['total_questions']}")
    print(f"1. Format Compliance Score   : {report['format_compliance_score']}%")
    print(f"2. Syllabus Compliance Score : {report['syllabus_compliance_score']}%")
    print(f"3. Verification Pass Rate    : {report['verification_pass_rate']}%")
    print(f"4. Difficulty Calibration    : {report['difficulty_calibration_score']}%")
    print(f"Overall Composite Score      : {report['overall_quality_score']}%")
    print("=" * 65)


if __name__ == "__main__":
    main()

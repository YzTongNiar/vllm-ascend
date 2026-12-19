# SPDX-License-Identifier: Apache-2.0
"""Pinned OpenAI GSM8K main test split and zero-shot final-answer scoring."""

import hashlib
import json
import re
from decimal import Decimal
from pathlib import Path

SOURCE = "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl"
SHA256 = "3730d312f6e3440559ace48831e51066acaca737f6eabec99bccb9e4b3c39d14"
_FINAL = re.compile(r"####[ \t]*([+-]?(?:[0-9]+|[0-9]{1,3}(?:,[0-9]{3})+)(?:\.[0-9]+)?)")


def prompt(question: str) -> str:
    """The caller applies the model's chat template once."""
    return (
        f"{question.strip()}\n\n"
        "Solve briefly. On the last line, write #### followed by the numerical answer only, without units."
    )


def final_number(text: str) -> Decimal | None:
    """Require a complete final line so a truncated calculation cannot count as an answer."""
    last = text.rstrip().rsplit("\n", 1)[-1].strip()
    match = _FINAL.fullmatch(last)
    return Decimal(match.group(1).replace(",", "")) if match else None


def correct(output: str, answer: str) -> bool:
    """Strict final-answer exact match against the original GSM8K solution."""
    prediction = final_number(output)
    return prediction is not None and prediction == final_number(answer)


def load_rows(path: str | Path) -> list[dict]:
    """Validate the full file before selecting any fixed subset of test rows."""
    data = Path(path).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != SHA256:
        raise ValueError(f"Expected official GSM8K main test SHA256 {SHA256}, got {digest}")
    rows = [json.loads(line) for line in data.splitlines()]
    if len(rows) != 1319 or len({r["question"] for r in rows}) != 1319:
        raise ValueError("Expected 1,319 unique GSM8K test questions")
    if any(not r["question"].strip() or final_number(r["answer"]) is None for r in rows):
        raise ValueError("Invalid question or missing GSM8K final answer")
    return rows

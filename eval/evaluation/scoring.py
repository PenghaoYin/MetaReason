"""Dependency-free answer extraction and scoring helpers."""

from __future__ import annotations


def extract_last_boxed(text: str) -> str:
    """Extract the final balanced ``\\boxed{...}`` expression."""
    marker = r"\boxed{"
    start = text.rfind(marker)
    if start < 0:
        return ""
    content_start = start + len(marker)
    depth = 1
    for index in range(content_start, len(text)):
        if text[index] == "{":
            depth += 1
        elif text[index] == "}":
            depth -= 1
            if depth == 0:
                return text[content_start:index].strip()
    return ""


def weighted_score(correctness: list[bool], base: float = 1.3) -> float:
    """Apply the paper's increasing sub-question weights."""
    if not correctness:
        return 0.0
    raw_weights = [base**index for index in range(len(correctness))]
    denominator = sum(raw_weights)
    return (
        sum(weight for correct, weight in zip(correctness, raw_weights) if correct)  # noqa: B905
        / denominator
    )

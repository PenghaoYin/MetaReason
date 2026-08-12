"""Reasoning prompts and benchmark-specific answer-format variants."""

from __future__ import annotations

from .multimodal import USER_PROMPT_MULTIMODAL
from .text import USER_PROMPT

_GEOQA_TEXT_BASE = (
    "After the reasoning is finished, provide the final answer or proof conclusion in the "
    "`<answer>\\boxed{...}</answer>` tags."
)
_GEOQA_TEXT_REPLACEMENT = (
    f"{_GEOQA_TEXT_BASE} If it is a multiple-choice question, please provide the **correct "
    "option's label** directly in the `<answer>\\boxed{Option}</answer>` tags **without "
    "including any other content**."
)
_BASE_MULTIMODAL_ANSWER = (
    "   - Provide the final answer or proof conclusion inside `<answer>\\boxed{...}</answer>`."
)
_GEOQA_MULTIMODAL_ANSWER = (
    f"{_BASE_MULTIMODAL_ANSWER}\n"
    "   - If it is a multiple-choice question, provide only the correct option label inside "
    "`<answer>\\boxed{Option}</answer>` and do not include any other content."
)
_GEOLAUX_REMINDER = (
    "【Reminder】\n"
    "- Since standard answers often provide only the option value (without option labels), "
    "for multiple-choice questions, output the value directly inside "
    "`<answer>\\boxed{...}</answer>`.\n\n"
)


def load_reasoning_prompts(benchmark_name: str) -> tuple[str, str]:
    """Return text and multimodal prompts for a supported benchmark."""
    if benchmark_name == "ExamGeo":
        return USER_PROMPT, USER_PROMPT_MULTIMODAL
    if benchmark_name == "GeoQA_en":
        return (
            USER_PROMPT.replace(_GEOQA_TEXT_BASE, _GEOQA_TEXT_REPLACEMENT),
            USER_PROMPT_MULTIMODAL.replace(
                _BASE_MULTIMODAL_ANSWER,
                _GEOQA_MULTIMODAL_ANSWER,
            ),
        )
    if benchmark_name == "GeoLaux_mini_en":
        return (
            USER_PROMPT,
            USER_PROMPT_MULTIMODAL.replace(
                "Please start solving the problem.",
                f"{_GEOLAUX_REMINDER}Please start solving the problem.",
            ),
        )
    raise ValueError(f"Unsupported benchmark: {benchmark_name!r}.")


__all__ = ["load_reasoning_prompts"]

"""MetaReason model adapter for the three OpenAI-compatible services."""

from __future__ import annotations

import os
from collections.abc import Sequence
from pathlib import Path
from typing import Any

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def _env_int(name: str, default: int) -> int:
    value = int(os.getenv(name, str(default)))
    if value < 1:
        raise ValueError(f"{name} must be positive.")
    return value


class MetaReason:
    """Compose the reasoner, converter, and reconstruction judge services."""

    model_name = "MetaReason-Geo"

    def __init__(self) -> None:
        from .qwen3vl import Qwen3VL

        self.temperature = float(os.getenv("INFERENCE_TEMPERATURE", "0.0"))
        self.max_iterations = _env_int("METAREASON_MAX_ITERATIONS", 10)
        if self.temperature < 0:
            raise ValueError("INFERENCE_TEMPERATURE must be non-negative.")

        self.reasoning_model = Qwen3VL(
            base_url=os.getenv("METAREASON_REASONING_BASE_URL", "http://127.0.0.1:23350/v1")
        )
        self.img2meta_judge_model = Qwen3VL(
            base_url=os.getenv("METAREASON_JUDGE_BASE_URL", "http://127.0.0.1:23335/v1")
        )
        self.img2meta_model = Qwen3VL(
            base_url=os.getenv("METAREASON_CONVERTER_BASE_URL", "http://127.0.0.1:23334/v1")
        )

    @staticmethod
    def _to_content(question_list: Sequence[Any]) -> list[dict[str, Any]]:
        content: list[dict[str, Any]] = []
        for item in question_list:
            if isinstance(item, str):
                key = "image_path" if Path(item).suffix.lower() in IMAGE_EXTENSIONS else "text"
                content.append({"type": key, key: item})
            elif hasattr(item, "save"):
                content.append({"type": "image_image", "image_image": item})
            else:
                raise TypeError(f"Unsupported question item: {type(item).__name__}.")
        return content

    def infer(
        self,
        question_list: Sequence[Any],
        text_only: bool,
        user_prompt_text: str,
        user_prompt_multimodal: str,
        seed: int = 42,
    ) -> list[Any]:
        return self.reasoning_model.generate_with_dispatch(
            content=self._to_content(question_list),
            img2meta_model=self.img2meta_model,
            img2meta_judge_model=self.img2meta_judge_model,
            text_only=text_only,
            temperature=self.temperature,
            seed=seed,
            max_iteration=self.max_iterations,
            user_prompt_text=user_prompt_text,
            user_prompt_multimodal=user_prompt_multimodal,
        )

    def infer_batch(
        self,
        question_lists: Sequence[Sequence[Any]],
        text_only: bool,
        user_prompt_text: str,
        user_prompt_multimodal: str,
        seed: int = 42,
    ) -> list[list[Any]]:
        return self.reasoning_model.generate_with_dispatch_batch(
            contents_list=[self._to_content(question) for question in question_lists],
            img2meta_model=self.img2meta_model,
            img2meta_judge_model=self.img2meta_judge_model,
            text_only=text_only,
            temperature=self.temperature,
            seed=seed,
            max_iteration=self.max_iterations,
            user_prompt_text=user_prompt_text,
            user_prompt_multimodal=user_prompt_multimodal,
        )


if __name__ == "__main__":
    from prompt.reasoning import load_reasoning_prompts

    image_path = "/path/to/problem.png"
    question = "Your geometry problem"
    text_prompt, multimodal_prompt = load_reasoning_prompts("ExamGeo")

    result = MetaReason().infer(
        [image_path, question],
        text_only=False,
        user_prompt_text=text_prompt,
        user_prompt_multimodal=multimodal_prompt,
        seed=42,
    )
    for item in result:
        if isinstance(item, str):
            print(item)

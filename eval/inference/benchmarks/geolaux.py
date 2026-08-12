"""GeoLaux mini English benchmark loader."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any


class GeoLauxMiniEN:
    def __init__(
        self,
        data_path: str | Path | None = None,
    ) -> None:
        default_path = Path(__file__).with_name("GeoLaux_mini_en") / "GeoLaux_minidata.json"
        self.data_path = Path(data_path or default_path).resolve()
        self.data_root = self.data_path.parent
        self.name = "GeoLaux_mini_en"
        self.n_samples = 221
        self.image_dir = self.data_root / "mini_original_images"
        self.data = self._load_data()

    def _build_image_path(self, image_name: str) -> str:
        return str((self.image_dir / f"{image_name}.png").resolve())

    def _resolve_image_path(self, image_ref: str) -> str:
        path = Path(image_ref)
        return str(path if path.is_absolute() else (self.data_root / path).resolve())

    def _build_problem_text(self, sample: dict[str, Any]) -> str:
        problem_text = sample["problem_text"]
        if sample.get("choices"):
            cleaned_choices = [
                re.sub(r"^\s*[A-Za-z]\s*[\.\、\)]\s*", "", c) for c in sample["choices"]
            ]
            problem_text += "\nChoices:\n" + "\n".join(cleaned_choices)
        return problem_text

    def _build_question_interleave(
        self,
        question_items: list[dict[str, str]],
    ) -> list[dict[str, Any]]:
        question_interleave: list[dict[str, Any]] = []
        index = 0
        for item in question_items:
            content = item[item["type"]]
            if item["type"] == "image" and isinstance(content, str):
                image_path = self._resolve_image_path(content)
                question_interleave.append({"type": "image", "content": image_path, "index": index})
                index += 1
            elif item["type"] == "text" and isinstance(content, str):
                question_interleave.append({"type": "text", "content": content, "index": index})
            else:
                raise ValueError(f"Unsupported question item type: {type(content)}. Item: {item}")
        return question_interleave

    def _normalize_question_list(self, question_interleave: list[dict[str, Any]]) -> list[str]:
        return [item["content"] for item in question_interleave]

    def _load_data(self) -> list[dict[str, Any]]:
        raw_data = json.loads(self.data_path.read_text(encoding="utf-8"))
        if not isinstance(raw_data, dict):
            raise TypeError(f"GeoLaux_minidata.json must be dict, got {type(raw_data)}")

        processed: list[dict[str, Any]] = []
        for sample_id, sample in raw_data.items():
            if sample.get("type") == "proving":
                continue

            image_path = self._build_image_path(sample["original_image_name"])
            problem_text = self._build_problem_text(sample)
            question_items = [
                {"type": "image", "image": image_path},
                {"type": "text", "text": problem_text},
            ]
            question_interleave = self._build_question_interleave(question_items)
            question_list = self._normalize_question_list(question_interleave)
            processed.append(
                {
                    "id": sample_id,
                    "question_list": question_list,
                    "question_interleave": question_interleave,
                    "answer": sample["number_answer"],
                }
            )

        if len(processed) != self.n_samples:
            raise ValueError(f"Expected {self.n_samples} samples, got {len(processed)}.")
        return processed

    def load_data(self) -> list[dict[str, Any]]:
        return self.data

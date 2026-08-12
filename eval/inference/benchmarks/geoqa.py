"""GeoQA-English benchmark loader."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class GeoQAEN:
    def __init__(
        self,
        data_path: str | Path | None = None,
    ) -> None:
        default_path = Path(__file__).with_name("GeoQA_en") / "GeoQA_en.json"
        self.data_path = Path(data_path or default_path).resolve()
        self.data_root = self.data_path.parent
        self.name = "GeoQAEN"
        self.n_samples = 5010
        self.data = self._load_data()

    def _is_image_ref(self, value: str) -> bool:
        image_exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}
        return Path(value).suffix.lower() in image_exts

    def _normalize_question_list(self, question_list: list[Any]) -> list[str]:
        normalized: list[str] = []
        for item in question_list:
            if not isinstance(item, str):
                raise TypeError(f"GeoQAEN question_list item must be str, got {type(item)}")
            if self._is_image_ref(item):
                normalized.append(str((self.data_root / item).resolve()))
            else:
                normalized.append(item)
        return normalized

    def _build_question_interleave(self, question_list: list[str]) -> list[dict[str, Any]]:
        question_interleave: list[dict[str, Any]] = []
        index = 0
        for item in question_list:
            if self._is_image_ref(item):
                question_interleave.append({"type": "image", "content": item, "index": index})
                index += 1
            else:
                question_interleave.append({"type": "text", "content": item, "index": index})
        return question_interleave

    def _load_data(self) -> list[dict[str, Any]]:
        raw_data = json.loads(self.data_path.read_text(encoding="utf-8"))
        if not isinstance(raw_data, list):
            raise TypeError(f"GeoQAEN data must be a list, got {type(raw_data)}")
        if len(raw_data) != self.n_samples:
            raise ValueError(f"Expected {self.n_samples} samples, got {len(raw_data)}.")

        processed: list[dict[str, Any]] = []
        for sample in raw_data:
            if "question_list" not in sample:
                raise KeyError(f"GeoQAEN sample missing question_list: {sample}")
            sample_copy = dict(sample)
            sample_copy["id"] = str(sample["id"])
            normalized_question_list = self._normalize_question_list(sample["question_list"])
            sample_copy["question_list"] = normalized_question_list
            sample_copy["question_interleave"] = self._build_question_interleave(
                normalized_question_list
            )
            processed.append(sample_copy)
        return processed

    def load_data(self) -> list[dict[str, Any]]:
        return self.data

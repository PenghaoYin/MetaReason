"""ExamGeo benchmark loader."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


class ExamGeo:
    """Load and normalize the released ExamGeo benchmark."""

    def __init__(self, data_path: str | Path | None = None) -> None:
        default_path = Path(__file__).with_name("ExamGeo") / "data.jsonl"
        self.data_path = Path(data_path or default_path).resolve()
        self.data_root = self.data_path.parent
        self.data = self._load_data()

    def _resolve_image_path(self, image_ref: str) -> str:
        return str((self.data_root / image_ref).resolve())

    def _build_question_interleave(
        self,
        question_list: list[dict[str, str]],
    ) -> list[dict[str, Any]]:
        question_interleave: list[dict[str, Any]] = []
        index = 0
        for item in question_list:
            item_type = item.get("type")
            if item_type not in {"text", "image", "image_path"} or item_type not in item:
                raise ValueError(f"Invalid question item: {item!r}.")
            content = item[item_type]
            if not isinstance(content, str):
                raise TypeError(f"Question content must be a string, got {type(content).__name__}.")
            image_path = Path(self._resolve_image_path(content))
            if item_type in {"image", "image_path"}:
                if not image_path.is_file():
                    raise FileNotFoundError(f"ExamGeo image not found: {image_path}")
                question_interleave.append(
                    {"type": "image", "content": str(image_path), "index": index}
                )
                index += 1
            else:
                question_interleave.append({"type": "text", "content": content, "index": index})
        return question_interleave

    def _load_data(self) -> list[dict[str, Any]]:
        raw_data = [
            json.loads(line)
            for line in self.data_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

        processed: list[dict[str, Any]] = []
        for sample in raw_data:
            question_interleave = self._build_question_interleave(sample["question_list"])
            processed.append(
                {
                    "id": str(sample["id"]),
                    "difficulty": sample["difficulty"],
                    "question_list": [str(item["content"]) for item in question_interleave],
                    "question_interleave": question_interleave,
                    "answer": sample["answer"],
                    "knowledge": sample.get("knowledge"),
                }
            )

        return processed

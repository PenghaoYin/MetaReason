"""Evaluate saved MetaReason answers with an OpenAI-compatible judge."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, model_validator

try:
    from tqdm.auto import tqdm
except ImportError:  # pragma: no cover - convenience for --help in minimal environments

    def tqdm(iterable: Iterable[Any], **_: Any) -> Iterable[Any]:
        return iterable


REPO_ROOT = Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.evaluation.scoring import extract_last_boxed, weighted_score  # noqa: E402
from prompt.reward import RM_PROMPT  # noqa: E402

LOGGER = logging.getLogger("metareason.evaluation")


class EvaluationResult(BaseModel):
    analysis: str = Field(description="Explanation of answer extraction and judgment.")
    gt_answers: list[str]
    pred_answers: list[str | None]
    correctness: list[bool]

    @model_validator(mode="after")
    def validate_lengths(self) -> EvaluationResult:
        lengths = (len(self.gt_answers), len(self.pred_answers), len(self.correctness))
        if lengths[0] == 0 or len(set(lengths)) != 1:
            raise ValueError(f"Answer lists must be non-empty and equal-length; got {lengths}.")
        return self


@dataclass(frozen=True)
class EvaluationItem:
    sample_id: str
    sample_dir: Path
    original_path: Path
    prediction_path: Path
    output_path: Path


def read_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Expected a JSON object in {path}.")
    return payload


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    temporary_path.replace(path)


class MathAnswerEvaluator:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.inference_dir = args.inference_dir.resolve()
        if not self.inference_dir.is_dir():
            raise FileNotFoundError(f"Inference directory not found: {self.inference_dir}")
        from openai import OpenAI

        self.client = OpenAI(api_key=args.api_key, base_url=args.base_url)
        self.model_slug = args.model.replace("/", "__")

    def discover_items(self) -> list[EvaluationItem]:
        items: list[EvaluationItem] = []
        for sample_dir in sorted(path for path in self.inference_dir.iterdir() if path.is_dir()):
            original_path = sample_dir / "ori.json"
            prediction_path = sample_dir / "reasoning_result.json"
            if not original_path.is_file() or not prediction_path.is_file():
                continue
            items.append(
                EvaluationItem(
                    sample_id=sample_dir.name,
                    sample_dir=sample_dir,
                    original_path=original_path,
                    prediction_path=prediction_path,
                    output_path=sample_dir / f"{self.model_slug}--evaluation_result.json",
                )
            )
        return items

    def needs_evaluation(self, item: EvaluationItem) -> bool:
        if self.args.force_rerun or not item.output_path.is_file():
            return True
        try:
            existing = read_json(item.output_path)
        except (OSError, ValueError, TypeError):
            return True
        return existing.get("status") != "success" or "evaluation" not in existing

    @staticmethod
    def format_input(item: EvaluationItem) -> str:
        original = read_json(item.original_path)
        prediction = read_json(item.prediction_path)
        trajectory = "\n".join(
            str(step.get("content", ""))
            for step in prediction.get("reasoning_steps", [])
            if step.get("type") == "text"
        )
        payload = {
            "question_text": original.get("question_interleave", ""),
            "ground_truth_answer": original.get("answer", ""),
            "prediction_answer": extract_last_boxed(trajectory),
        }
        return json.dumps(payload, ensure_ascii=False, indent=2)

    def call_judge(self, input_data: str) -> EvaluationResult:
        parameters: dict[str, Any] = {
            "model": self.args.model,
            "messages": [{"role": "user", "content": RM_PROMPT.format(input_data=input_data)}],
            "response_format": EvaluationResult,
            "max_completion_tokens": self.args.max_tokens,
            "temperature": self.args.temperature,
        }
        if self.args.reasoning_effort != "none" and "gpt-4.1" not in self.args.model:
            parameters["reasoning_effort"] = self.args.reasoning_effort

        response = self.client.beta.chat.completions.parse(**parameters)
        parsed = response.choices[0].message.parsed
        if parsed is None:
            raise ValueError("Judge returned no parsed response.")
        return EvaluationResult.model_validate(parsed)

    def evaluate_item(self, item: EvaluationItem) -> dict[str, Any]:
        try:
            evaluation = self.call_judge(self.format_input(item))
            result = {
                "id": item.sample_id,
                "status": "success",
                "evaluation": evaluation.model_dump(),
            }
        except Exception as error:  # preserve long runs while recording failures
            LOGGER.exception("Evaluation failed for sample %s.", item.sample_id)
            result = {"id": item.sample_id, "status": "error", "reason": str(error)}
        write_json(item.output_path, result)
        return result

    @staticmethod
    def _update_group(
        groups: dict[str, dict[str, float | int]],
        key: str,
        score: float,
    ) -> None:
        group = groups.setdefault(key, {"count": 0, "total_score": 0.0})
        group["count"] = int(group["count"]) + 1
        group["total_score"] = float(group["total_score"]) + score

    @staticmethod
    def _group_report(groups: dict[str, dict[str, float | int]]) -> dict[str, Any]:
        return {
            key: {
                "count": int(value["count"]),
                "accuracy": round(float(value["total_score"]) / int(value["count"]) * 100, 1),
            }
            for key, value in sorted(groups.items())
            if int(value["count"]) > 0
        }

    def summarize(self, items: list[EvaluationItem]) -> dict[str, Any]:
        total_score = 0.0
        error_count = 0
        by_knowledge: dict[str, dict[str, float | int]] = {}
        by_difficulty: dict[str, dict[str, float | int]] = {}
        all_results: list[dict[str, Any]] = []

        for item in tqdm(items, desc="Summarizing"):
            original = read_json(item.original_path)
            try:
                result = read_json(item.output_path)
            except (OSError, ValueError, TypeError):
                result = {"id": item.sample_id, "status": "error", "reason": "Missing result."}
            all_results.append(result)

            if result.get("status") == "success":
                score = weighted_score(result["evaluation"]["correctness"])
            else:
                score = 0.0
                error_count += 1
            total_score += score
            self._update_group(by_knowledge, str(original.get("knowledge", "Unknown")), score)
            self._update_group(by_difficulty, str(original.get("difficulty", "Unknown")), score)

        count = len(items)
        summary = {
            "overall_summary": {
                "total_evaluated": count,
                "successful_evaluations": count - error_count,
                "processing_errors": error_count,
                "weighted_accuracy": round(total_score / count * 100, 1) if count else 0.0,
            },
            "knowledge_summary": self._group_report(by_knowledge),
            "difficulty_summary": self._group_report(by_difficulty),
        }

        summary_path = self.inference_dir.parent / (
            f"{self.inference_dir.name}--{self.model_slug}--evaluation_summary.json"
        )
        write_json(summary_path, summary)
        details_path = self.inference_dir.parent / (
            f"{self.inference_dir.name}--{self.model_slug}--evaluation_all_results.jsonl"
        )
        details_path.write_text(
            "".join(json.dumps(result, ensure_ascii=False) + "\n" for result in all_results),
            encoding="utf-8",
        )
        LOGGER.info("Summary: %s", json.dumps(summary["overall_summary"], ensure_ascii=False))
        LOGGER.info("Saved summary to %s", summary_path)
        return summary

    def run(self) -> dict[str, Any]:
        items = self.discover_items()
        if not items:
            raise ValueError(f"No inference samples found in {self.inference_dir}.")
        pending = [item for item in items if self.needs_evaluation(item)]
        if pending:
            LOGGER.info("Evaluating %d of %d samples.", len(pending), len(items))
            with ThreadPoolExecutor(max_workers=self.args.max_workers) as executor:
                list(
                    tqdm(
                        executor.map(self.evaluate_item, pending),
                        total=len(pending),
                        desc="Evaluating",
                    )
                )
        else:
            LOGGER.info("All %d samples already have valid evaluations.", len(items))
        return self.summarize(items)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inference_dir", required=True, type=Path)
    parser.add_argument("--model", required=True)
    parser.add_argument("--api_key", required=True)
    parser.add_argument("--base_url", required=True)
    parser.add_argument("--max_workers", type=int, default=16)
    parser.add_argument("--force_rerun", action="store_true")
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--max_tokens", type=int, default=4096)
    parser.add_argument(
        "--reasoning_effort",
        default="none",
        choices=("none", "minimal", "low", "medium", "high"),
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    if args.max_workers < 1 or args.max_tokens < 1:
        parser.error("max_workers and max_tokens must be positive.")
    if args.temperature < 0:
        parser.error("temperature must be non-negative.")
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    MathAnswerEvaluator(args).run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

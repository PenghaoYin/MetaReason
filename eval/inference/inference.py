"""Run batched inference on a supported geometry benchmark."""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - convenience for --help in minimal environments

    def tqdm(iterable: Iterable[Any], **_: Any) -> Iterable[Any]:
        return iterable


REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from eval.inference.benchmarks import load_benchmark  # noqa: E402
from eval.inference.models.metareason import MetaReason  # noqa: E402
from prompt.reasoning import load_reasoning_prompts  # noqa: E402

LOGGER = logging.getLogger("metareason.inference")
SUPPORTED_BENCHMARKS = ("ExamGeo", "GeoLaux_mini_en", "GeoQA_en")


def load_prompts(benchmark_name: str) -> tuple[str, str]:
    """Return the text-only and multimodal prompts for a benchmark."""
    if benchmark_name not in SUPPORTED_BENCHMARKS:
        supported = ", ".join(SUPPORTED_BENCHMARKS)
        raise ValueError(f"Unsupported benchmark {benchmark_name!r}. Choose one of: {supported}.")
    return load_reasoning_prompts(benchmark_name)


def batched(items: Sequence[dict[str, Any]], batch_size: int) -> Iterable[Sequence[dict[str, Any]]]:
    """Yield non-empty slices without copying the entire dataset."""
    for start in range(0, len(items), batch_size):
        yield items[start : start + batch_size]


def infer_batch(
    model: MetaReason,
    question_lists: list[list[Any]],
    *,
    user_prompt: str,
    multimodal_prompt: str,
    seed: int,
    text_only: bool,
) -> list[list[Any]]:
    """Run one MetaReason inference batch."""
    return model.infer_batch(
        question_lists,
        text_only=text_only,
        seed=seed,
        user_prompt_text=user_prompt,
        user_prompt_multimodal=multimodal_prompt,
    )


def _write_json(path: Path, payload: Any) -> None:
    """Write JSON atomically so interrupted runs do not leave partial files."""
    temporary_path = path.with_suffix(path.suffix + ".tmp")
    temporary_path.write_text(
        json.dumps(payload, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    temporary_path.replace(path)


def save_sample(sample: dict[str, Any], result: Sequence[Any], save_dir: Path) -> None:
    """Save one model trajectory using the repository evaluation schema."""
    sample_dir = save_dir / str(sample["id"])
    image_dir = sample_dir / "images"
    image_dir.mkdir(parents=True, exist_ok=True)

    reasoning_steps: list[dict[str, str]] = []
    image_index = 1
    for item in result:
        if isinstance(item, str):
            reasoning_steps.append({"type": "text", "content": item})
        elif hasattr(item, "save"):
            relative_path = Path("images") / f"{image_index}.png"
            item.save(sample_dir / relative_path)
            reasoning_steps.append({"type": "image", "content": relative_path.as_posix()})
            image_index += 1
        else:
            raise TypeError(f"Unsupported trajectory item: {type(item).__name__}.")

    _write_json(sample_dir / "reasoning_result.json", {"reasoning_steps": reasoning_steps})
    _write_json(
        sample_dir / "ori.json",
        {key: value for key, value in sample.items() if key != "question_list"},
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model_name",
        required=True,
        help="Name used to label this MetaReason checkpoint in the output directory.",
    )
    parser.add_argument("--benchmark_name", required=True, choices=SUPPORTED_BENCHMARKS)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--save_dir", type=Path, default=Path("eval/inference/outputs"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--text_only",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Disable visual sketching in MetaReason.",
    )
    parser.add_argument("--max_workers", type=int, default=32)
    parser.add_argument("--max_iterations", type=int, default=10)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Recompute samples that already contain reasoning_result.json.",
    )
    return parser


def _validate_args(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    for name in ("batch_size", "max_workers", "max_iterations"):
        if getattr(args, name) < 1:
            parser.error(f"{name} must be positive.")
    if args.temperature < 0:
        parser.error("temperature must be non-negative.")


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    _validate_args(parser, args)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    os.environ["INFERENCE_MAX_WORKERS"] = str(args.max_workers)
    os.environ["METAREASON_MAX_ITERATIONS"] = str(args.max_iterations)
    os.environ["INFERENCE_TEMPERATURE"] = str(args.temperature)

    output_dir = args.save_dir / args.benchmark_name / args.model_name
    output_dir.mkdir(parents=True, exist_ok=True)

    model = MetaReason()
    benchmark = load_benchmark(args.benchmark_name)
    user_prompt, multimodal_prompt = load_prompts(args.benchmark_name)

    samples = [
        sample
        for sample in benchmark.data
        if args.overwrite or not (output_dir / str(sample["id"]) / "reasoning_result.json").exists()
    ]
    if not samples:
        LOGGER.info("All samples already exist in %s.", output_dir)
        return 0

    batches = list(batched(samples, args.batch_size))
    for batch in tqdm(batches, desc=f"{args.benchmark_name} / {args.model_name}"):
        results = infer_batch(
            model,
            [sample["question_list"] for sample in batch],
            user_prompt=user_prompt,
            multimodal_prompt=multimodal_prompt,
            seed=args.seed,
            text_only=args.text_only,
        )
        if len(results) != len(batch):
            raise RuntimeError(
                f"Model returned {len(results)} results for a batch of {len(batch)} samples."
            )
        for sample, result in zip(batch, results, strict=True):
            save_sample(sample, result, output_dir)

    LOGGER.info("Saved %d trajectories to %s.", len(samples), output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

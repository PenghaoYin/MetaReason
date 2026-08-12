import argparse
import json
import os
import re
from typing import Any

from eval.evaluation.scoring import extract_last_boxed


def evaluate_answer(prediction: str, reference: str) -> bool:
    prediction = re.sub(r"<[^>]+>", "", prediction)
    reference = re.sub(r"<[^>]+>", "", reference)
    prediction = "".join(filter(str.isdigit, prediction))
    reference = "".join(filter(str.isdigit, reference))
    return prediction.strip() == reference.strip()


def extract_answer_from_text(text: str) -> str:
    """Extract a boxed answer only from the final explicit answer block."""
    if "<answer>" not in text or "</answer>" not in text:
        return ""
    answer_block = text.rsplit("<answer>", 1)[1].split("</answer>", 1)[0]
    return extract_last_boxed(answer_block)


def extract_prediction_answer(reasoning_result: dict[str, Any]) -> str:
    reasoning_steps = reasoning_result.get("reasoning_steps", [])
    reasoning_text = "\n".join(
        step.get("content", "") for step in reasoning_steps if step.get("type") == "text"
    )
    return extract_answer_from_text(reasoning_text)


def load_json(file_path: str) -> dict[str, Any]:
    with open(file_path, encoding="utf-8") as f:
        return json.load(f)


def evaluate_result_dir(result_dir: str) -> dict[str, Any]:
    sample_dirs: list[str] = [
        os.path.join(result_dir, d)
        for d in os.listdir(result_dir)
        if os.path.isdir(os.path.join(result_dir, d))
    ]
    sample_dirs.sort()

    total = 0
    correct = 0
    skipped = 0
    wrong_ids: list[str] = []

    for sample_dir in sample_dirs:
        sample_id = os.path.basename(sample_dir)
        ori_path = os.path.join(sample_dir, "ori.json")
        pred_path = os.path.join(sample_dir, "reasoning_result.json")

        if not os.path.exists(ori_path) or not os.path.exists(pred_path):
            skipped += 1
            continue

        ori_data = load_json(ori_path)
        pred_data = load_json(pred_path)

        gt = str(ori_data.get("answer", ""))
        pred = extract_prediction_answer(pred_data)
        is_correct = evaluate_answer(pred, gt)

        total += 1
        if is_correct:
            correct += 1
        else:
            wrong_ids.append(sample_id)

    accuracy = (correct / total) if total > 0 else 0.0
    return {
        "result_dir": result_dir,
        "total_evaluated": total,
        "correct": correct,
        "accuracy": accuracy,
        "skipped": skipped,
        "wrong_ids": wrong_ids,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("GeoLaux_mini_en accuracy evaluator")
    parser.add_argument(
        "result_dir",
        type=str,
        help="Inference result directory, for example outputs/GeoLaux_mini_en/MetaReason-Geo",
    )
    parser.add_argument(
        "--save_json",
        type=str,
        default="",
        help="Evaluation JSON path (default: result_dir/final_accuracy.json)",
    )
    parser.add_argument(
        "--save_txt",
        type=str,
        default="",
        help="Accuracy text path (default: result_dir/final_accuracy.txt)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result_dir = os.path.abspath(args.result_dir)
    if not os.path.isdir(result_dir):
        raise FileNotFoundError(f"Result directory not found: {result_dir}")

    summary = evaluate_result_dir(result_dir)

    print(
        f"Evaluated: {summary['total_evaluated']}, Correct: {summary['correct']}, Skipped: {summary['skipped']}"
    )
    print(f"Accuracy: {summary['accuracy']:.4f}")

    save_json_path = args.save_json or os.path.join(result_dir, "final_accuracy.json")
    save_txt_path = args.save_txt or os.path.join(result_dir, "final_accuracy.txt")

    with open(save_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(save_txt_path, "w", encoding="utf-8") as f:
        f.write(f"Final Accuracy: {summary['accuracy']:.4f}\n")

    print(f"Saved JSON: {save_json_path}")
    print(f"Saved TXT: {save_txt_path}")


if __name__ == "__main__":
    main()

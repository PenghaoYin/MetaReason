import argparse
import json
import os
import pickle
import re
from typing import Any

from eval.evaluation.scoring import extract_last_boxed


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


def evaluate_multiple_choice(prediction: str, reference: str) -> bool:
    prediction = re.sub(r"\\[a-zA-Z]+", "", prediction)
    reference = re.sub(r"\\[a-zA-Z]+", "", reference)
    prediction = re.sub(r"<[^>]+>", "", prediction)
    reference = re.sub(r"<[^>]+>", "", reference)
    prediction = "".join(filter(str.isalnum, prediction)).lower()
    reference = "".join(filter(str.isalnum, reference)).lower()
    return prediction.strip() == reference.strip()


def load_json(file_path: str) -> dict[str, Any]:
    with open(file_path, encoding="utf-8") as f:
        return json.load(f)


def load_type_map(type_map_path: str) -> dict[int, str]:
    with open(type_map_path, "rb") as f:
        type_map = pickle.load(f)
    if not isinstance(type_map, dict):
        raise TypeError(f"type_map must be dict, got {type(type_map)}")
    return type_map


def evaluate_result_dir(result_dir: str, type_map: dict[int, str]) -> dict[str, Any]:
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
    per_type_stat: dict[str, dict[str, int]] = {}

    for sample_dir in sample_dirs:
        sample_id = os.path.basename(sample_dir)
        ori_path = os.path.join(sample_dir, "ori.json")
        pred_path = os.path.join(sample_dir, "reasoning_result.json")

        if not os.path.exists(ori_path) or not os.path.exists(pred_path):
            skipped += 1
            continue

        ori_data = load_json(ori_path)
        pred_data = load_json(pred_path)
        pred_answer = extract_prediction_answer(pred_data)

        gt_label = str(ori_data.get("gt_label", ""))
        gt_value = str(ori_data.get("gt_value", ""))
        gt_label_value = str(ori_data.get("gt_label_value", ori_data.get("answer", "")))
        is_correct = any(
            [
                evaluate_multiple_choice(pred_answer, gt_label),
                evaluate_multiple_choice(pred_answer, gt_value),
                evaluate_multiple_choice(pred_answer, gt_label_value),
            ]
        )

        total += 1
        if is_correct:
            correct += 1
        else:
            wrong_ids.append(sample_id)

        if not sample_id.isdigit():
            raise ValueError(f"GeoQA sample id should be digit string, got: {sample_id}")
        sample_type = str(type_map.get(int(sample_id), "unknown"))
        if sample_type not in per_type_stat:
            per_type_stat[sample_type] = {"correct": 0, "total": 0}
        per_type_stat[sample_type]["total"] += 1
        per_type_stat[sample_type]["correct"] += int(is_correct)

    per_type_score: dict[str, dict[str, Any]] = {}
    for sample_type, stat in sorted(per_type_stat.items()):
        type_total = stat["total"]
        type_correct = stat["correct"]
        type_acc = (type_correct / type_total) if type_total > 0 else 0.0
        per_type_score[sample_type] = {
            "accuracy": type_acc,
            "correct": type_correct,
            "total": type_total,
        }

    accuracy = (correct / total) if total > 0 else 0.0
    return {
        "result_dir": result_dir,
        "total_evaluated": total,
        "correct": correct,
        "accuracy": accuracy,
        "skipped": skipped,
        "wrong_ids": wrong_ids,
        "per_type_score": per_type_score,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("GeoQA_en accuracy evaluator")
    parser.add_argument(
        "result_dir",
        type=str,
        help="Inference result directory, for example outputs/GeoQA_en/MetaReason-Geo",
    )
    parser.add_argument(
        "--type_map_path",
        type=str,
        default="",
        help="Path to the GeoQA category mapping (pickle)",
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
    if not os.path.exists(args.type_map_path):
        raise FileNotFoundError(f"type_map_path not found: {args.type_map_path}")

    type_map = load_type_map(args.type_map_path)
    summary = evaluate_result_dir(result_dir, type_map)

    print(
        f"Evaluated: {summary['total_evaluated']}, Correct: {summary['correct']}, "
        f"Skipped: {summary['skipped']}"
    )
    print(f"Accuracy: {summary['accuracy']:.4f}")
    print("Per-type Score:")
    for sample_type, score in summary["per_type_score"].items():
        print(f"  {sample_type}: {score['accuracy']:.4f} ({score['correct']}/{score['total']})")

    save_json_path = args.save_json or os.path.join(result_dir, "final_accuracy.json")
    save_txt_path = args.save_txt or os.path.join(result_dir, "final_accuracy.txt")

    with open(save_json_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    with open(save_txt_path, "w", encoding="utf-8") as f:
        f.write(f"Final Accuracy: {summary['accuracy']:.4f}\n")
        f.write("Per-type Score:\n")
        for sample_type, score in summary["per_type_score"].items():
            f.write(
                f"{sample_type}: {score['accuracy']:.4f} ({score['correct']}/{score['total']})\n"
            )

    print(f"Saved JSON: {save_json_path}")
    print(f"Saved TXT: {save_txt_path}")


if __name__ == "__main__":
    main()

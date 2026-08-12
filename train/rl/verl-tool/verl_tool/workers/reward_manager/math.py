"""Reward manager for mathematical reasoning with optional tool-use bonuses."""
import re
import torch
import numpy as np
from collections import defaultdict

from verl import DataProto
from verl.workers.reward_manager import register
from .MathAnswerEvaluator import MathAnswerEvaluator

def extract_answer(text):
    answer_pattern = r"<answer>(.*?)</answer>"
    answers = re.findall(answer_pattern, text, re.DOTALL)
    return answers[-1].strip() if answers else ""

@register("math")
class MathRewardManager:
    name = "math"

    def __init__(self, tokenizer, alpha=0.15, beta=0.05, **kwargs):
        self.tokenizer = tokenizer
        self.evaluator = MathAnswerEvaluator()
        self.alpha = alpha
        self.beta = beta
        self.num_examine = kwargs.get("num_examine", getattr(self, "num_examine", 1))

    def add_accuracy_reward(self, response: str, question: str, ground_truth: str, score: dict):
        answer = extract_answer(response)
        score["accuracy"] = self.evaluator.compute_reward(question, ground_truth, answer)
        return score

    def add_full_correct_reward(self, score: dict):
        if score["accuracy"] == 1.0:
            score["full_correct"] = self.alpha
        elif score["accuracy"] < 1.0:
            score["full_correct"] = 0.0
        else:
            raise ValueError("Invalid accuracy score: {}".format(score["accuracy"]))
        return score

    def _count_tool_calls(self, tool_interact_info):
        """
        Count total/valid tool calls from agent loop metadata.
        Returns (total_calls, valid_calls). Unknown formats are treated as no calls.
        """
        print(f"Debug: tool_interact_info = {tool_interact_info}")  ### DEBUG
        if tool_interact_info is None:
            return 0, 0
        if isinstance(tool_interact_info, np.ndarray):
            tool_interact_info = tool_interact_info.tolist()
        if isinstance(tool_interact_info, dict):
            tool_interact_info = [tool_interact_info]
        if not isinstance(tool_interact_info, (list, tuple)):
            return 0, 0

        total_calls = 0
        valid_calls = 0
        for item in tool_interact_info:
            if not isinstance(item, dict):
                continue
            total_calls += 1
            valid_calls += int(bool(item.get("valid_action", False)))
        return total_calls, valid_calls

    def add_tool_usage_reward(self, score: dict, tool_interact_info=None):
        # Award the tool-use bonus only for at least one valid action.
        score["tool_usage"] = 0.0
        total_calls, valid_calls = self._count_tool_calls(tool_interact_info)
        score["tool_call_total"] = float(total_calls)
        score["tool_call_valid_total"] = float(valid_calls)

        if score["accuracy"] == 1.0 and valid_calls > 0:
            score["tool_usage"] = self.beta
        return score

    def __call__(self, data: DataProto, return_dict=False):
        """Compute token-level rewards and optional aggregate statistics."""
        # Return precomputed reward-model scores when supplied by the caller.
        if "rm_scores" in data.batch.keys():
            if return_dict:
                reward_extra_keys = data.meta_info.get("reward_extra_keys", [])
                reward_extra_info = {key: data.non_tensor_batch[key] for key in reward_extra_keys}
                return {"reward_tensor": data.batch["rm_scores"], "reward_extra_info": reward_extra_info}
            else:
                return data.batch["rm_scores"]

        # Initialize token-level rewards and the statistics container.
        reward_tensor = torch.zeros_like(data.batch['responses'], dtype=torch.float32)
        reward_extra_info = defaultdict(list)

        # Limit diagnostic examples written to stdout.
        already_print_count = 0
        num_examine = getattr(self, 'num_examine', 1)

        # Process each example independently.
        for i in range(len(data)):
            score = {}
            data_item = data[i]

            # Decode the prompt and response.
            prompt_ids = data_item.batch['prompts']
            prompt_length = prompt_ids.shape[-1]

            # Remove prompt padding.
            valid_prompt_length = int(data_item.batch["attention_mask"][:prompt_length].sum().item())
            valid_prompt_ids = prompt_ids[-valid_prompt_length:] if valid_prompt_length > 0 else prompt_ids[:0]

            # Select the non-padding response tokens.
            response_ids = data_item.batch['responses']
            valid_response_length = int(data_item.batch["attention_mask"][prompt_length:].sum().item())
            valid_response_ids = response_ids[:valid_response_length]

            prompt_str = self.tokenizer.decode(valid_prompt_ids, skip_special_tokens=True)
            response_str = self.tokenizer.decode(valid_response_ids, skip_special_tokens=True)

            # Read supervision and agent metadata.
            question = data_item.non_tensor_batch['reward_model']['question']
            ground_truth = data_item.non_tensor_batch['reward_model']['ground_truth']
            extra_info = data_item.non_tensor_batch.get('extra_info', None)
            tool_interact_info = data_item.non_tensor_batch.get('tool_interact_info', None)
            extracted_answer = extract_answer(response_str)

            # Compute the accuracy and bonus terms.
            score = self.add_accuracy_reward(response_str, question, ground_truth, score)
            score = self.add_full_correct_reward(score)
            score = self.add_tool_usage_reward(score, tool_interact_info=tool_interact_info)

            # Sum the reward components.
            assert "accuracy" in score, "Accuracy score must be computed. Present cores: {}".format(score)
            assert "full_correct" in score, "Full correct score must be computed. Present scores: {}".format(score)
            assert "tool_usage" in score, "Tool usage score must be computed. Present scores: {}".format(score)
            total_reward = score["accuracy"] + score["full_correct"] + score["tool_usage"]
            score["score"] = total_reward
            score["has_answer"] = 1.0 if extracted_answer else 0.0

            # Collect aggregate statistics.
            if score['accuracy'] > 0:
                reward_extra_info['correct_response_length'].append(valid_response_length)
            else:
                reward_extra_info['wrong_response_length'].append(valid_response_length)

            for score_name, score_value in score.items():
                reward_extra_info[score_name].append(score_value)

            # Assign the reward to the final valid response token.
            reward_tensor[i, valid_response_length - 1] = total_reward

            # Print a bounded number of diagnostic examples.
            if already_print_count < num_examine:
                already_print_count += 1
                print("-" * 20)
                print(f"[MathReward] Prompt: ...{prompt_str[-100:]}")
                print(f"[MathReward] Response: {response_str}")
                print(f"[MathReward] Ground Truth: {ground_truth}")
                print(f"[MathReward] Scores Breakdown: {score}")
                print("-" * 20)

        # Aggregate response-length statistics.
        len_data = len(reward_tensor)
        for key in ['correct_response_length', 'wrong_response_length']:
            vals = reward_extra_info[key]
            mean_val = np.mean(vals) if vals else None
            # Broadcast the mean to match the batch-oriented framework API.
            reward_extra_info[key] = [mean_val] * len_data

        if return_dict:
            return {
                "reward_tensor": reward_tensor,
                "reward_extra_info": dict(sorted(reward_extra_info.items()))
            }
        else:
            return reward_tensor

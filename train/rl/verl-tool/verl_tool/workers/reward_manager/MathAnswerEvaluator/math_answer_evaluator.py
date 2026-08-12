from __future__ import annotations

import json
import os
from typing import Any

from openai import OpenAI
from pydantic import BaseModel, Field, model_validator

from prompt.reward import RM_PROMPT
from utils.multimodal import build_messages, estimate_tokens, response_text


class EvaluationResult(BaseModel):
    analysis: str = Field(description="Evaluation rationale")
    gt_answers: list[str] = Field(description="Reference answers")
    pred_answers: list[str | None] = Field(description="Predicted answers")
    correctness: list[bool] = Field(description="Per-answer correctness flags")

    @model_validator(mode="after")
    def check_list_lengths(self) -> EvaluationResult:
        len_gt = len(self.gt_answers)
        len_pred = len(self.pred_answers)
        len_corr = len(self.correctness)

        if not (len_gt > 0 and len_gt == len_pred == len_corr):
            raise ValueError(
                f"Inconsistent result lengths: gt={len_gt}, pred={len_pred}, "
                f"corr={len_corr}\nanalysis: {self.analysis}\n"
                f"gt_answers: {self.gt_answers}\npred_answers: {self.pred_answers}\n"
                f"correctness: {self.correctness}"
            )
        return self


class MathAnswerEvaluator:
    def __init__(self):
        self.prompt_template = RM_PROMPT
        self.base_url = os.getenv("REWARD_MODEL_BASE_URL", "http://127.0.0.1:23334/v1")
        self.client = OpenAI(
            api_key=os.getenv("REWARD_MODEL_API_KEY") or "EMPTY",
            base_url=self.base_url,
        )
        self.model_name = self.client.models.list().data[0].id
        self.max_model_tokens = 16384
        self.safety_ratio = 0.85
        self.max_output_tokens = 4096

    def _generate(self, content: list[dict[str, Any]]) -> str:
        input_tokens = estimate_tokens(content)
        if input_tokens > self.max_model_tokens * self.safety_ratio:
            raise ValueError(
                f"Estimated input length {input_tokens} exceeds the configured safe limit."
            )

        response = self.client.chat.completions.create(
            model=self.model_name,
            messages=build_messages(content),
            temperature=0.0,
            seed=42,
            max_tokens=min(self.max_output_tokens, self.max_model_tokens - input_tokens),
        )
        return response_text(response.choices[0].message)

    def _calculate_weights(self, num_parts: int) -> list[float]:
        """Compute normalized weights proportional to 1.3 ** i."""
        if num_parts <= 0:
            return []
        base = 1.3
        raw_weights = [base**i for i in range(num_parts)]
        total_weight = sum(raw_weights)
        return [w / total_weight for w in raw_weights]

    def _format_input(
        self, question_text: str, ground_truth_answer: str, prediction_answer: str
    ) -> str:
        """Formats the input into a JSON string for the prompt template."""
        input_dict = {
            "question_text": question_text,
            "ground_truth_answer": ground_truth_answer,
            "prediction_answer": prediction_answer,
        }
        return json.dumps(input_dict, ensure_ascii=False, indent=2)

    def _generate_evaluation(self, input_data_str: str) -> EvaluationResult:
        """Ask the judge model to evaluate one JSON-serialized example."""
        content = [{"type": "text", "text": self.prompt_template.format(input_data=input_data_str)}]

        response = self._generate(content)
        if not response:
            raise ValueError("Model returned empty response.")

        clean_response = response.strip()
        if clean_response.startswith("```json"):
            clean_response = clean_response[7:]
        elif clean_response.startswith("```"):
            clean_response = clean_response[3:]
        if clean_response.endswith("```"):
            clean_response = clean_response[:-3]
        clean_response = clean_response.strip()

        try:
            data = json.loads(clean_response)
            return EvaluationResult.model_validate(data)
        except json.JSONDecodeError as e:
            print(f"Failed to parse judge JSON: {e}\nRaw response: {response}")
            raise
        except ValueError as e:
            print(f"Judge response validation failed: {e}")
            raise

    def compute_reward(
        self, question_text: str, ground_truth_answer: str, prediction_answer: str
    ) -> float:
        """Compute a reward in the inclusive range [0.0, 1.0]."""
        try:
            input_str = self._format_input(question_text, ground_truth_answer, prediction_answer)

            eval_result = self._generate_evaluation(input_str)

            correctness = eval_result.correctness
            num_parts = len(correctness)
            score = 0.0

            if num_parts > 0:
                weights = self._calculate_weights(num_parts)

                score = sum(w for c, w in zip(correctness, weights, strict=True) if c)
            else:
                print("Warning: the judge returned no answer parts; assigning zero reward.")
                score = 0.0

            return score

        except Exception as e:
            print(f"Error in compute_reward: {e}")

            return 0.0

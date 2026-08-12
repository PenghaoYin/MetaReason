import math
import os
import re
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

from openai import OpenAI

from prompt.img2meta import RECONSTRUCTION_CHECK_PROMPT
from utils.geometry import Geometry
from utils.multimodal import build_messages, estimate_tokens


class Qwen3VL:
    """Qwen3-VL client for an OpenAI-compatible vLLM or LMDeploy server."""

    def __init__(
        self,
        base_url: str,
        max_model_tokens: int = 32768,
        safety_ratio: float = 0.85,
        max_output_tokens: int = 8192,
        max_workers: int = None,
    ):
        """Initialize the client and conservative context-length limits."""
        self.client = OpenAI(
            api_key="EMPTY",
            base_url=base_url,
        )
        # OpenAI-compatible endpoints used here expose one served model.
        self.model_name = self.client.models.list().data[0].id
        self.max_model_tokens = max_model_tokens
        self.safety_ratio = safety_ratio
        self.max_output_tokens = max_output_tokens
        self.max_workers = max_workers or int(os.getenv("INFERENCE_MAX_WORKERS", "32"))
        if self.max_workers < 1 or self.max_output_tokens < 1:
            raise ValueError("max_workers and max_output_tokens must be positive.")

    def generate(self, content, temperature: float = 0.0, seed: int = 42, stop=None) -> str:
        """Generate one multimodal response."""
        est_tokens = estimate_tokens(content)
        if est_tokens > self.max_model_tokens * self.safety_ratio:
            print(
                f"Estimated input tokens {est_tokens} exceed model limit of "
                f"{self.max_model_tokens * self.safety_ratio}. Input content: {content}"
            )
            return ""

        try:
            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=build_messages(content),
                temperature=temperature,
                seed=seed,
                stop=[] if stop is None else stop,
                max_tokens=min(self.max_output_tokens, self.max_model_tokens - est_tokens),
            )
            return response.choices[0].message.content
        except Exception as e:
            print(
                f"Error during generation: {str(e)}, return empty string. "
                f"Original content: {content}"
            )
            return ""

    # -------------------------------

    # -------------------------------
    def _parallel_worker(self, idx, content, temperature, seed, stop):
        output = self.generate(content, temperature, seed, stop)
        return idx, output

    def generate_batch(
        self,
        contents_list,
        temperature: float = 0.0,
        seed: int = 42,
        stop=None,
    ):
        """Generate responses concurrently while preserving input order."""
        if not contents_list:
            return []

        results = [None] * len(contents_list)

        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(contents_list))) as ex:
            futures = [
                ex.submit(self._parallel_worker, idx, content, temperature, seed, stop)
                for idx, content in enumerate(contents_list)
            ]
            for fut in as_completed(futures):
                idx, out = fut.result()
                results[idx] = out

        return results

    # -------------------------------

    # -------------------------------
    def parse_tool_call(self, response: str) -> str:

        raw = response.split("<tool_call>")[-1].strip()
        if not raw:
            return raw, []

        pattern = r"(geometry\.[\s\S]*)(?=\bgeometry\.|$)"
        parts = re.findall(pattern, raw)
        commands = []
        for p in parts:
            cmd = p.strip()
            if cmd:
                commands.append(cmd)
        if commands:
            return raw, commands
        return raw, []

    def _extract_question_text_images(self, content: list):
        texts = []
        images = []
        for item in content:
            item_type = item.get("type")
            if item_type == "text":
                texts.append(item.get("text", ""))
            elif item_type in ("image", "image_path", "image_image"):
                images.append(item.get(item_type))
        return "\n".join(t for t in texts if t.strip()).strip(), [
            img for img in images if img is not None
        ]

    def _parse_filter_result(self, response: str) -> bool:

        response = (response or "").split("</think>")[-1]
        results = re.findall(r"\\boxed{(True|False)}", response, flags=re.IGNORECASE)
        if not results:
            return True
        result = set([m.lower() for m in results])
        if len(result) != 1:
            return True
        return "true" in result

    def _build_inference_content(
        self, content: list, inference_type: str, user_prompt: str, reconstructed_image=None
    ):
        if inference_type == "text_only":
            rebuilt_content = [{"type": "text", "text": user_prompt}] + content
        elif inference_type == "multimodal":
            rebuilt_content = [{"type": "text", "text": user_prompt}] + content

            num_images = len([item for item in rebuilt_content if "image" in item.get("type")])
            if num_images != 1:
                raise ValueError(
                    f"Multimodal reasoning requires exactly one input image; received {num_images}."
                )
            for i, item in enumerate(rebuilt_content):
                if "image" in item.get("type"):
                    rebuilt_content[i] = {"type": "image_image", "image_image": reconstructed_image}
                    break
        return rebuilt_content

    def generate_text_only(
        self,
        content: list,
        user_prompt_text: str,
        temperature: float = 0.0,
        seed: int = 42,
    ):
        """Run text-only inference and return the complete output trajectory."""
        content_w_system_prompt = self._build_inference_content(
            content, "text_only", user_prompt_text
        )
        response = self.generate(
            content_w_system_prompt,
            temperature=temperature,
            seed=seed,
        )
        outputs = [item[item["type"]] for item in content_w_system_prompt]
        outputs.append(response)
        return outputs

    # -------------------------------

    # -------------------------------
    def generate_multimodal(
        self,
        geometry,
        content: list,
        reconstructed_image,
        user_prompt_multimodal: str,
        tool_call_start: str = "<tool_call>",
        temperature: float = 0.0,
        seed: int = 42,
        max_iteration: int = 10,
    ):
        """Run iterative multimodal reasoning with geometry tool calls."""
        content = self._build_inference_content(
            content, "multimodal", user_prompt_multimodal, reconstructed_image
        )
        tool_call_end = tool_call_start.replace("<", "</")

        outputs = []
        for item in content:
            outputs.append(item[item["type"]])

        for _ in range(max_iteration):
            est_tokens = estimate_tokens(content)
            if est_tokens > self.max_model_tokens * self.safety_ratio:
                print(
                    f"Estimated input tokens {est_tokens} exceed model limit of "
                    f"{self.max_model_tokens * self.safety_ratio}. Input content: {content}"
                )
                return outputs

            response = self.client.chat.completions.create(
                model=self.model_name,
                messages=build_messages(content),
                temperature=temperature,
                seed=seed,
                stop=[tool_call_end],
                max_tokens=min(self.max_output_tokens, self.max_model_tokens - est_tokens),
            )
            step_output = response.choices[0].message.content

            content.append({"type": "text", "text": step_output})
            outputs.append(step_output)

            if "<tool_call>" in step_output:
                outputs[-1] += "</tool_call>"
                raw_tool_call, tool_call_list = self.parse_tool_call(step_output)
                try:
                    if tool_call_list == []:
                        raise ValueError("Empty tool call.")
                    else:
                        exec_context = {"geometry": geometry, "math": math}
                        for tool_call in tool_call_list:
                            with warnings.catch_warnings():
                                warnings.filterwarnings("ignore", category=SyntaxWarning)
                                exec(tool_call, {"__builtins__": {}}, exec_context)
                    image = geometry.draw_geometry()
                    if image is None:
                        raise ValueError(
                            "toolbox did not return an image. Please check your tool call and ensure it modifies the geometry correctly."
                        )
                    else:
                        content.append({"type": "image_image", "image_image": image})
                        outputs.append(image)
                except Exception as e:
                    content.append(
                        {
                            "type": "text",
                            "text": f"Error using tool from geometry sketchpad: {str(e)}.\nYour tool call was: {raw_tool_call}. Please check your syntax and try again if needed.",
                        }
                    )
                    outputs.append(
                        f"Error using tool from geometry sketchpad: {str(e)}.\nYour tool call was: {raw_tool_call}. Please check your syntax and try again if needed."
                    )
            else:
                return outputs

        return outputs

    # -------------------------------

    # -------------------------------
    def generate_with_dispatch(
        self,
        content: list,
        img2meta_model=None,
        img2meta_judge_model=None,
        text_only: bool = False,
        tool_call_start: str = "<tool_call>",
        temperature: float = 0.0,
        seed: int = 42,
        max_iteration: int = 10,
        user_prompt_text=None,
        user_prompt_multimodal=None,
    ):
        """Dispatch one example to text-only or tool-assisted reasoning."""

        if text_only:
            return self.generate_text_only(
                content=content,
                user_prompt_text=user_prompt_text,
                temperature=temperature,
                seed=seed,
            )

        question_text, question_images = self._extract_question_text_images(content)
        if not question_images or len(question_images) > 1:
            return self.generate_text_only(
                content=content,
                user_prompt_text=user_prompt_text,
                temperature=temperature,
                seed=seed,
            )
        if len(question_images) != 1:
            raise ValueError(
                "Image-to-meta conversion requires exactly one image; "
                f"received {len(question_images)}."
            )

        geometry = Geometry(question_images=question_images, img2meta_model=img2meta_model)
        reconstructed_image = geometry.convert_question_image_to_meta(question_text)
        if reconstructed_image is None:
            return self.generate_text_only(
                content=content,
                user_prompt_text=user_prompt_text,
                temperature=temperature,
                seed=seed,
            )

        if len(RECONSTRUCTION_CHECK_PROMPT) != 3:
            raise RuntimeError("RECONSTRUCTION_CHECK_PROMPT must contain exactly three parts.")
        check_content = [
            {
                "type": "text",
                "text": RECONSTRUCTION_CHECK_PROMPT[0].replace("<QUESTION_TEXT>", question_text),
            },
            {"type": "image", "image": question_images[0]},
            {"type": "text", "text": RECONSTRUCTION_CHECK_PROMPT[1]},
            {"type": "image", "image": reconstructed_image},
            {"type": "text", "text": RECONSTRUCTION_CHECK_PROMPT[2]},
        ]
        check_response = img2meta_judge_model.generate(check_content, temperature=0.0)
        if self._parse_filter_result(check_response):
            return self.generate_text_only(
                content=content,
                user_prompt_text=user_prompt_text,
                temperature=temperature,
                seed=seed,
            )

        return self.generate_multimodal(
            geometry=geometry,
            content=content,
            reconstructed_image=reconstructed_image,
            user_prompt_multimodal=user_prompt_multimodal,
            tool_call_start=tool_call_start,
            temperature=temperature,
            seed=seed,
            max_iteration=max_iteration,
        )

    def _parallel_dispatch_worker(
        self,
        idx,
        content,
        img2meta_model,
        img2meta_judge_model,
        text_only,
        tool_call_start,
        temperature,
        seed,
        max_iteration,
        user_prompt_text,
        user_prompt_multimodal,
    ):
        outputs = self.generate_with_dispatch(
            content=content,
            img2meta_model=img2meta_model,
            img2meta_judge_model=img2meta_judge_model,
            text_only=text_only,
            tool_call_start=tool_call_start,
            temperature=temperature,
            seed=seed,
            max_iteration=max_iteration,
            user_prompt_text=user_prompt_text,
            user_prompt_multimodal=user_prompt_multimodal,
        )
        return idx, outputs

    def generate_with_dispatch_batch(
        self,
        contents_list,
        img2meta_model=None,
        img2meta_judge_model=None,
        text_only: bool = False,
        tool_call_start: str = "<tool_call>",
        temperature: float = 0.0,
        seed: int = 42,
        max_iteration: int = 10,
        user_prompt_text: str = None,
        user_prompt_multimodal: str = None,
    ):
        """Dispatch examples concurrently while preserving input order."""
        if not contents_list:
            return []

        results = [None] * len(contents_list)
        with ThreadPoolExecutor(max_workers=min(self.max_workers, len(contents_list))) as ex:
            futures = []
            for idx, content in enumerate(contents_list):
                fut = ex.submit(
                    self._parallel_dispatch_worker,
                    idx,
                    content,
                    img2meta_model,
                    img2meta_judge_model,
                    text_only,
                    tool_call_start,
                    temperature,
                    seed,
                    max_iteration,
                    user_prompt_text,
                    user_prompt_multimodal,
                )
                futures.append(fut)
            for fut in as_completed(futures):
                idx, out = fut.result()
                results[idx] = out
        return results

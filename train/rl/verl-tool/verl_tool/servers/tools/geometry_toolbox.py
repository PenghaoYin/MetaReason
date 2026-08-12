

import os
import io
import base64
import re
import math
import json
from PIL import Image
from pathlib import Path
from typing import Union, List, Dict, Any

from utils.geometry import Geometry
from .base import BaseTool, register_tool

def encode_image(img: Image.Image) -> str:
    buffered = io.BytesIO()
    # convert the image to RGB if it is not already
    if img.mode != 'RGB':
        img = img.convert('RGB')
    img.save(buffered, format="JPEG")
    img_str = base64.b64encode(buffered.getvalue()).decode()
    return img_str

def decode_image(img_str):
    img_data = base64.b64decode(img_str)
    img = Image.open(io.BytesIO(img_data))
    return img

def encode_image_url(img: Image.Image) -> str:
    encoded_img = encode_image(img)
    return f"data:image/jpeg;base64,{encoded_img}"

def decode_image_url(img_str):
    if img_str.startswith("data:image/jpeg;base64,"):
        img_str = img_str.split("data:image/jpeg;base64,")[1]
    return decode_image(img_str)

@register_tool
class GeometryToolBox(BaseTool):
    tool_type = "geometry_toolbox"

    stop_tokens = ["</tool_call>"]

    # def __init__(self, num_workers=1):
    #     super().__init__(num_workers)
    #     print("[GeometryToolBox] loaded from:", __file__)

    def get_usage_inst(self):
        return ""

    def parse_action(self, action: str) -> str:
        """Parse the last complete tool-call block into geometry commands."""

        tool_call_match = re.findall(r'<tool_call>(.*?)</tool_call>', action, re.DOTALL)
        if not tool_call_match:
            return "", False
        raw = tool_call_match[-1].strip()
        if not raw:
            return [], True


        pattern = r"(geometry\.[\s\S]*)(?=\bgeometry\.|$)"
        parts = re.findall(pattern, raw)
        commands = []
        for p in parts:
            cmd = p.strip()
            if cmd:
                commands.append(cmd)
        if commands:
            return commands, True
        return [], True

    def load_env(self, trajectory_id):
        """
        Load the environment for the given trajectory_id
        """
        env = self.env_cache.get(trajectory_id)
        if env is None:
            env = {
                "trajectory_id": trajectory_id,
                "geometry": None,
                "metadata": {
                    "turns": 0,
                },
                "previous_obs": [],
                "images": [],
                "temporary_images": [],
                "temporary_image_folder": Path(f"tmp/crop_images/{trajectory_id}"),
            }
            env['temporary_image_folder'].mkdir(parents=True, exist_ok=True)
        return env

    def update_env(self, trajectory_id, env, action, is_valid, extra_field, observation, **kwargs):
        """
        Update the environment for the given trajectory_id
        """
        # save image
        if isinstance(observation, dict) and 'image' in observation:
            if isinstance(observation['image'], str):
                env['images'].append(self.save_image_to_env(trajectory_id, observation['image']))
            elif isinstance(observation['image'], list):
                env['images'].extend([self.save_image_to_env(trajectory_id, img) for img in observation['image']])
        env["metadata"]["turns"] += 1
        env["previous_obs"].append({
            "action": action,
            "is_valid": is_valid,
            "observation": observation,
            "extra_field": extra_field,
            **kwargs
        })

    def delete_env(self, trajectory_id):
        """
        Delete the environment for the given trajectory_id
        """
        env = self.env_cache.pop(trajectory_id, None)

    def save_image_to_env(self, trajectory_id, image: Union[Image.Image, str]) -> str:
        """
        Save the image to the environment for the given trajectory_id
        """
        env = self.load_env(trajectory_id)
        env['temporary_images'].append(image)
        return image

    def conduct_action(self, trajectory_id: str, action: str, extra_field: Dict[str, Any]):


        """
        Execute the parsed action asynchronously.
        """

        parsed_actions, is_valid = self.parse_action(action)
        env = self.load_env(trajectory_id)
        if env['geometry'] is None:
            env['geometry'] = Geometry(meta_data=json.loads(extra_field["question_image_meta"]))


        if not is_valid:

            observation = "No tool call found in your response. Please make sure to use the correct <tool_call>...</tool_call> format."
            done = False
            valid = False
        else:
            done = False
            valid = False
            geometry = env['geometry']
            try:

                if parsed_actions == []:
                    raise ValueError("Empty tool call.")
                else:
                    exec_context = {"geometry": geometry, "math": math}
                    for parsed_action in parsed_actions:
                        exec(parsed_action, {"__builtins__": {}}, exec_context)
                    env['geometry'] = geometry
                current_image = geometry.draw_geometry()
                observation = {
                    'obs': f"<image>",
                    'image': encode_image_url(current_image),
                }
                valid = True
            except Exception as e:
                tool_call_text = '\n'.join(parsed_actions)
                observation = f"Error using tool from geometry sketchpad: {str(e)}.\nYour tool call was: {tool_call_text}. Please check your syntax and try again if needed."


        self.update_env(trajectory_id, env, action, is_valid, extra_field, observation)
        self.save_env(trajectory_id, env)

        return observation, done, valid

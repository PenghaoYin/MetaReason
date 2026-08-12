"""Shared helpers for OpenAI-compatible multimodal clients."""

from __future__ import annotations

import base64
import io
import mimetypes
from pathlib import Path
from typing import Any

SUPPORTED_IMAGE_TYPES = {"image", "image_path", "image_image"}


def encode_image(image: Any) -> dict[str, Any]:
    """Encode a path or PIL-compatible image as an OpenAI ``image_url`` item."""
    if isinstance(image, (str, Path)):
        path = Path(image)
        if not path.is_file():
            raise FileNotFoundError(f"Image not found: {path}")
        image_bytes = path.read_bytes()
        mime_type = mimetypes.guess_type(path.name)[0] or "image/png"
    elif hasattr(image, "save"):
        buffer = io.BytesIO()
        image_mode = getattr(image, "mode", None)
        if image_mode in {"RGBA", "LA", "P"}:
            image = image.convert("RGB")
            image_format = "JPEG"
            mime_type = "image/jpeg"
        elif image_mode == "RGB":
            image_format = "JPEG"
            mime_type = "image/jpeg"
        else:
            image_format = "PNG"
            mime_type = "image/png"
        image.save(buffer, format=image_format)
        image_bytes = buffer.getvalue()
    else:
        raise TypeError(
            f"Expected an image path or PIL-compatible image, got {type(image).__name__}."
        )

    encoded = base64.b64encode(image_bytes).decode("ascii")
    return {
        "type": "image_url",
        "image_url": {"url": f"data:{mime_type};base64,{encoded}"},
    }


def build_messages(content: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert MetaReason content items to OpenAI chat-completion messages."""
    formatted: list[dict[str, Any]] = []
    for item in content:
        item_type = item.get("type")
        if item_type == "text":
            text = item.get("text")
            if not isinstance(text, str):
                raise TypeError("A text content item must contain a string 'text' field.")
            formatted.append({"type": "text", "text": text})
        elif item_type in SUPPORTED_IMAGE_TYPES:
            image_key = item_type
            if image_key not in item:
                raise KeyError(f"Missing {image_key!r} in image content item.")
            formatted.append(encode_image(item[image_key]))
        else:
            raise ValueError(f"Unsupported content type: {item_type!r}.")
    return [{"role": "user", "content": formatted}]


def estimate_tokens(content: list[dict[str, Any]], image_tokens: int = 512) -> int:
    """Return a conservative tokenizer-free estimate used as an OOM guard."""
    total = 0
    for item in content:
        if item.get("type") == "text":
            total += max(1, len(item.get("text", "")) // 2)
        elif item.get("type") in SUPPORTED_IMAGE_TYPES:
            total += image_tokens
    return total


def response_text(message: Any) -> str:
    """Join optional reasoning content and final content from an API response."""
    reasoning = getattr(message, "reasoning_content", None) or ""
    content = getattr(message, "content", None) or ""
    return f"{reasoning}{content}"

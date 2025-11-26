"""
Local Qwen Backend

Backend for locally hosted Qwen VL models using vLLM's OpenAI-compatible server.
"""

import base64
import requests
from io import BytesIO
from typing import Dict, List, Optional
from PIL import Image

from ..parse import ToolParser


class LocalQwenBackend:
    """
    Backend that connects to a locally hosted Qwen VL model via vLLM's OpenAI-compatible API.

    Example vLLM server command:
        vllm serve Qwen/Qwen2.5-VL-7B-Instruct \\
            --dtype bfloat16 \\
            --port 8000 \\
            --api-key dummy
    """

    def __init__(
        self,
        base_url: str = "http://localhost:8000",
        api_key: str = "dummy",
        model: str = "Qwen/Qwen2.5-VL-7B-Instruct",
    ):
        """
        Args:
            base_url: Base URL of the vLLM server
            api_key: API key for the server
            model: Model identifier
        """
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.parser = ToolParser()

    def _encode_image(self, pil_image: Image.Image) -> str:
        """Encode a PIL image to base64."""
        buf = BytesIO()
        pil_image.save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode("utf-8")

    def chat(
        self,
        messages: List[Dict],
        images: Dict[str, Image.Image],
        tools_description: Optional[str] = None,
        max_tokens: int = 1024,
        temperature: float = 1.0,
    ) -> Dict:
        """
        Send a chat request to the local Qwen model.

        Args:
            messages: List of message dicts with 'role' and 'content' keys
            images: Dict mapping image_id -> PIL Image
            tools_description: Optional string describing available tools (unused for now)
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature

        Returns:
            Dict with keys:
                - content: str, the model's text response
                - tool_call: Optional[Dict], parsed tool call if any
        """
        # Convert messages to OpenAI format with embedded images
        converted_messages = []

        for msg in messages:
            role = msg["role"]
            content = msg["content"]

            if role == "system":
                converted_messages.append({"role": "system", "content": content})
            elif role == "user":
                # Attach images as base64 data URLs
                content_parts = []

                # Add text
                content_parts.append({"type": "text", "text": content})

                # Add images
                for image_id, image in images.items():
                    img_b64 = self._encode_image(image)
                    content_parts.append({
                        "type": "image_url",
                        "image_url": {"url": f"data:image/png;base64,{img_b64}"}
                    })

                converted_messages.append({
                    "role": "user",
                    "content": content_parts,
                })
            elif role == "assistant":
                converted_messages.append({"role": "assistant", "content": content})

        # Make the API request
        payload = {
            "model": self.model,
            "messages": converted_messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

        try:
            resp = requests.post(
                f"{self.base_url}/v1/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json=payload,
                timeout=120,
            )
            resp.raise_for_status()
            data = resp.json()
        except requests.RequestException as e:
            return {
                "content": f"Error: {e}",
                "tool_call": None,
            }

        text = data["choices"][0]["message"]["content"]

        # Parse tool calls from the response
        parsed = self.parser.parse(text)
        tool_call = None

        if parsed["status"]:
            tool_call = {
                "code": parsed["content"],
                "error": None,
            }

        return {
            "content": text,
            "tool_call": tool_call,
        }

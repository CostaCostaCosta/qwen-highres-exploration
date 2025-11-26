"""
Base Vision Backend Interface

Defines the abstract interface that all vision model backends must implement.
"""

from typing import Protocol, List, Dict, Optional
from PIL import Image


class VisionBackend(Protocol):
    """
    Abstract interface for vision model backends.

    All backends (local Qwen, Fireworks, GPT-4o, etc.) must implement this interface.
    """

    def chat(
        self,
        messages: List[Dict],
        images: Dict[str, Image.Image],
        tools_description: Optional[str] = None,
        max_tokens: int = 1024,
        temperature: float = 1.0,
    ) -> Dict:
        """
        Send a chat request to the vision model.

        Args:
            messages: List of message dicts with 'role' and 'content' keys
            images: Dict mapping image_id -> PIL Image
            tools_description: Optional string describing available tools
            max_tokens: Maximum tokens to generate
            temperature: Sampling temperature

        Returns:
            Dict with keys:
                - content: str, the model's text response
                - tool_call: Optional[Dict], parsed tool call if any
                    - name: str, tool function name
                    - args: Dict, tool arguments
        """
        ...

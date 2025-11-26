"""
Visual Agent Control Loop

The main agent loop that coordinates:
1. Model inference
2. Tool call parsing
3. Tool execution
4. Follow-up inference with edited images
"""

from io import StringIO
from contextlib import redirect_stdout
from typing import Dict, List, Optional
from PIL import Image

from .tools import VisualToolRegistry
from .parse import ToolParser
from .backends.base import VisionBackend
from .prompts import SYSTEM_PROMPT_WITH_TOOLS, build_user_message


class VisualAgent:
    """
    Agent that executes a visual reasoning loop with tool use.
    """

    def __init__(
        self,
        backend: VisionBackend,
        tool_registry: Optional[VisualToolRegistry] = None,
        max_steps: int = 2,  # Typically: 1 tool call + 1 final answer
    ):
        """
        Args:
            backend: The vision model backend
            tool_registry: Visual tool registry (created if not provided)
            max_steps: Maximum number of model calls
        """
        self.backend = backend
        self.tool_registry = tool_registry or VisualToolRegistry()
        self.parser = ToolParser()
        self.max_steps = max_steps

    def run(
        self,
        page_image: Image.Image,
        user_instruction: str,
        metadata: Optional[Dict] = None,
    ) -> Dict:
        """
        Run the visual agent on a single page/image.

        Args:
            page_image: The document page image
            user_instruction: Natural language instruction/question
            metadata: Optional metadata (e.g., bbox info, available columns/rows)

        Returns:
            Dict with:
                - answer: str, final answer from the model
                - images_used: List[str], IDs of all images used
                - tool_calls: List[Dict], history of tool calls
                - success: bool, whether execution succeeded
        """
        # Register the initial image
        image_id = self.tool_registry.register(page_image)
        images = {image_id: page_image}

        # Build messages
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT_WITH_TOOLS},
            {
                "role": "user",
                "content": build_user_message(
                    user_instruction,
                    metadata.get("available_columns") if metadata else None,
                    metadata.get("available_rows") if metadata else None,
                )
            },
        ]

        tool_calls_history = []
        captured_output = None

        # Step 1: First model call (may produce a tool call)
        resp = self.backend.chat(
            messages=messages,
            images=images,
            tools_description=SYSTEM_PROMPT_WITH_TOOLS,
        )

        first_response = resp["content"]
        parsed = self.parser.parse(first_response)

        if not parsed["status"] or parsed["error_code"] == "NOTOOL":
            # No tool call, model gave answer directly
            return {
                "answer": first_response,
                "images_used": list(images.keys()),
                "tool_calls": [],
                "success": True,
            }

        # Execute the tool call
        code = parsed["content"]
        tool_calls_history.append({"code": code, "error": None})

        # Build execution context
        context = self._build_tool_context(
            image_id=image_id,
            metadata=metadata,
        )

        # Capture output via display()
        def display(obj):
            nonlocal captured_output
            captured_output = obj

        context["display"] = display

        # Execute code
        exec_error = None
        exec_stdout = None
        try:
            f = StringIO()
            with redirect_stdout(f):
                exec(code, context)
            exec_stdout = f.getvalue()
        except Exception as e:
            exec_error = str(e)
            tool_calls_history[-1]["error"] = exec_error

        # Check if execution succeeded and produced an image
        if exec_error is None and isinstance(captured_output, str):
            # captured_output should be an image_id
            new_image = self.tool_registry.get(captured_output)
            if new_image:
                images[captured_output] = new_image

                # Step 2: Second model call with edited image
                trimmed_response = self.parser.trim_to_action_end(first_response)
                observation = "\nOBSERVATION: Execution success. The edited image is shown."

                messages.append({"role": "assistant", "content": trimmed_response + observation})

                # Call model again
                resp = self.backend.chat(
                    messages=messages,
                    images=images,
                    tools_description=None,  # No more tools needed
                )

                return {
                    "answer": resp["content"],
                    "images_used": list(images.keys()),
                    "tool_calls": tool_calls_history,
                    "success": True,
                }

        # If tool execution failed or didn't produce output
        trimmed_response = self.parser.trim_to_action_end(first_response)
        observation = f"\nOBSERVATION: Execution failed. Error: {exec_error or 'No output produced'}"

        messages.append({"role": "assistant", "content": trimmed_response + observation})

        # Give model one more chance to answer without tools
        resp = self.backend.chat(
            messages=messages,
            images=images,
            tools_description=None,
        )

        return {
            "answer": resp["content"],
            "images_used": list(images.keys()),
            "tool_calls": tool_calls_history,
            "success": False,
        }

    def _build_tool_context(self, image_id: str, metadata: Optional[Dict]) -> Dict:
        """
        Build the execution context for tool calls.

        Args:
            image_id: ID of the current image
            metadata: Optional metadata with bbox info

        Returns:
            Dict of variables available to exec()
        """
        context = {
            "image_0": image_id,  # The initial image
            "focus_on_columns_with_mask": lambda cols, bbox: self.tool_registry.focus_on_columns_with_mask(
                image_id, cols, bbox
            ),
            "focus_on_columns_with_draw": lambda cols, bbox: self.tool_registry.focus_on_columns_with_draw(
                image_id, cols, bbox
            ),
            "focus_on_columns_with_highlight": lambda cols, bbox: self.tool_registry.focus_on_columns_with_highlight(
                image_id, cols, bbox
            ),
            # Add more tools as needed...
        }

        # Add metadata if available
        if metadata:
            if "columns_bbox" in metadata:
                context["columns_bbox"] = metadata["columns_bbox"]
            if "rows_bbox" in metadata:
                context["rows_bbox"] = metadata["rows_bbox"]

        return context


def run_visual_agent(
    backend: VisionBackend,
    tool_registry: VisualToolRegistry,
    page_image: Image.Image,
    user_instruction: str,
    metadata: Optional[Dict] = None,
    max_steps: int = 2,
) -> Dict:
    """
    Convenience function to run a visual agent.

    Args:
        backend: Vision model backend
        tool_registry: Tool registry
        page_image: Document page image
        user_instruction: Natural language instruction
        metadata: Optional metadata
        max_steps: Max model calls

    Returns:
        Result dict from agent.run()
    """
    agent = VisualAgent(backend, tool_registry, max_steps)
    return agent.run(page_image, user_instruction, metadata)

"""
Tool Call Parser

Extracts Python code from model responses, adapted from verl/tooluse/parse.py.
"""


class ToolParser:
    """
    Parses model responses to extract tool calls (Python code blocks).
    """

    def parse(self, response: str) -> dict:
        """
        Parse a model response to extract Python code from ```python``` blocks.

        Args:
            response: The model's text response

        Returns:
            dict with keys:
                - status: bool, whether parsing succeeded
                - content: str, the extracted Python code
                - message: str, description of the result
                - error_code: str, error code if failed (NOTOOL, unknown, etc.)
        """
        if isinstance(response, dict) and 'content' in response:
            response = response['content']

        orig_content = response.replace("\_", "_")
        content = orig_content.replace("\\", "")

        try:
            start_pos = content.find("```python")
            if start_pos != -1:
                content = content[start_pos + len("```python"):]

            end_pos = content.find("```")
            if end_pos != -1:
                content = content[:end_pos]

            if start_pos == -1:
                return {
                    'status': False,
                    'content': content,
                    'message': 'No tool call',
                    'error_code': 'NOTOOL'
                }

            if start_pos == -1 or end_pos == -1:
                return {
                    'status': False,
                    'content': content,
                    'message': 'Program is NOT enclosed in ```python``` properly.',
                    'error_code': 'unknown'
                }

            if len(content) > 0:
                # Try to compile to check syntax
                compile(content, "prog.py", "exec")
                return {
                    'status': True,
                    'content': content,
                    'message': 'Parsing succeeded.',
                    'error_code': ''
                }
            else:
                return {
                    'status': False,
                    'content': content,
                    'message': "The content is empty, or it failed to parse the content correctly.",
                    'error_code': 'unknown'
                }
        except Exception as err:
            return {
                'status': False,
                'content': content,
                'message': f"Unexpected {type(err)}: {err}.",
                'error_code': 'unknown'
            }

    def trim_to_action_end(self, text: str) -> str:
        """
        Trim text to the end of the last code block.
        Used for building follow-up prompts.
        """
        last_code_block_start = text.rfind("```")
        if last_code_block_start == -1:
            return text

        preceding_code_block_start = text.rfind("```", 0, last_code_block_start)
        if preceding_code_block_start == -1:
            return text

        return text[:last_code_block_start + 3]

"""
System Prompts and Tool Descriptions

Defines the prompts that instruct the model how to use visual tools.
Adapted from examples/format_prompt/chartQA.jinja
"""

SYSTEM_PROMPT_WITH_TOOLS = """
Here are some tools that can help you. All are python codes. They will be available in your execution environment.
You will be given a document/chart/table image and a question or instruction.

Notice that you, as an AI assistant, are not good at answering questions when there are too many unnecessary and irrelevant information.
You should determine which parts of the image are relevant and use the provided tools to focus on them.

Below are the available visual tools:

```python
def focus_on_columns_with_highlight(image_id, columns_to_focus_on, all_columns_bounding_boxes):
    \"\"\"
    Focus on specific columns by adding light transparent red highlight.

    Args:
        image_id (str): ID of the image to process
        columns_to_focus_on (List[str]): column names to highlight
        all_columns_bounding_boxes (Dict[str, Dict]): bbox mapping for all columns

    Returns:
        str: ID of the newly created highlighted image
    \"\"\"

def focus_on_rows_with_highlight(image_id, rows_to_focus_on, all_rows_bounding_boxes):
    \"\"\"
    Focus on specific rows by adding light transparent red highlight.

    Args:
        image_id (str): ID of the image to process
        rows_to_focus_on (List[str]): row headers to highlight
        all_rows_bounding_boxes (Dict[str, Dict]): bbox mapping for all rows

    Returns:
        str: ID of the newly created highlighted image
    \"\"\"

def focus_on_columns_with_mask(image_id, columns_to_focus_on, all_columns_bounding_boxes):
    \"\"\"
    Focus on specific columns by masking out (whitening) all others.

    Args:
        image_id (str): ID of the image to process
        columns_to_focus_on (List[str]): column names to keep visible
        all_columns_bounding_boxes (Dict[str, Dict]): bbox mapping for all columns

    Returns:
        str: ID of the newly created masked image
    \"\"\"

def focus_on_columns_with_draw(image_id, columns_to_focus_on, all_columns_bounding_boxes):
    \"\"\"
    Focus on specific columns by drawing red boxes around them.

    Args:
        image_id (str): ID of the image to process
        columns_to_focus_on (List[str]): column names to box
        all_columns_bounding_boxes (Dict[str, Dict]): bbox mapping for all columns

    Returns:
        str: ID of the newly created image with boxes
    \"\"\"

def display(new_image_id):
    \"\"\"
    Display an image as output. This must be called to return your edited image.

    Args:
        new_image_id (str): ID of the image to display as output
    \"\"\"
```

# GOAL #:
Based on the above tools, reason about how to solve the user request and generate actions step by step.
Each action is a python function call. You may use multiple tools in sequence.

# REQUIREMENTS #:
1. The generated actions must resolve the user request perfectly.
2. The arguments must match the format specified in the tool descriptions.
3. When you have the answer, state it as: ANSWER: <your answer>. Extract the final answer in FINAL ANSWER: <final answer> and end with TERMINATE.
4. The initial image is stored as "image_0". You can reference it by this ID.
5. Use as few tools as possible. Only use tools when they will genuinely help.
6. If you have multiple answers, separate them with || marks. Example: Alice||Bob
7. When focusing on columns, you often need multiple columns, not just one.
8. If you don't think you have enough information after using tools, answer based on the original image.
9. Only ONE turn of action (ACTION 0) is allowed. Provide your answer after at most one ACTION call.

# EXAMPLE: Simple question that doesn't require any tool
# USER REQUEST #: What is the title of this table?
# RESULT #:
THOUGHT 0: The question doesn't require any tool. I can see the title directly.
ACTION 0: No action needed.
ANSWER: The title of the table is "Customer Information". FINAL ANSWER: Customer Information. TERMINATE

# EXAMPLE: Focus on specific columns
# USER REQUEST #: Who had the same game version as John Roth?
# Available columns: ['Manager Name', 'Game Version', 'Game Score']
# RESULT #:
THOUGHT 0: To identify who had the same game version as John Roth, I need to focus on 'Manager Name' and 'Game Version' columns.
ACTION 0:
```python
new_image_id = focus_on_columns_with_draw("image_0", ["Game Version", "Manager Name"], columns_bbox)
display(new_image_id)
```
OBSERVATION: Execution success. The output is as follows:
<edited image will be shown to you>
THOUGHT 1: Now I can see clearly. John Roth has version 'v1.2'. Alice Smith and Bob Johnson also have 'v1.2'.
ANSWER: Alice Smith and Bob Johnson had the same game version as John Roth. FINAL ANSWER: Alice Smith||Bob Johnson. TERMINATE
"""


def build_user_message(query: str, available_columns: list = None, available_rows: list = None) -> str:
    """
    Build the user message for a document question.

    Args:
        query: The user's question
        available_columns: List of available column names (if applicable)
        available_rows: List of available row names (if applicable)

    Returns:
        Formatted user message string
    """
    msg = f"# USER REQUEST #: {query}\n"

    if available_columns:
        msg += f"# Available columns: {available_columns}\n"

    if available_rows:
        msg += f"# Available rows: {available_rows}\n"

    return msg

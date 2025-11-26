# VTool Agent

A generic visual-tool agent framework extracted from VTool-R1 that enables vision-language models to use visual editing tools for improved document understanding.

## Overview

VTool Agent provides a reusable framework for:
- **Visual Tool Execution**: Models can generate Python code to manipulate images (mask, highlight, draw boxes)
- **Multi-Backend Support**: Works with local models (Qwen via vLLM), Fireworks API, or OpenAI
- **Document Ingestion**: Convert PDFs, images, and other formats into processable pages
- **Agent Loop**: Orchestrate model inference, tool execution, and follow-up reasoning

## Architecture

```
vtool_agent/
├── __init__.py           # Package exports
├── tools.py              # Visual tool registry (mask, highlight, draw, etc.)
├── parse.py              # Tool call parser (extracts Python code from responses)
├── agent_loop.py         # Main agent control loop
├── prompts.py            # System prompts and tool descriptions
├── docs_ingest.py        # Document ingestion pipeline
└── backends/
    ├── base.py           # Abstract backend interface
    ├── local_qwen.py     # Local Qwen via vLLM
    └── fireworks_qwen.py # (TODO) Fireworks API backend
```

## Installation

### Using UV (recommended)

```bash
# Create a new UV environment
uv venv vtool_agent_env --python 3.10

# Activate the environment
source vtool_agent_env/bin/activate

# Install core dependencies
uv pip install pillow opencv-python requests pdf2image numpy

# Optional: Install vLLM for local inference
uv pip install vllm torch

# Optional: Install transformers for direct model loading
uv pip install transformers qwen-vl-utils
```

### Using pip

```bash
pip install pillow opencv-python requests pdf2image numpy

# Optional
pip install vllm torch
pip install transformers qwen-vl-utils
```

## Usage

### 1. Start a Local Model Server (vLLM)

```bash
vllm serve Qwen/Qwen2.5-VL-7B-Instruct \
    --dtype bfloat16 \
    --port 8000 \
    --api-key dummy
```

### 2. Run the Agent

```python
from pathlib import Path
from vtool_agent import VisualToolRegistry, run_visual_agent
from vtool_agent.backends.local_qwen import LocalQwenBackend
from vtool_agent.docs_ingest import ingest_documents

# Set up backend
backend = LocalQwenBackend(
    base_url="http://localhost:8000",
    api_key="dummy",
    model="Qwen/Qwen2.5-VL-7B-Instruct",
)

# Set up tool registry
tool_registry = VisualToolRegistry()

# Ingest documents
documents = ingest_documents("./my_documents", output_dir="./processed")

# Get first page
first_doc = list(documents.values())[0]
page_image = first_doc[0]["image"]

# Run agent
result = run_visual_agent(
    backend=backend,
    tool_registry=tool_registry,
    page_image=page_image,
    user_instruction="What is the total amount in this invoice?",
    metadata=None,  # Optional: add bbox metadata
)

print(result["answer"])
```

### 3. Example Script

Run the provided example:

```bash
# Full pipeline (requires documents in ./sample_documents/)
python example_vtool_agent.py

# Simple test with generated image
python example_vtool_agent.py --test
```

## How It Works

### Agent Loop

1. **First Model Call**: The model sees the original image and system prompt describing available tools. It may:
   - Answer directly (no tools needed)
   - Generate a Python tool call to edit the image

2. **Tool Execution**: If the model generates a tool call:
   - Parse the Python code from the response
   - Execute it in a sandboxed context
   - Capture the edited image output

3. **Second Model Call** (if tool was used): The model sees:
   - The original image
   - The edited image
   - Its previous reasoning
   - An observation about tool execution success/failure
   - It then provides the final answer

### Visual Tools

The agent has access to these tools:

- `focus_on_columns_with_mask`: Mask out irrelevant columns
- `focus_on_columns_with_draw`: Draw red boxes around columns
- `focus_on_columns_with_highlight`: Add transparent red highlight to columns
- `focus_on_rows_with_mask`: Mask out irrelevant rows
- `focus_on_rows_with_draw`: Draw red boxes around rows
- `focus_on_rows_with_highlight`: Add transparent red highlight to rows

All tools take bounding box metadata that describes regions in the image.

### Adding a New Backend

Implement the `VisionBackend` protocol:

```python
from vtool_agent.backends.base import VisionBackend

class MyBackend:
    def chat(self, messages, images, tools_description=None, max_tokens=1024, temperature=1.0):
        # 1. Convert messages + images to your API format
        # 2. Call your model
        # 3. Return {"content": text_response, "tool_call": parsed_call_or_none}
        pass
```

## Key Design Decisions

1. **Image Registry by ID**: Tools work with image IDs rather than directly passing PIL images. This makes it easy to track which images were used and allows for more complex multi-image workflows.

2. **Code Execution**: Tool calls are expressed as Python code that's executed in a controlled context. This is more flexible than JSON-based tool calls and allows the model to compose multiple tools.

3. **Abstract Backend**: The backend interface is minimal, making it easy to plug in different model APIs (local, Fireworks, OpenAI, etc.).

4. **Optional Metadata**: Bounding box metadata is optional. For general document understanding, you may not need it. For table/chart QA, it's helpful to provide column/row bounding boxes.

## Comparison to VTool-R1 Eval Scripts

The original eval scripts (`eval_qwen_no_rl.py`, etc.) hardcode the tool execution loop inline. This package extracts the reusable parts:

| Component | VTool-R1 Eval Scripts | VTool Agent |
|-----------|----------------------|-------------|
| Tool definitions | Imported from `verl.tooluse.tools` | Wrapped in `VisualToolRegistry` |
| Parser | Imported from `verl.tooluse.parse` | Standalone `ToolParser` class |
| Backend | Hardcoded vLLM calls | Abstract `VisionBackend` interface |
| Agent loop | Inline in eval script | Reusable `VisualAgent` class |
| Prompts | Loaded from Jinja templates | Python string constants |

## Next Steps

- [ ] Add Fireworks backend implementation
- [ ] Add more visual tools (zoom, crop, rotate, etc.)
- [ ] Support multi-page document reasoning
- [ ] Add evaluation metrics
- [ ] Add unit tests

## License

Same as VTool-R1 parent project.

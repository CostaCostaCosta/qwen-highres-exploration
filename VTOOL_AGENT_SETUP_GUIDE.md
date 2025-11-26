# VTool Agent Setup Guide

This guide walks you through setting up and running the vtool_agent package with a vanilla LLM (no RL training).

## What Was Built

Following the plan from the requirements, I've created a complete **vtool_agent** package that extracts the core visual-tool agent functionality from VTool-R1's eval scripts. Here's what it includes:

### Package Structure

```
vtool_agent/
├── __init__.py              # Package exports
├── README.md                # Package documentation
├── tools.py                 # Visual tool registry (240 lines)
├── parse.py                 # Tool call parser (87 lines)
├── agent_loop.py            # Main agent control loop (191 lines)
├── prompts.py               # System prompts (149 lines)
├── docs_ingest.py           # Document ingestion (208 lines)
└── backends/
    ├── __init__.py
    ├── base.py              # Abstract interface (36 lines)
    └── local_qwen.py        # Local Qwen backend (115 lines)
```

### Key Components

1. **VisualToolRegistry** (`tools.py`): Manages image transformations
   - `focus_on_columns_with_mask/draw/highlight`
   - `focus_on_rows_with_mask/draw/highlight`
   - Tracks images by ID for clean API

2. **ToolParser** (`parse.py`): Extracts Python code from model responses
   - Parses ```python``` blocks
   - Validates syntax
   - Trims responses for follow-up prompts

3. **VisualAgent** (`agent_loop.py`): Orchestrates the reasoning loop
   - First call: Model sees image + tools, may generate code
   - Execution: Parse and run tool calls
   - Second call: Model sees original + edited image, gives final answer

4. **VisionBackend** (`backends/base.py`): Abstract interface
   - Plug in different model APIs
   - LocalQwenBackend implements for vLLM

5. **DocumentIngester** (`docs_ingest.py`): Convert docs to images
   - PDF → per-page PNGs
   - Images → standardized format
   - Batch folder processing

## Prerequisites

- Python 3.10+
- UV (installed at `/home/eddie/.local/bin/uv`)
- (Optional) GPU for running local Qwen models

## Setup Steps

### 1. Environment Setup

The UV environment is already created at `vtool_agent_env/`. To use it:

```bash
cd /home/eddie/repos/VTool-R1

# Activate the UV environment
source vtool_agent_env/bin/activate

# Verify installation
python -c "import PIL, cv2, requests, pdf2image, numpy; print('All dependencies loaded!')"
```

Already installed packages:
- pillow==12.0.0
- opencv-python==4.12.0.88
- numpy==2.2.6
- pdf2image==1.17.0
- requests==2.32.5

### 2. Install vLLM Dependencies (One-Time)

Install PyTorch 2.9.0 and vLLM in the same UV environment:

```bash
source vtool_agent_env/bin/activate

# Install PyTorch 2.9.0 with CUDA 12.9 (required for RTX 5090 Blackwell)
uv pip install torch==2.9.0 torchvision --index-url https://download.pytorch.org/whl/cu129

# Install vLLM 0.11.2+ and required dependencies
uv pip install "vllm>=0.11.2" "transformers>=4.57.0" "qwen-vl-utils>=0.0.14" "accelerate>=0.30.0"

# Verify installation
python -c "import vllm; import torch; print(f'vLLM: {vllm.__version__}, PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}')"
```

**Note**: This may take 5-10 minutes as vLLM is ~2GB. Only needs to be done once.
**Important**: These specific versions (PyTorch 2.9.0 + CUDA 12.9) are required for RTX 5090 (Blackwell architecture).

### 3. Start vLLM Server (Local Qwen Backend)

In a separate terminal (Terminal 1):

```bash
cd /home/eddie/repos/VTool-R1
source vtool_agent_env/bin/activate

# Start the server
vllm serve Qwen/Qwen2.5-VL-7B-Instruct \
    --dtype bfloat16 \
    --port 8000 \
    --api-key dummy \
    --gpu-memory-utilization 0.9
```

This will:
- Download Qwen2.5-VL-7B-Instruct (if not cached)
- Start an OpenAI-compatible API server on port 8000
- Accept requests with the dummy API key

**Keep this terminal running** - it's your model server.

**Note**: You can use any Qwen VL model:
- `Qwen/Qwen2.5-VL-3B-Instruct` (smaller, faster)
- `Qwen/Qwen2.5-VL-7B-Instruct` (balanced)
- `Qwen/Qwen2.5-VL-32B-Instruct` (larger, more capable)

### 4. Prepare Sample Documents

In your second terminal (Terminal 2):

```bash
cd /home/eddie/repos/VTool-R1
source vtool_agent_env/bin/activate

# Create a sample documents folder
mkdir -p sample_documents

# Add some PDFs, PNGs, or JPGs to test with
# For example, copy some invoices, tables, or charts:
cp /path/to/your/documents/*.pdf sample_documents/
```

### 5. Run the Example Script

#### Option A: Full Pipeline (with real documents)

```bash
source vtool_agent_env/bin/activate
python example_vtool_agent.py
```

This will:
1. Connect to the vLLM server
2. Ingest all documents from `sample_documents/`
3. Run the agent on the first page
4. Display results

#### Option B: Simple Test (no documents required)

```bash
source vtool_agent_env/bin/activate
python example_vtool_agent.py --test
```

This creates a dummy table image and tests the agent loop without requiring real documents.

### 6. Use the Package in Your Own Code

Make sure to activate the UV environment first:

```bash
cd /home/eddie/repos/VTool-R1
source vtool_agent_env/bin/activate
```

Then use the package in your Python scripts:

```python
from vtool_agent import VisualToolRegistry, run_visual_agent
from vtool_agent.backends.local_qwen import LocalQwenBackend
from vtool_agent.docs_ingest import ingest_documents

# Setup - connect to the vLLM server running in Terminal 1
backend = LocalQwenBackend(
    base_url="http://localhost:8000",
    api_key="dummy",
    model="Qwen/Qwen2.5-VL-7B-Instruct",
)
tool_registry = VisualToolRegistry()

# Ingest documents
documents = ingest_documents("./sample_documents", output_dir="./processed_docs")

# Process a page
for doc_name, pages in documents.items():
    for page_info in pages:
        result = run_visual_agent(
            backend=backend,
            tool_registry=tool_registry,
            page_image=page_info["image"],
            user_instruction="Extract the total amount.",
            metadata=None,  # Add bbox info if available
        )
        print(f"{doc_name} page {page_info['page_num']}: {result['answer']}")
```

## How It Maps to the Original Plan

### Phase 0.2: Study Eval Scripts ✓

Analyzed:
- `eval/eval_qwen_no_rl.py` (476 lines)
- `eval/eval_qwen_tableqa_no_rl.py` (483 lines)
- `eval/eval_gpt_with_tool.py` (480 lines)

Key findings:
- Two-step process: first call generates tool code, second call sees edited image
- Parser extracts ```python``` blocks
- Tools operate on PIL images with bounding boxes
- `display()` function captures output

### Phase 1: Extract Generic Agent Core ✓

Created `vtool_agent/` package with:

1. **tools.py**: ✓
   - Copied visual tools from `verl/tooluse/tools.py`
   - Wrapped in `VisualToolRegistry` class
   - Image management by ID

2. **agent_loop.py**: ✓
   - Extracted control loop logic from eval scripts
   - `VisualAgent` class orchestrates execution
   - Handles tool call parsing, execution, follow-up

3. **backends/base.py**: ✓
   - Defined `VisionBackend` protocol
   - Abstract interface for `chat()` method

4. **backends/local_qwen.py**: ✓
   - Implements `VisionBackend` for vLLM
   - Encodes images to base64
   - Makes OpenAI-compatible API calls

### Phase 2: Document Ingestion ✓

Created `docs_ingest.py`:

- **PDF handling**: Uses `pdf2image` to render pages
- **Image handling**: Direct PIL loading
- **Folder batch processing**: Process multiple files
- **Metadata**: Optional JSON export

### Phase 3: Local Model Backend ✓

Implemented `LocalQwenBackend`:

- Uses vLLM's OpenAI-compatible `/v1/chat/completions` endpoint
- Embeds images as base64 data URLs
- Parses tool calls from responses
- Easy to configure (base_url, api_key, model)

## Comparison to Original Eval Scripts

| Aspect | Original Eval Scripts | vtool_agent Package |
|--------|----------------------|---------------------|
| Reusability | Monolithic, hard to extract | Modular, importable |
| Backend | Hardcoded vLLM | Pluggable backends |
| Tool Management | Global functions | `VisualToolRegistry` class |
| Agent Loop | Inline in script | `VisualAgent` class |
| Document Processing | Manual | `DocumentIngester` class |
| Configuration | Script variables | Constructor args |

## What You Can Do Now

1. **Process your own documents**: Put PDFs/images in `sample_documents/` and run
2. **Test different queries**: Modify `user_instruction` in the example script
3. **Add bounding box metadata**: Enhance results by providing column/row bboxes
4. **Experiment with models**: Try Qwen 3B, 7B, or 32B
5. **Build custom workflows**: Import the package and create your own pipelines

## Next Steps (Optional Enhancements)

1. **Add Fireworks Backend**: Implement `backends/fireworks_qwen.py` for cloud inference
2. **Add More Tools**: Zoom, crop, rotate, OCR, etc.
3. **Multi-Page Reasoning**: Let agent decide which page to inspect next
4. **Evaluation Metrics**: Port scoring logic from original eval scripts
5. **Batch Processing**: Process entire document folders efficiently

## Troubleshooting

### vLLM Not Installed

```bash
cd /home/eddie/repos/VTool-R1
source vtool_agent_env/bin/activate

# Install PyTorch 2.9.0 with CUDA 12.9 (RTX 5090 Blackwell)
uv pip install torch==2.9.0 torchvision --index-url https://download.pytorch.org/whl/cu129

# Install vLLM 0.11.2+ and dependencies
uv pip install "vllm>=0.11.2" "transformers>=4.57.0" "qwen-vl-utils>=0.0.14" "accelerate>=0.30.0"

# Test
python -c "import vllm; import torch; print(f'vLLM: {vllm.__version__}, PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}')"
```

### vLLM Server Not Starting

```bash
# Ensure environment is activated
source vtool_agent_env/bin/activate

# Check GPU availability
nvidia-smi

# Try with smaller model
vllm serve Qwen/Qwen2.5-VL-3B-Instruct --dtype bfloat16 --port 8000 --api-key dummy

# Reduce memory usage
vllm serve Qwen/Qwen2.5-VL-7B-Instruct --dtype bfloat16 --port 8000 --api-key dummy --gpu-memory-utilization 0.7
```

### Connection Errors

```bash
# Test if server is reachable
curl http://localhost:8000/v1/models

# Check if port is already in use
lsof -i :8000

# Ensure vLLM server is running in Terminal 1
# Check Terminal 1 for error messages
```

### Import Errors

```bash
# BOTH terminals need UV environment activated
source vtool_agent_env/bin/activate

# Verify correct directory
pwd  # Should be /home/eddie/repos/VTool-R1

# Check Python version
python --version  # Should be 3.10.18

# Reinstall dependencies if needed
uv pip install pillow opencv-python requests pdf2image numpy
```

### PDF Processing Fails

```bash
# pdf2image requires poppler-utils
sudo apt-get install poppler-utils  # Ubuntu/Debian
brew install poppler                 # macOS
```

## File Locations

- Package: `/home/eddie/repos/VTool-R1/vtool_agent/`
- UV Environment: `/home/eddie/repos/VTool-R1/vtool_agent_env/`
- Example Script: `/home/eddie/repos/VTool-R1/example_vtool_agent.py`
- Setup Guide: `/home/eddie/repos/VTool-R1/VTOOL_AGENT_SETUP_GUIDE.md`

## Summary

You now have a complete, reusable vtool_agent package that:

✓ Works with vanilla (non-RL) vision-language models
✓ Uses UV for clean environment management
✓ Extracts the visual-tool agent pattern from VTool-R1
✓ Supports local Qwen models via vLLM
✓ Ingests PDFs and images for batch processing
✓ Provides a simple API for custom workflows

The package is ready to use for document understanding tasks with visual tool augmentation, no RL training required!

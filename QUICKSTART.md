# VTool Agent - Quick Start

## TL;DR

I've created a complete **vtool_agent** package that extracts VTool-R1's visual-tool agent into a reusable framework. It works with vanilla LLMs (no RL training) using UV for environment management.

## What You Got

```
vtool_agent/               # Reusable package
├── __init__.py           # Public API
├── tools.py              # Visual tool registry
├── parse.py              # Tool call parser
├── agent_loop.py         # Main control loop
├── prompts.py            # System prompts
├── docs_ingest.py        # PDF/image ingestion
├── backends/
│   ├── base.py          # Abstract interface
│   └── local_qwen.py    # vLLM backend
└── README.md            # Detailed docs

vtool_agent_env/          # UV virtual environment (Python 3.10)
example_vtool_agent.py    # Example usage script
VTOOL_AGENT_SETUP_GUIDE.md  # Complete setup guide
```

## Run It Now (4 Steps)

### 0. Install vLLM (One-Time Setup)

```bash
cd /home/eddie/repos/VTool-R1
source vtool_agent_env/bin/activate

# Install PyTorch 2.9.0 with CUDA 12.9 (for RTX 5090 Blackwell)
uv pip install torch==2.9.0 torchvision --index-url https://download.pytorch.org/whl/cu129

# Install vLLM 0.11.2+ and dependencies
uv pip install "vllm>=0.11.2" "transformers>=4.57.0" "qwen-vl-utils>=0.0.14" "accelerate>=0.30.0"

# Verify installation
python -c "import vllm; import torch; print(f'vLLM: {vllm.__version__}, PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}')"
```

**Note**: This may take 5-10 minutes. vLLM is large (~2GB). Skip if already installed.
**Important**: These versions are specifically for RTX 5090 (Blackwell) with CUDA 12.9.

### 1. Start vLLM Server (Terminal 1)

```bash
cd /home/eddie/repos/VTool-R1
source vtool_agent_env/bin/activate

# Start with 3B model (recommended for testing, uses ~6GB VRAM)
vllm serve Qwen/Qwen2.5-VL-3B-Instruct \
    --dtype bfloat16 \
    --port 8000 \
    --api-key dummy

# OR use 7B model (more capable, needs memory tuning, uses ~16GB VRAM)
# vllm serve Qwen/Qwen2.5-VL-7B-Instruct \
#     --dtype bfloat16 \
#     --port 8000 \
#     --api-key dummy \
#     --gpu-memory-utilization 0.85 \
#     --max-model-len 32000 \
#     --max-num-seqs 4
```

**Keep this terminal running** - it's your model server.

**Tip**: Start with 3B model for testing. It's faster and uses less memory.

### 2. Run Example (Terminal 2)

```bash
cd /home/eddie/repos/VTool-R1
source vtool_agent_env/bin/activate

# Option A: Simple test (no documents needed)
python example_vtool_agent.py --test

# Option B: Process real documents
mkdir -p sample_documents
# Add some PDFs or images to sample_documents/
python example_vtool_agent.py
```

## Use in Your Code

```python
from vtool_agent import VisualToolRegistry, run_visual_agent
from vtool_agent.backends.local_qwen import LocalQwenBackend
from vtool_agent.docs_ingest import ingest_documents

# Setup
backend = LocalQwenBackend()
tool_registry = VisualToolRegistry()

# Process documents
docs = ingest_documents("./my_docs")
page_img = list(docs.values())[0][0]["image"]

# Run agent
result = run_visual_agent(
    backend=backend,
    tool_registry=tool_registry,
    page_image=page_img,
    user_instruction="What is the total amount?",
)

print(result["answer"])
```

## How It Works

1. **Model sees image + tool descriptions**
   - Decides whether to use tools
   - May generate Python code to edit image

2. **Tool execution** (if model generated code)
   - Parse and run the code
   - Capture edited image

3. **Model sees original + edited image**
   - Provides final answer

## What's Different from VTool-R1 Eval Scripts?

| Feature | Eval Scripts | vtool_agent |
|---------|-------------|-------------|
| Reusability | Monolithic | Modular package |
| Backend | Hardcoded | Pluggable |
| Environment | conda | UV |
| Configuration | Inline variables | Constructor args |
| Documentation | Comments | README + setup guide |

## Key Files

- **This File**: `QUICKSTART.md` - Quick reference (you are here)
- **Two Terminal Setup**: `TWO_TERMINAL_SETUP.md` - Visual guide for terminal setup
- **Setup Guide**: `VTOOL_AGENT_SETUP_GUIDE.md` - Comprehensive instructions
- **Package README**: `vtool_agent/README.md` - Package documentation
- **Example**: `example_vtool_agent.py` - Working example

## Dependencies

**Already Installed (Core):**
```
✓ pillow==12.0.0
✓ opencv-python==4.12.0.88
✓ numpy==2.2.6
✓ pdf2image==1.17.0
✓ requests==2.32.5
```

**To Install (for vLLM server on RTX 5090):**
```
uv pip install torch==2.9.0 torchvision --index-url https://download.pytorch.org/whl/cu129
uv pip install "vllm>=0.11.2" "transformers>=4.57.0" "qwen-vl-utils>=0.0.14" "accelerate>=0.30.0"
```

## Next Steps

1. **Install vLLM**: Run step 0 above (one-time, ~5-10 min)
2. **Start server**: Terminal 1 - run the vLLM server (step 1)
3. **Run example**: Terminal 2 - test with `python example_vtool_agent.py --test`
4. **Add documents**: Put PDFs/images in `sample_documents/`
5. **Integrate**: Use the package in your own code

## Troubleshooting

**vLLM not installed?**
```bash
source vtool_agent_env/bin/activate
# For RTX 5090 (Blackwell) - CUDA 12.9 + PyTorch 2.9.0
uv pip install torch==2.9.0 torchvision --index-url https://download.pytorch.org/whl/cu129
uv pip install "vllm>=0.11.2" "transformers>=4.57.0" "qwen-vl-utils>=0.0.14" "accelerate>=0.30.0"
```

**vLLM server won't start / Out of Memory?**
```bash
# Option 1: Use 3B model (recommended, ~6GB VRAM)
vllm serve Qwen/Qwen2.5-VL-3B-Instruct --dtype bfloat16 --port 8000 --api-key dummy

# Option 2: Reduce 7B model memory usage
vllm serve Qwen/Qwen2.5-VL-7B-Instruct \
    --dtype bfloat16 --port 8000 --api-key dummy \
    --gpu-memory-utilization 0.85 \
    --max-model-len 32000 \
    --max-num-seqs 4

# Option 3: Use legacy engine (disable V1)
vllm serve Qwen/Qwen2.5-VL-7B-Instruct \
    --dtype bfloat16 --port 8000 --api-key dummy \
    --disable-v1 --gpu-memory-utilization 0.85

# Option 4: Set PyTorch memory config
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
vllm serve Qwen/Qwen2.5-VL-7B-Instruct --dtype bfloat16 --port 8000 --api-key dummy
```

**GPU Check:**
- `nvidia-smi` - Check available VRAM
- RTX 5090 has 32GB, but OS uses ~1-2GB

**Import errors?**
- **Both terminals** need activation: `source vtool_agent_env/bin/activate`
- Check Python version: `python --version` (should be 3.10.18)
- Verify in correct directory: `pwd` (should be /home/eddie/repos/VTool-R1)

**PDF processing fails?**
- Install poppler: `sudo apt-get install poppler-utils`

**Connection refused to vLLM?**
- Ensure vLLM server is running in Terminal 1
- Check: `curl http://localhost:8000/v1/models`

## Questions?

Check the detailed setup guide or the package README for more information.

---

**Built following your plan**: Phase 0.2 (study scripts) → Phase 1 (extract agent) → Phase 2 (ingestion) → Phase 3 (local backend)

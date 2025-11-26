# Two-Terminal Setup Guide

## Visual Overview

```
┌─────────────────────────────────────────────────────────────────┐
│ TERMINAL 1: vLLM Model Server                                  │
│─────────────────────────────────────────────────────────────────│
│                                                                 │
│  $ cd /home/eddie/repos/VTool-R1                               │
│  $ source vtool_agent_env/bin/activate                         │
│                                                                 │
│  (vtool_agent_env) $ vllm serve \                              │
│      Qwen/Qwen2.5-VL-7B-Instruct \                             │
│      --dtype bfloat16 \                                        │
│      --port 8000 \                                             │
│      --api-key dummy                                           │
│                                                                 │
│  [Server logs appear here...]                                  │
│  INFO: Started server on http://localhost:8000                 │
│                                                                 │
│  ⚡ KEEP THIS RUNNING ⚡                                         │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘


┌─────────────────────────────────────────────────────────────────┐
│ TERMINAL 2: Run Your Code                                      │
│─────────────────────────────────────────────────────────────────│
│                                                                 │
│  $ cd /home/eddie/repos/VTool-R1                               │
│  $ source vtool_agent_env/bin/activate                         │
│                                                                 │
│  (vtool_agent_env) $ python example_vtool_agent.py --test     │
│                                                                 │
│  [Your code runs here, calls the server in Terminal 1]        │
│                                                                 │
└─────────────────────────────────────────────────────────────────┘
```

## Key Points

1. **Same Environment**: Both terminals use `vtool_agent_env/`
2. **Terminal 1**: Runs the vLLM server (model inference)
3. **Terminal 2**: Runs your Python scripts (client code)
4. **Communication**: Terminal 2 sends HTTP requests to Terminal 1

## Step-by-Step Commands

### One-Time Setup (Run Once)

```bash
cd /home/eddie/repos/VTool-R1
source vtool_agent_env/bin/activate

# Install PyTorch 2.9.0 with CUDA 12.9 (for RTX 5090 Blackwell)
uv pip install torch==2.9.0 torchvision --index-url https://download.pytorch.org/whl/cu129

# Install vLLM 0.11.2+ and dependencies
uv pip install "vllm>=0.11.2" "transformers>=4.57.0" "qwen-vl-utils>=0.0.14" "accelerate>=0.30.0"

# Verify
python -c "import vllm; import torch; print(f'vLLM: {vllm.__version__}, PyTorch: {torch.__version__}, CUDA: {torch.version.cuda}')"
```

**Important**: These versions are specifically for RTX 5090 (Blackwell architecture).

### Every Time You Use It

**Terminal 1** (Start this first):
```bash
cd /home/eddie/repos/VTool-R1
source vtool_agent_env/bin/activate
vllm serve Qwen/Qwen2.5-VL-7B-Instruct --dtype bfloat16 --port 8000 --api-key dummy
```

**Terminal 2** (While Terminal 1 is running):
```bash
cd /home/eddie/repos/VTool-R1
source vtool_agent_env/bin/activate
python example_vtool_agent.py --test
```

## How They Communicate

```
┌─────────────┐                                    ┌─────────────┐
│ Terminal 2  │  HTTP POST /v1/chat/completions   │ Terminal 1  │
│             │─────────────────────────────────▶ │             │
│ Your Code   │                                    │ vLLM Server │
│             │◀───────────────────────────────── │             │
│             │  JSON response with model output   │             │
└─────────────┘                                    └─────────────┘
     │                                                    │
     │                                                    │
     └──────────────── Same UV Environment ──────────────┘
                    vtool_agent_env/
```

## Common Mistakes to Avoid

❌ **Wrong**: Starting Terminal 2 before Terminal 1
- The client code needs the server to be running first

❌ **Wrong**: Forgetting to activate environment in one terminal
- Both terminals need `source vtool_agent_env/bin/activate`

❌ **Wrong**: Using different directories
- Both should be in `/home/eddie/repos/VTool-R1`

✅ **Correct**: Start vLLM server (Terminal 1), then run code (Terminal 2)

## Quick Verification

To verify everything is working:

**In Terminal 1** (should see):
```
INFO: Started server on http://localhost:8000
INFO: Application startup complete.
```

**In Terminal 2** (test connection):
```bash
curl http://localhost:8000/v1/models
```

Should return JSON with model information.

## Stopping Everything

**To stop the vLLM server** (in Terminal 1):
- Press `Ctrl+C`

**To deactivate environment** (in either terminal):
```bash
deactivate  # or just close the terminal
```

## Alternative: Background Server

If you prefer, you can run the vLLM server in the background:

```bash
cd /home/eddie/repos/VTool-R1
source vtool_agent_env/bin/activate

# Start in background
nohup vllm serve Qwen/Qwen2.5-VL-7B-Instruct \
    --dtype bfloat16 \
    --port 8000 \
    --api-key dummy > vllm_server.log 2>&1 &

# Check if it's running
curl http://localhost:8000/v1/models

# View logs
tail -f vllm_server.log

# Stop it later
pkill -f "vllm serve"
```

But the two-terminal approach is recommended for easier debugging!

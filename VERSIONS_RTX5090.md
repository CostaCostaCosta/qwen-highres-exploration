# Version Requirements for RTX 5090 (Blackwell)

## Critical Version Info

Your RTX 5090 uses the **Blackwell architecture** which requires:

- **PyTorch**: 2.9.0 (not earlier versions)
- **CUDA**: 12.9 (not 12.4 or earlier)
- **vLLM**: 0.11.2 or higher
- **Transformers**: 4.57.0 or higher

## Why These Specific Versions?

The RTX 5090 is based on NVIDIA's Blackwell architecture (SM 10.0), which requires:

1. **CUDA 12.9**: Blackwell support was added in CUDA 12.9
2. **PyTorch 2.9.0**: First PyTorch release with Blackwell support
3. **vLLM 0.11.2**: First vLLM version compatible with PyTorch 2.9.0 + Blackwell

Using older versions (like PyTorch 2.5.1 + CUDA 12.4) will fail or cause performance issues.

## Installation Command

```bash
cd /home/eddie/repos/VTool-R1
source vtool_agent_env/bin/activate

# PyTorch 2.9.0 with CUDA 12.9
uv pip install torch==2.9.0 torchvision --index-url https://download.pytorch.org/whl/cu129

# vLLM 0.11.2+ with compatible dependencies
uv pip install "vllm>=0.11.2" "transformers>=4.57.0" "qwen-vl-utils>=0.0.14" "accelerate>=0.30.0"
```

## Verification

After installation, verify you have the correct versions:

```bash
python -c "import torch; import vllm; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.version.cuda}'); print(f'vLLM: {vllm.__version__}'); print(f'CUDA Available: {torch.cuda.is_available()}'); print(f'GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else \"N/A\"}')"
```

Expected output:
```
PyTorch: 2.9.0
CUDA: 12.9
vLLM: 0.11.2 (or higher)
CUDA Available: True
GPU: NVIDIA GeForce RTX 5090
```

## Dependency Summary

| Package | Version | Why |
|---------|---------|-----|
| torch | 2.9.0 | Blackwell support |
| CUDA | 12.9 | Blackwell compute capability |
| vllm | ≥0.11.2 | PyTorch 2.9.0 compatibility |
| transformers | ≥4.57.0 | Qwen VL model support |
| qwen-vl-utils | ≥0.0.14 | Qwen VL utilities |
| accelerate | ≥0.30.0 | Model loading optimization |
| torchvision | latest cu129 | Image processing |

## Common Issues

### Wrong PyTorch/CUDA Version

**Symptom**: `RuntimeError: CUDA error: no kernel image is available for execution on the device`

**Cause**: Using PyTorch compiled for older CUDA version (e.g., CUDA 12.4)

**Fix**:
```bash
uv pip uninstall torch torchvision
uv pip install torch==2.9.0 torchvision --index-url https://download.pytorch.org/whl/cu129
```

### vLLM Incompatibility

**Symptom**: `ImportError` or version conflicts when importing vllm

**Cause**: Old vLLM version (< 0.11.2) incompatible with PyTorch 2.9.0

**Fix**:
```bash
uv pip install --upgrade "vllm>=0.11.2"
```

### Missing Dependencies

**Symptom**: Model fails to load or crashes during inference

**Cause**: Missing or incompatible transformer versions

**Fix**:
```bash
uv pip install "transformers>=4.57.0" "qwen-vl-utils>=0.0.14" "accelerate>=0.30.0"
```

## Reference Configuration

This configuration is verified to work with RTX 5090 and is copied from your working `qwen-token-benchmark` project:

```toml
[project]
dependencies = [
    "torch==2.9.0",
    "torchvision",
    "vllm>=0.11.2",
    "transformers>=4.57.0",
    "qwen-vl-utils==0.0.14",
    "accelerate>=0.30.0",
]

[[tool.uv.index]]
name = "pytorch-cuda"
url = "https://download.pytorch.org/whl/cu129"
explicit = true

[tool.uv.sources]
torch = { index = "pytorch-cuda" }
torchvision = { index = "pytorch-cuda" }
```

## Performance Tips for RTX 5090

1. **Memory**: RTX 5090 has 32GB VRAM, you can use larger models:
   ```bash
   vllm serve Qwen/Qwen2.5-VL-32B-Instruct --dtype bfloat16 --port 8000
   ```

2. **Batch Size**: Increase for better throughput:
   ```bash
   vllm serve ... --max-model-len 4096 --max-num-seqs 16
   ```

3. **Quantization**: If needed, use FP8 for even larger models:
   ```bash
   vllm serve Qwen/Qwen3-VL-72B-Instruct-FP8 --dtype fp8 --port 8000
   ```

## Updates Made to Documentation

All documentation files have been updated with the correct versions:

- ✅ `QUICKSTART.md` - Updated installation commands
- ✅ `VTOOL_AGENT_SETUP_GUIDE.md` - Updated setup instructions
- ✅ `TWO_TERMINAL_SETUP.md` - Updated one-time setup
- ✅ All troubleshooting sections updated

## Further Reading

- [PyTorch 2.9 Release Notes](https://github.com/pytorch/pytorch/releases/tag/v2.9.0)
- [vLLM 0.11.2 Release Notes](https://github.com/vllm-project/vllm/releases/tag/v0.11.2)
- [NVIDIA Blackwell Architecture](https://www.nvidia.com/en-us/data-center/technologies/blackwell-architecture/)

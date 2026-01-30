# TurboDiffusion - AMD ROCm on Linux Setup Guide

This guide explains how to build and run TurboDiffusion on Linux with AMD GPUs using ROCm.

> **Note:** This guide assumes you are running in a containerized environment (Docker/Podman) with ROCm, PyTorch, and GPU drivers already configured.

## Supported Hardware

- **RDNA3/RDNA3.5 GPUs**: RX 7900 XTX, RX 7900 XT, RX 7800 XT, RX 7700 XT, RX 7600, Radeon 780M (gfx1100, gfx1101, gfx1102)
- **CDNA GPUs**: MI100, MI200 series, MI300 series (gfx908, gfx90a, gfx940, gfx941, gfx942)

## Prerequisites

Your container should have:
- ROCm 6.0+ with PyTorch (ROCm version)
- hipcc compiler available in PATH
- rocWMMA headers (typically at `/opt/rocm/include/rocwmma`)

Verify your setup:
```bash
python -c "import torch; print(f'PyTorch: {torch.__version__}, HIP: {torch.version.hip}')"
which hipcc
ls /opt/rocm/include/rocwmma/
```

## Installation

### 1. Set Environment Variables

```bash
export ROCM_PATH=/opt/rocm
export ROCM_HOME=$ROCM_PATH
export FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
export PYTHONPATH=turbodiffusion:$PYTHONPATH
```

### 2. Build and Install TurboDiffusion

```bash
cd /path/to/TurboDiffusion

# Install build dependencies (if not already present)
pip install ninja pybind11

# Build and install
pip install --no-build-isolation -e .
```

### 3. Install SpargeAttn (Optional, for sparse attention)

```bash
git clone https://github.com/thu-ml/SpargeAttn.git
cd SpargeAttn
pip install --no-build-isolation -v .
```

## Running Inference

### Text-to-Video with Wan2.1

```bash
python turbodiffusion/inference/wan2.1_t2v_infer.py \
    --model Wan2.1-1.3B \
    --dit_path checkpoints/TurboWan2.1-T2V-1.3B-480P-quant.pth \
    --resolution 480p \
    --prompt "A stylish woman walks down a Tokyo street filled with warm glowing neon and animated city signage." \
    --num_samples 1 \
    --num_steps 4 \
    --quant_linear \
    --attention_type sagesla \
    --sla_topk 0.1
```

### Available Attention Types

- `sdpa` - PyTorch Scaled Dot Product Attention
- `sagesla` - SageAttention with Sparse Linear Attention (requires SpargeAttn)

## Environment Variable Summary

| Variable | Value | Description |
|----------|-------|-------------|
| `ROCM_PATH` | `/opt/rocm` | ROCm installation path |
| `ROCM_HOME` | `/opt/rocm` | ROCm home directory |
| `FLASH_ATTENTION_TRITON_AMD_ENABLE` | `TRUE` | Enable Triton Flash Attention on AMD |
| `TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL` | `1` | Enable experimental aotriton kernels |
| `PYTHONPATH` | `turbodiffusion` | Include turbodiffusion module |

## Known Issues

1. **First run is slow** - Triton and MIOpen kernels are compiled on first use and cached. Subsequent runs will be faster.

2. **No FP8 support on RDNA3** - RDNA3 GPUs don't support FP8, so FP16/BF16 kernels are used.

3. **"flash_attn is not installed" warning** - This is expected. Triton-based attention is used instead when `FLASH_ATTENTION_TRITON_AMD_ENABLE=TRUE` is set.

## Troubleshooting

### "rocwmma/rocwmma.hpp: No such file or directory"

rocWMMA headers not found. Either:
1. Verify rocWMMA is installed: `ls /opt/rocm/include/rocwmma/`
2. Or clone rocWMMA into the repo:
   ```bash
   git clone https://github.com/ROCm/rocm-libraries.git rocwmma_lib
   ```

### Build errors with hipcc

Ensure compiler is set correctly:
```bash
export CC=/opt/rocm/llvm/bin/clang
export CXX=/opt/rocm/llvm/bin/clang++
```

### Out of memory during compilation

Reduce parallel jobs:
```bash
MAX_JOBS=2 pip install --no-build-isolation -e .
```

## Performance Tips

1. **Use HIP_VISIBLE_DEVICES** to select specific GPUs:
   ```bash
   export HIP_VISIBLE_DEVICES=0
   ```

2. **Pre-compile kernels** by running a small inference first to warm up the cache.

3. **Monitor GPU** with `rocm-smi` or `rocm-smi --showuse`.

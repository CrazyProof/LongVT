# LongVT RL Environment Report

## Verified Environment

```text
Environment: /data/caojingqi/miniconda3/envs/longvt-rl
Python:      3.10.22
PyTorch:     2.6.0+cu124
Torchvision: 0.21.0
Transformers: 4.51.1
SGLang:      0.4.6.post5
SGL-kernel:  0.1.4
FlashInfer:  0.2.2.post1+cu124torch2.6
FlashAttention: 2.7.4.post1
Ray:         2.47.1
Hydra:       1.3.2
FastMCP:     2.11.0
Pydantic:    2.11.7
```

The environment was checked with eight visible RTX 4090 GPUs. PyTorch,
SGLang, FlashInfer, FlashAttention, the repository's `verl`, Hydra, Ray,
FastMCP, and the LongVT MCP server all import successfully. `pip check`
reports no broken requirements.

## Verified Data And Runtime

```text
RL train: 1,668 samples
RL val:     114 samples
RFT:     15,354 samples
Missing media: 0
SFT model tensors: loadable
SGLang rollout: available
MCP crop tool: successfully decoded a video and returned image content
```

The final preflight result is:

```text
RL_DATA_OK
RL_RUNTIME_OK
```

## Important Version Constraints

- Keep PyTorch at 2.6.0 and use the CUDA 12.4 wheels. Do not let a transitive
  dependency upgrade PyTorch.
- `compressed-tensors` must be 0.9.2. Newer releases import
  `transformers.masking_utils`, which does not exist in Transformers 4.51.1.
- Keep the MCP stack on Pydantic 2.11.7, MCP 1.12.1, and FastMCP 2.11.0.
- `xgrammar==0.1.16` from `requirements_reproduce.txt` is not available for
  Python 3.10 in the current package index. SGLang 0.4.6.post5 requires
  xgrammar 0.1.19, so that version is used.
- The verified FlashInfer and FlashAttention wheels are retained under
  `/data/caojingqi/longvt-rl-wheels`.

## Preflight

```bash
export ROLLOUT_NAME=sglang
export FLASHINFER_WORKSPACE_DIR=/data/caojingqi/.cache/flashinfer
export LONGVT_VIDEO_DIR=/data/caojingqi/LongVT/media

/data/caojingqi/miniconda3/envs/longvt-rl/bin/python \
  scripts/rl/preflight.py
```

## GRPO Smoke Status

The smoke reaches model loading, MCP discovery, and the first rollout stage.
On 24 GB RTX 4090 GPUs it is currently blocked by hybrid-engine memory
pressure during the FSDP-to-SGLang weight synchronization. The exact tested
configurations and next options are documented in
[SMOKE_STATUS.md](SMOKE_STATUS.md).

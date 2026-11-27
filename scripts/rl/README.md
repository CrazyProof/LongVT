# LongVT RL And RFT

The official training order is:

```text
cold-start SFT -> agentic GRPO RL -> self-trace RFT
```

The verified local SGLang environment and its version constraints are
documented in [ENVIRONMENT_REPORT.md](ENVIRONMENT_REPORT.md).

## Verified local data

```text
RL train: 1,668 samples
RL val:     114 samples
RFT:     15,354 samples
```

All referenced videos are present under `/data/caojingqi/LongVT/media`.

## Local tool configuration

Use:

```text
examples/video_tools/config/local/mcp_tool_config.yaml
```

The MCP server resolves relative video basenames using `LONGVT_VIDEO_DIR`.
Set it before starting RL:

```bash
export LONGVT_VIDEO_DIR=/data/caojingqi/LongVT/media
export LONGVT_MCP_MAX_FRAMES=64
```

## Preflight

```bash
export ROLLOUT_NAME=sglang
/data/caojingqi/miniconda3/envs/longvt-rl/bin/python \
  scripts/rl/preflight.py
```

`ROLLOUT_NAME` selects the required rollout backend (`sglang` by default, or
`vllm`). The preflight requires only that backend, while still reporting both
packages.

The full official GRPO script targets 8 nodes x 8 GPUs. A local single-node
smoke should be prepared only after the full SFT evaluation and comparison
baselines are complete.

The conservative smoke launcher is:

```bash
LLM_AS_A_JUDGE_BASE=http://<judge-host>:<port>/v1 \
  bash examples/video_tools/local/longvt_7b_rl_smoke.sh
```

It defaults to two optimizer steps, two rollouts per prompt, an 8K prompt cap,
a 2K response cap, and at most two assistant/tool turns. It uses vLLM rollout
by default. Set `ROLLOUT_NAME=sglang` when using the dedicated official
SGLang environment created below. The current conservative profile uses six
24 GB GPUs, `ROLLOUT_TP=2`, a batch size of six, 32 global video frames, and 32
cropped frames. It reaches the first rollout, but the 24 GB hybrid-engine
configuration still runs out of memory during FSDP-to-SGLang weight sync.
See [SMOKE_STATUS.md](SMOKE_STATUS.md) for the verified boundary and remaining
options.

## Dedicated environment

Do not modify the `longvt` conda environment while it is serving evaluation.
Create the official RL environment separately:

```bash
bash scripts/rl/create_env.sh --dry-run
bash scripts/rl/create_env.sh
```

The script refuses to overwrite an existing environment and uses the official
Torch 2.6 / SGLang 0.4.6.post5 / FlashAttention 2.7.4 stack with Megatron
disabled for the first single-node smoke.

## RFT smoke

After GRPO completes, update `model_config.load_from_pretrained_path` in
`examples/rft/local/longvt_7b_rft_smoke.yaml` to the final RL checkpoint and
run:

```bash
scripts/sft/run_sft.sh examples/rft/local/longvt_7b_rft_smoke.yaml 4
```

This 8K/64-frame, ten-step configuration validates the 15.4K self-trace data
stream on 24 GB GPUs. Full paper RFT still requires the 51.2K/512-frame
configuration and substantially more GPU memory.

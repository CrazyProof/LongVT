# LongVT GRPO Smoke Status

## Verified Before Model Rollout

```text
RL data and validation data load: PASS
LongVT MCP crop tool: PASS
DeepSeek reward judge: PASS
Relative video-path resolution: PASS
32-frame video cap: PASS
Qwen2.5-VL model load: PASS
SGLang tool discovery: PASS
FSDP actor initialization: PASS
```

A real reward call returned:

```text
acc_score=1.0
format_reward_score=1.0
score=2.0
```

## Current Blocker

The first smoke rollout is blocked by GPU memory on 24 GB RTX 4090 cards.
Several configurations reached `Training Progress 0/2` before failing:

- Four GPUs, TP=1: SGLang tries to load a full 7B rollout model on one card.
- Four GPUs, TP=2: SGLang and the actor overlap during rollout wake-up.
- Six GPUs, TP=2, actor offload enabled: closest result; weight synchronization
  still needs about 260 MB more memory than is available.
- Six GPUs, TP=2, actor offload disabled: SGLang initialization runs out first.
- Lowering the SGLang memory fraction enough to free the 260 MB makes SGLang
  fail its minimum KV-pool check.

This is a hybrid-engine memory limit, not a data, reward, MCP, or model-loading
failure.

## Practical Next Options

1. Use GPUs with at least 48 GB each.
2. Run a separate rollout server on different GPUs so actor and SGLang models
   do not overlap.
3. Adopt a memory-efficient external update path that streams FSDP parameters
   in smaller buckets instead of materializing the complete state dict.
4. Validate the vLLM rollout path in an isolated environment; it uses a
   different hybrid sleeping/update implementation.

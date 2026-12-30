# NemoChonk-Flash-422B K=5 Adapter (Round 3, 6M)

Plug-in BF16 MoE healing adapter (`293 MB`, `+193.5 MiB` VRAM/rank at TP=2) for running `Mia-AiLab/NemoChonk-Flash-422B-A24B-Preview-FITQ2-3.5bpw` at **`K=5` trunk routing** (half of default `K=10`; the MTP speculative drafter stays at `K=10`) with **zero modification to base weights**.

Trained via 6.0M-token pure top-128 Lumped-Tail KL self-distillation from the uncut `K=10` teacher (`val_kl` dropped `0.05609 -> 0.03262`, `-41.8%`, `95.94%` top-1 agreement; `9,216 / 9,216` live SiLU neurons).

- **Weights (Hugging Face):** https://huggingface.co/azampatti/NemoChonk-Flash-422B-K5-Adapter
- **Patch & Guide (GitHub):** https://github.com/azampatti/NemoChonk-Flash-422B-K5-Adapter

## Adapter Spec

- **File:** `adapter.safetensors` (`293 MB`, 252 BF16 tensors across all 36 MoE layers, hosted on Hugging Face)
- **SHA-256:** `bf08669eef9afe2fa24c699b7cf8ff852e1f7eb686dceb6bd8b5958d78d6fad1`
- **Metadata:** `format=nemochonk_k5_adapter_v2`, `dtype=bfloat16`, `k_trunk=5`, `r_se=256`, `r_lat=96`, `se_act=silu`
- **Per MoE layer:** SiLU shared-expert residual MLP (`r_se=256`, TP-sharded `128`/rank at TP=2), low-rank latent residual (`r_lat=96`), and per-layer routed-branch RMSNorm scale.

## Results (Dual-Spark GB10 TP=2, 70-Task NeoBenchmark)

| Build | Score | Speed (Gen / Wall @ N=2) | Total Tokens | Wall Time |
|---|---:|---:|---:|---:|
| `K=10` Baseline | 81.0% | 32.7 / 63.8 tok/s | 409,483 | 1h 47m |
| Raw `K=5` (no adapter) | 77.9% | 41.4 / 81.1 tok/s | 482,112 | 1h 39m |
| **`K=5` + Adapter (R3-6M)** | **82.4%** | **40.7 / 79.7 tok/s (+24.5%)** | **426,279 (−11.6% vs Raw K=5)** | **1h 29m** |

*Note: Single-trial NeoBenchmark score deltas are within bootstrap noise (`p=0.824` vs `K=10`, `9W / 11L / 50T`), confirming quality parity with `+24.5%` decode throughput and `-11.6%` token bloat vs unhealed `K=5`.*

## Patch & Build `NemoChonk-Engine`

```bash
# 1. Clone upstream NemoChonk-Engine (tested on commit 8300e53)
git clone https://github.com/MiaAI-Lab/NemoChonk-Engine.git
cd NemoChonk-Engine

# 2. Download the patch (from this repo or HF) and adapter (from HF)
curl -L -o nemochonk-engine-k5-adapter.patch https://raw.githubusercontent.com/azampatti/NemoChonk-Flash-422B-K5-Adapter/main/nemochonk-engine-k5-adapter.patch
hf download azampatti/NemoChonk-Flash-422B-K5-Adapter adapter.safetensors --local-dir ./k5_adapter
# Or with curl:
# mkdir -p k5_adapter
# curl -L -o k5_adapter/adapter.safetensors https://huggingface.co/azampatti/NemoChonk-Flash-422B-K5-Adapter/resolve/main/adapter.safetensors

# 3. Verify patch & apply cleanly
git apply --check nemochonk-engine-k5-adapter.patch
git apply nemochonk-engine-k5-adapter.patch

# 4. Build (pick target as needed: default fatbin, TARGET=spark, or TARGET=pro6000)
make -j$(nproc) TARGET=spark
# Optional numerical parity & unit suite:
make test
```

What the patch adds (10 files, `+371 / -75` lines):
- `NC_TRUNK_TOP_K` and `NC_ROUTED_SCALE` overrides (MTP drafter remains at base `k_mtp=10`).
- `--adapter` / `NC_ADAPTER_PATH` safetensors loader with `act=silu` (and backwards-compatible `clamped_relu2`) dispatch.
- Environment forwarding in `scripts/tp4_cluster.sh` and decode `fuse_shared_a8` safety gating when an adapter is enabled.

## How to Run

### Option A — Cluster Docker Launcher (`start-flash-fitq-tp2.sh` / `start-flash-tp4.sh`)

Stage `adapter.safetensors` into `build/` on rank 0 **and** into the worker binary directory (`~/.cache/nemochonk-flash-tp4/bin/` by default, or `~/${WORKER_BIN_SUBDIR}/`) on every worker node:

```bash
# Rank 0 (local)
cp -f k5_adapter/adapter.safetensors build/adapter.safetensors
chmod 644 build/adapter.safetensors

# Each worker node (default WORKER_BIN_SUBDIR=.cache/nemochonk-flash-tp4/bin)
ssh <user>@<worker-host> "mkdir -p ~/.cache/nemochonk-flash-tp4/bin"
scp k5_adapter/adapter.safetensors <user>@<worker-host>:~/.cache/nemochonk-flash-tp4/bin/adapter.safetensors

# Launch at K=5 with adapter
NC_TRUNK_TOP_K=5 NC_ADAPTER_PATH=/opt/nemochonk/bin/adapter.safetensors ./start-flash-fitq-tp2.sh
```

### Option B — Direct `nemochonk_engine` Binary (Bare-Metal)

```bash
NC_TRUNK_TOP_K=5 ./build/nemochonk_engine ... --adapter /path/to/adapter.safetensors
# or set NC_ADAPTER_PATH=/path/to/adapter.safetensors
```

## Verify Adapter Loaded

Check startup logs on **every** rank for both lines:

```text
[loader] ... moe=(..., k_trunk=5, k_mtp=10, scale_trunk=3.1600, scale_mtp=3.1600) ...
[loader] Rank X/2 loaded K=5 adapter /opt/nemochonk/bin/adapter.safetensors: 36 MoE layers (r_se=256, r_se_local=128, r_lat=96, act=silu, +193.5 MiB GPU)
```

## Reverting to `K=10`

Unset `NC_TRUNK_TOP_K` and `NC_ADAPTER_PATH` (and optionally delete the staged `adapter.safetensors`) and restart the server. Base checkpoint weights are never modified.

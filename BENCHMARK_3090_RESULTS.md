# RTX 3090 Real-Hardware Benchmark Results (`v0.8.1-exp` vs Official `v0.7.3`)

These are my actual benchmark runs on a single **RTX 3090 24 GB (`sm_86`)** running Windows, testing **Official Meta INT4 (`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`)** vs **Unsloth (`Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`)** and comparing **Official [ApatheticMioz/glimmer-turbo-win](https://github.com/ApatheticMioz/glimmer-turbo-win) `v0.7.3` (`cu131 sm_86`)** against this experimental fork (**`v0.8.0-exp` → `v0.8.1-exp`**, `cu128 sm_86`).

- **Protocol:** Strictly 1 GPU owner at a time (`Mode 1m`: `-c 1048576 -np 8 -kvu`, global `q4_1/q4_1`, SWA `q8_0/q8_0`, DFlash-2 enabled, Meta recommended sampling `temp=1.0`, `top_p=0.95`, `top_k=64`, `min_p=0.0`).
- **Tools used:** `bench/fast_roi_bench.py`, `bench/serve_bench.py`, and `bench/eval_suite.py` (all shipped in this repo).

---

## Bottom-Line Verdicts

1. **Model Quant: Official Meta INT4 (`Q4_K`) sweeps all 3 axes (Speed + VRAM + Quality).**
   - **`+756 MiB` more free VRAM**, **`+28.5%` to `+54.0%` faster** across prefill/decode/swarm, and **`50/50 (100.0%)`** on GSM8K + HumanEval vs `49/50 (98.0%)` on Unsloth (`UD-Q4_K_XL`).
2. **Engine: `v0.8.1-exp` fixes every `v0.8.0-exp` bug out-of-the-box and delivers major long-context decode gains on both quants.**
   - **Meta INT4:** **`+23.3%` decode at 131K (`153.85 → 189.75 t/s`)**, **`+16.4%` decode at 524K (`81.70 → 95.06 t/s`, `recalled=True`)**, `+1.1%` faster 524K prefill, and **`-8 MiB` lower VRAM** than Official `v0.7.3`.
   - **Unsloth `UD-Q4_K_XL`:** **`+62.8%` decode at 131K (`85.02 → 138.40 t/s`)** with draft acceptance nearly doubling (`15.3% → 29.3%`).

---

## 1. Model Quant Shootout: Official Meta INT4 (`Q4_K`) vs Unsloth (`UD-Q4_K_XL`)

### Speed & VRAM (`v0.7.3`, `1m` mode)

| Metric | Meta INT4 (`Q4_K`) | Unsloth (`UD-Q4_K_XL`) | Winner |
|---|---:|---:|---|
| Peak VRAM / min free | `22,696 / 1,631 MiB` | `23,452 / 875 MiB` | **INT4 (`+756 MiB` free)** |
| Short cold decode (`512 / 96`) | `806.53 t/s` | `627.56 t/s` | **INT4 (`+28.5%`)** |
| `32K` cold prefill | `2,489.5 t/s` | `1,616.7 t/s` | **INT4 (`+54.0%`)** |
| `32K` cold decode | `97.45 t/s` | `74.24 t/s` | **INT4 (`+31.3%`)** |
| Swarm (`N=8`, `16K`) prompt | `1,953.3 t/s` | `1,348.9 t/s` | **INT4 (`+44.8%`)** |

### Coding & Math Quality (`v0.8.1-exp`, `eval_suite.py --limit 25 --reasoning-effort low --max-tokens 4096`)

| Dataset | Meta INT4 (`Q4_K`) | Unsloth (`UD-Q4_K_XL`) |
|---|---:|---:|
| **GSM8K (`n=25`)** | **`25/25 (100.0%)`** (`0` trunc, `0` err) | `24/25 (96.0%)` (`0` trunc, `0` err) |
| **HumanEval (`n=25`)** | **`25/25 (100.0%)`** (`0` trunc, `0` err) | `25/25 (100.0%)` (`0` trunc, `0` err) |
| **Combined (`n=50`)** | **`50/50 (100.0%)`** | `49/50 (98.0%)` |

Meta's official INT4 checkpoint is natively calibrated for uniform 4-bit blocks, so it repacks cleanly into `Q4_U` (unlocking `u4_mul_mat_s8` + W8A8 prefill and `+756 MiB` extra VRAM) while scoring `50/50` on GSM8K + HumanEval.

---

## 2. Meta INT4 (`Q4_K`): Official `v0.7.3` vs `v0.8.0-exp` vs `v0.8.1-exp` (`1m` mode)

| Metric | Official `v0.7.3` | `v0.8.0-exp` (`TRIM=0`*) | **`v0.8.1-exp` (default)** | `v0.8.1-exp` vs `v0.7.3` |
|---|---:|---:|---:|---:|
| `131K` (`129.5K`) cold prefill | `1,849.5 t/s` (`70.0s`) | `1,793.6 t/s` (`-3.0%`) | **`69.3s`** | **faster (`-0.7s`)** |
| **`131K` server decode (`128` tok)** | `153.85 t/s` | `167.03 t/s` (`+8.6%`) | **`189.75 t/s`** | **`+23.3%`** |
| `131K` post-run VRAM / free | `22,664 / 1,663 MiB` | `22,708 / 1,619 MiB` | **`22,656 / 1,671 MiB`** | **`-8 MiB`** |
| `524K` (`524.8K`) needle recall | `recalled=True` | `recalled=True` | **`recalled=True`** | **PASS** |
| `524K` cold prefill | `925.50 t/s` (`567.1s`) | `918.31 t/s` (`571.5s`) | **`935.25 t/s` (`561.1s`)** | **`+1.1%` (`-6.0s`)** |
| **`524K` server decode (`64` tok)** | `81.70 t/s` (`20.3%`, len `3.94`) | `101.31 t/s` (`26.7%`, len `4.85`) | **`95.06 t/s` (`23.3%`, len `4.50`)** | **`+16.4%`** |
| `524K` post-run VRAM / free | `22,680 / 1,647 MiB` | `22,686 / 1,641 MiB` | **`22,672 / 1,655 MiB`** | **`-8 MiB`** |

*\*Note on `v0.8.0-exp`: our first experiment (`v0.8.0-exp`) crashed on default settings (`GLIMMER_W8A8_TRIM_ON_DECODE=1` called `cudaStreamSynchronize`/`cudaFree` during CUDA Graph stream capture) and regressed short/32K prefill & 2K decode due to `MIN_M=128`, `LT=1`, `FUSE_MULTI=1`, `MAX_M_SLICE=1024`, and short-context `16 → 32` tree expansion. **`v0.8.1-exp` fixed the CUDA Graph capture crash and restored all fast prefill/2K defaults out-of-the-box**, eliminating those regressions while keeping the long-context decode breakthrough.*

---

## 3. Unsloth `UD-Q4_K_XL`: Official `v0.7.3` vs `v0.8.1-exp` (`1m` mode)

| Metric | Unsloth `v0.7.3` | Unsloth `v0.8.1-exp` | Delta |
|---|---:|---:|---:|
| Peak VRAM / min free (`quick`) | `23,452 / 875 MiB` | `23,452 / 875 MiB` | `0 MiB` |
| Short cold prefill (`512` tok)* | `1,197.3 t/s` | `853.70 t/s` | `-28.7%` |
| Short cold decode (`512 / 96`) | `627.56 t/s` | **`645.83 t/s`** | **`+2.9%`** |
| `32K` cold prefill | `1,616.7 t/s` | `1,623.7 t/s` | `+0.4%` |
| `32K` cold decode | `74.24 t/s` | `74.74 t/s` | `+0.7%` |
| Code-edit cold prefill | `1,633.8 t/s` | `1,636.7 t/s` | `+0.2%` |
| Code-edit decode† | `288.73 t/s` | `242.15 t/s` | `-16.1%` |
| `N=1 / 2 / 4 / 8` (`2K`) decode | `42.23 / 51.60 / 54.30 / 45.16` | `42.43 / 51.27 / 53.55 / 44.84` | `~flat` |
| Swarm (`N=8`, `16K`) prompt / decode | `1,348.9 / 27.12` | `1,350.5 / 27.15` | `+0.1%` |
| `131K` (`129.5K`) cold prefill | `1,310.6 t/s` | `1,318.9 t/s` | `+0.6%` |
| **`131K` server decode (`128` tok)** | `85.02 t/s` (`88/577`, `15.3%`) | **`138.40 t/s` (`103/352`, `29.3%`)** | **`+62.8%`** |
| `131K` post-run VRAM / free | `23,416 / 911 MiB` | `23,456 / 871 MiB` | `+40 MiB` |

*(524K was skipped on Unsloth due to tight `~871 MiB` free VRAM headroom.)*

- *\*First-request 512-tok cold prefill includes one-time CUDA 12.8 module init on the very first request; the subsequent ~640-tok `code-edit` cold prefill was `+0.2%` (`1,633.8 → 1,636.7 t/s`).*
- *†If your workload is heavy repetitive code editing on Unsloth, set `GLIMMER_TREE_ECHO=0` so `SuffixDrafterV5` owns 32-token cursor lock-on exclusively.*

---

## Summary of What Worked Best on RTX 3090

- **Recommended model:** **Official Meta INT4 (`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`)** — faster, `+756 MiB` more free VRAM, and `50/50 (100%)` on GSM8K + HumanEval.
- **Recommended engine config (`v0.8.1-exp` defaults):**
  - `GLIMMER_ZE_CALIBRATED=1`, `GLIMMER_TREE_ECHO=1`, `GLIMMER_SPEC_ADAPTIVE_CTX=1` (`>= 131K` grow), `GLIMMER_SPEC_RECYCLE=1`, `GLIMMER_SPEC_LATTICE_REUSE=1`, `GLIMMER_DFLASH_SMART_PRUNE=1`, `GLIMMER_SPARGE_PV=1`
  - `GLIMMER_PREFILL_W8A8_MIN_M=768`, `GLIMMER_W8A8_LT=0`, `GLIMMER_W8A8_FUSE_MULTI=0`, `GLIMMER_W8A8_MAX_M_SLICE=0`, `GLIMMER_W8A8_TRIM_ON_DECODE=0`
- **Pre-release download:** [v0.8.1-exp-sm86](https://github.com/Systemcr/glimmer-turbo-win/releases/tag/v0.8.1-exp-sm86) (`sm_86` only, portable AVX2 with `0` AVX-512 `zmm` instructions).

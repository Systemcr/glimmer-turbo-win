# Experimental Notes (`v0.8.0-exp` on RTX 3090)

Hey! Just putting this here so it's clear what this fork is and isn't.

I'm still getting the hang of Git and GitHub, and I was really impressed by how fast **[ApatheticMioz/glimmer-turbo-win](https://github.com/ApatheticMioz/glimmer-turbo-win)** runs Muse Glimmer 1.5 30B on a single RTX 3090. I wanted to play around with a few extra speed ideas from recent papers without bothering the official repo, so this public fork is my sandbox for learning and experimenting.

- **Official repo (use this if you want stable):** https://github.com/ApatheticMioz/glimmer-turbo-win
- **This fork (experimental tinkering):** https://github.com/Systemcr/glimmer-turbo-win
- **Target card:** RTX 3090 24 GB (`sm_86`) only. Everything is compiled with `-Arch 86` and portable AVX2 (`0` AVX-512 `zmm` instructions).
- **Nothing in the official `v0.7.3` benchmarks below belongs to Patch #11** — those numbers are from upstream's `README.md`. I haven't run full model-weight benchmarks of `v0.8.0-exp` on my 3090 yet.

---

## What I'm experimenting with (Patch #11)

All of the new changes live in one separate patch — [`patches/glimmer-v080-perf-pack.patch`](patches/glimmer-v080-perf-pack.patch) (`15` files, `+1069 / -69`) — layered cleanly on top of upstream's 10 `v0.7.3` patches. Every tweak has its own env var (on by default in `start.ps1` / `start.sh`, set to `0` to turn back off for clean A/B comparisons):

1. **Tier 1 — Draft tree tweaks (`common/spec-tree.h`, `common/spec-tree.cpp`, `common/speculative.cpp`)**
   - `GLIMMER_ZE_CALIBRATED=1`: keeps the fitted probability model (`r.p`) active during Zero-Entropy (`T > 0`) drafting with gentle depth-scaled `beta`, instead of disabling it like `v0.6.0` accidentally did. Target verification stays lossless.
   - `GLIMMER_TREE_ECHO=1`: keeps local tree echo/suffix matching turned on alongside `SuffixDrafterV5`.
   - Bounded `set_history()` resets (`HIST_TAIL_MAX = 32768`) with incremental tail appends so long-context cold resets stay quick.
   - `GLIMMER_SPEC_ADAPTIVE_CTX=1`: bumps the draft budget from 16 to 32 at shorter contexts (`pos0 < 7680` when `n_max >= 31`) and scales growth past `131K`.

2. **Tier 2 — Token recycling & lattice reuse (`common/spec-recycle.h`, `common/speculative.cpp`)**
   - `GLIMMER_SPEC_RECYCLE=1`: small `4.0 MiB` L3-friendly direct-mapped 2-gram / 3-gram recycler table that observes accepted tokens, helps rescore draft rows when no PMI file is loaded, and can backstop suffix-only drafting.
   - `GLIMMER_SPEC_LATTICE_REUSE=1`: reuses the already-computed DFlash-2 lattice remainder for 1 step when the sampled next token matches at high confidence (`GLIMMER_SPEC_LATTICE_REUSE_MIN_P=0.88`).

3. **Tier 3 — W8A8 prefill, VRAM recovery, smart `ctx_dft` prune & `Q4_U` log (`glimmer-prefill-w8a8.cu`, `llama-hidraft.cpp`, `server-context.cpp`, `llama-model-loader.cpp`)**
   - Turns on already-written W8A8 features by default: `GLIMMER_W8A8_FUSE_MULTI=1`, `GLIMMER_W8A8_LT=1`, and lowers `GLIMMER_PREFILL_W8A8_MIN_M` from `768` to `128`.
   - `GLIMMER_W8A8_MAX_M_SLICE=1024`: sub-tiles the `C_i32` accumulator (cuts the SwiGLU scratch slice from `156.0 MiB` down to `78.0 MiB`) while keeping `fuse_down` enabled and dequantizing weights once per split.
   - `GLIMMER_W8A8_TRIM_ON_DECODE=1`: frees the W8A8 scratch buffer when dropping back to decode (`M < min_m`) to give VRAM back during long-context decode.
   - `GLIMMER_DFLASH_SMART_PRUNE=1`: skips feeding `ctx_dft` chunks that are outside the SWA window on multi-slot batches (`n_active_slots > 1`), or beyond HiDraft's host ring capacity on single-slot runs (`n_active_slots == 1`). Also teaches `llama-hidraft.cpp` to mark a full-ring tail capture as complete.
   - Load-time log line printing `Q4_U fast-path repacked X / Y Q4_K matmul tensors` so it's immediately obvious whether a model (like Meta stock INT4 `Q4_K` vs Unsloth `UD-Q4_K_XL`) is actually hitting the fast `Q4_U` / W8A8 path.

4. **Tier 4 — Lossless `SpargeAttn` lazy `V`-fetch (`smallops-fattn.cuh`, `smallops.cu`)**
   - `GLIMMER_SPARGE_PV=1`: for global `q4_1`/`q4_1` mask-free non-cascade non-tree attention (`n_swa <= 0`, `n_batches >= 256`), scans the sink tile first then walks backwards from most-recent to oldest, only fetching and unpacking `V` when a tile's max score is within `24.0` log2 units ($2^{-24} < \text{FP16 ULP}$) of the running row max.
   - **Zero-spill on `sm_86`:** ships on `W=4` (`251` regs, `0` stack / `0` spill) and `W=8` (`254` regs, `0` stack / `0` spill). I dropped the `W=16` Sparge variant after `ptxas -v` caught a `32`-byte stack spill at `128` regs, so `W=16` stays untouched at `v0.7.3`.

---

## What's already checked vs what I still need to test

**Already checked (before pushing this fork):**
- **CPU math proofs (`proofs/verify_v080_perf_pack.py`):** all 4 passed
  - Proof A (Calibrated ZE exactness): TVD `0.00350` over `60,000` trials; KL(target || draft) dropped `0.2640 -> 0.0250`.
  - Proof B (Token Recycler + lattice reuse): `4.0 MiB` table, 100% 10-token chain recall, tail reuse verified.
  - Proof C (W8A8 `M=1024` sub-tiling): `max_abs_diff = 0.000e+00`, `C_i32` drops `156.0 MiB -> 78.0 MiB` (`-78.0 MiB`).
  - Proof D (`SpargeAttn` lazy `V`-fetch @ `32K`): `509 / 512` (`99.4%`) `V` tiles skipped, planted needle visited, `rel_l2 = 1.120e-05`.
- **Live GPU unit tests** (built temporarily with `86;120a` to sanity-check kernels):
  - `test-smallops --sparge-q4-1` (`n_kv=32768`, planted needle at `16387`, `N=1, 8, 16`): `rel_l2=0.000e+00`, `max_abs=0.000e+00` (`PASS`).
  - `test-q4u-w8a8 --v080` (`M=128, 256, 512, 2048` across single/swiglu/down/qkv with `FUSE_MULTI=1`, `LT=1`, `MAX_M_SLICE=1024`, `TRIM_ON_DECODE=1`): all `16/16` configs `PASS`.
  - `test-smallops` default regression suite (`N=1, 8, 16`): `PASS`.
- **`sm_86` `ptxas -v` spill check:**
  - `smallops_attn_q8blk_maskfree_sparge<4>`: `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads` (`251` regs).
  - `smallops_attn_q8blk_maskfree_sparge<8>`: `0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads` (`254` regs).
- **Pure RTX 3090 release binary audit:**
  - `ggml-cpu.dll`: `0` AVX-512 `zmm` instructions (portable AVX2).
  - `ggml-cuda.dll`: `181` `sm_86` cubins, `0` non-`sm_86` cubins.
- **Repo tests:** `tests/test_repo.py` `30/30` passed (including all 6 CPU proofs and the forbidden-string checks).

**Still to test on the actual RTX 3090 with real weights:**
- Real tok/s and acceptance rate comparing **Meta INT4 stock (`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`)** vs **Unsloth (`Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf`)** against `v0.7.3`.
  - Watch the new startup log line `Q4_U fast-path repacked X / Y Q4_K matmul tensors` — stock Meta INT4 tends to be uniform `Q4_K` (so it repacks into `Q4_U` and unlocks W8A8 prefill), whereas Unsloth dynamic quants mix non-uniform blocks/types and may show `0` repacked (falling back to regular `Q4_K` kernels).
- Long-context (`128K`–`512K`+) decode speed and VRAM headroom with `GLIMMER_SPARGE_PV=1` vs `0` and `GLIMMER_W8A8_TRIM_ON_DECODE=1` vs `0`.
- Quality spot-check (coding / reasoning / needle-in-a-haystack) to confirm nothing drifted from `v0.7.3`.

---

## Quick A/B testing commands (RTX 3090)

### 1. Run `v0.8.0-exp` (all new tweaks on by default)

```powershell
powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Mode 1m `
  -ModelPath path\to\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf `
  -DraftPath path\to\dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf `
  -MmprojPath path\to\mmproj-Muse-Glimmer-1.5-30B-INT4.gguf
```

Swap `-ModelPath` to `Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf` and check the startup log for `Q4_U fast-path repacked`.

### 2. Run the exact same binary in `v0.7.3` baseline mode (all new tweaks off)

```powershell
$env:GLIMMER_ZE_CALIBRATED='0'
$env:GLIMMER_TREE_ECHO='0'
$env:GLIMMER_SPEC_ADAPTIVE_CTX='0'
$env:GLIMMER_SPEC_RECYCLE='0'
$env:GLIMMER_SPEC_LATTICE_REUSE='0'
$env:GLIMMER_W8A8_FUSE_MULTI='0'
$env:GLIMMER_W8A8_LT='0'
$env:GLIMMER_W8A8_MAX_M_SLICE='0'
$env:GLIMMER_W8A8_TRIM_ON_DECODE='0'
$env:GLIMMER_PREFILL_W8A8_MIN_M='768'
$env:GLIMMER_DFLASH_SMART_PRUNE='0'
$env:GLIMMER_SPARGE_PV='0'

powershell -ExecutionPolicy Bypass -File scripts\start.ps1 -Mode 1m `
  -ModelPath path\to\Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf `
  -DraftPath path\to\dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf `
  -MmprojPath path\to\mmproj-Muse-Glimmer-1.5-30B-INT4.gguf
```

If you're using the pre-built release zip (`glimmer-turbo-win-sm86-v0.8.0.zip`), extract it into a folder and pass `-BuildDir` pointing to the parent of `bin\` (or just extract straight into `llama.cpp\build\bin`).

---

If anything looks weird or breaks, remember this is just an experiment — open an issue here or switch back to [ApatheticMioz/glimmer-turbo-win](https://github.com/ApatheticMioz/glimmer-turbo-win). Thanks to **ApatheticMioz** and **NevermindNilas** for the awesome original work!

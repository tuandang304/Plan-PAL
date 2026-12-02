# Plan-PAL: Teacher-Free Program-Aided Self-Bootstrapping and Domain-Guarded Inference for Sub-Billion Language Models on Edge Hardware

Official code, evaluation scripts, verified benchmark logs, error analyses, and hardware energy telemetry accompanying the manuscript:

> **Plan-PAL: Teacher-Free Program-Aided Self-Bootstrapping and Domain-Guarded Inference for Sub-Billion Language Models on Edge Hardware**  
> Dang Thanh Tuan<sup>1</sup> ([0009-0000-9761-628X](https://orcid.org/0009-0000-9761-628X)), Vu Tuan Kiet<sup>1</sup> ([0009-0001-7125-4193](https://orcid.org/0009-0001-7125-4193)), Ha Quang Hieu<sup>1</sup> ([0009-0006-8613-0974](https://orcid.org/0009-0006-8613-0974)), and Le Phu-Nguyen<sup>2,*</sup> ([0000-0001-6773-6336](https://orcid.org/0000-0001-6773-6336))  
> <sup>1</sup>Department of Information Technology, FPT University, Ho Chi Minh City, Vietnam  
> <sup>2</sup>Faculty of Electrical and Electronics Engineering, Vietnam Aerospace University, Ho Chi Minh City, Vietnam  
> *Submitted to TAIMMA 2027 (Springer Communications in Computer and Information Science, CCIS).*

---

## Overview

**Plan-PAL** trains a non-thinking sub-billion backbone (`Qwen/Qwen3-0.6B`, ~596M parameters) under a strict **teacher-free, zero-rationale** protocol using only raw `(question, scalar_answer)` pairs and a process-isolated Python sandbox:

1. **Zero-Rationale Data Hygiene (`src/plan_pal/data.py`):** Strips all natural-language rationales prior to `####` upon ingestion and locks dataset splits via deterministic manifests.
2. **Process-Isolated Multi-Layer Sandbox (`src/plan_pal/sandbox.py`):** Runs synthesized code in `python -I -S` with POSIX `RLIMIT_AS` (512 MB), `RLIMIT_FSIZE` (1 MB), 5.0 s wall-clock timeout (`SIGKILL`), restricted builtins, and CPython `sys.addaudithook`.
3. **Execution-Verified STaR Bootstrapping & Plan-PAL LoRA SFT (`src/plan_pal/bootstrap.py`, `src/plan_pal/sft.py`):** Applies AST anti-hardcoding hygiene filters and formats verified programs with a one-line `# Plan:` header and named variable bindings to repair the shortest-program bias of naive STaR.
4. **Two-Stage Natural-Domain Guard (`src/plan_pal/checker.py`):** Enforces non-negativity and discrete entity integrality on Stage-1 outputs, triggering a single Zero-Shot PAL Stage-2 retry on 5.13% of GSM8K Test queries (+1.04 pp, zero regressions, exact McNemar $p_{\text{maj}} = 6.1 \times 10^{-5}$, 98.69% valid execution).
5. **Three-Tier Hardware Profiling (`src/plan_pal/evaluate_cpu_edge.py`, `src/plan_pal/evaluate_jetson.py`):** Measures single-stream (`batch=1`) accuracy, latency, memory, and hardware `VDD_IN` rail energy (`tegrastats`) on an NVIDIA T4 GPU, a 4-core x86 4-bit CPU, and an **NVIDIA Jetson Orin Nano Super Developer Kit**.

---

## Main Results

### 1. Held-Out Test Benchmarks (3 End-to-End Seeds, 3,819 Test Problems, 1x NVIDIA T4 `FP16`)

*Single-query T4 latency is measured on the first 50 GSM8K Test questions (`batch=1`, seed mean for trained systems).*

| Method | GSM8K Test Greedy (1,319) | GSM8K Test SC@5 (1,319) | GSM-Sym Main (1,000) | GSM-Sym P1 (1,000) | GSM-Sym P2 (500) | Gen. Tok. | Lat. (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Few-Shot CoT (8-shot, Frozen) | 35.94 | 40.31 ± 0.65 | 36.90 | 16.40 | 6.00 | 82.4 | 785.3 |
| Few-Shot PAL (8-shot, Frozen) | 33.51 | 36.22 ± 1.55 | 36.50 | 16.90 | 5.60 | 55.1 | 579.2 |
| Zero-Shot PAL (Frozen) | 45.79 | 51.28 ± 0.16 | **49.40** | 27.80 | 8.80 | 96.2 | 779.2 |
| Iterative STaR-PAL | 41.22 ± 0.31 | 44.30 ± 0.65 | 46.03 ± 0.15 | 27.30 ± 1.04 | 9.20 ± 0.87 | **52.4** | **443.5** |
| Plan-PAL (Stage-1 Only) | 46.53 ± 1.16 | — | 47.83 ± 1.36 | 27.97 ± 0.49 | 9.13 ± 0.42 | 80.1 | — |
| **Plan-PAL (Proposed)** | **47.56 ± 1.03** | **51.73 ± 0.27** | 48.87 ± 1.30 | **28.87 ± 0.38** | **9.47 ± 0.50** | 84.9 | 660.5 |

### 2. Reasoning-Depth Stratification & Error Analysis (GSM8K Test, 3-Seed Mean)

| Method | $\le 2$ steps ($N{=}326$) | 3 steps ($N{=}371$) | 4 steps ($N{=}297$) | 5 steps ($N{=}175$) | $\ge 6$ steps ($N{=}150$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Few-Shot CoT | 54.91 | 39.08 | 28.96 | 23.43 | 15.33 |
| Few-Shot PAL | 55.52 | 36.12 | 25.25 | 22.29 | 8.67 |
| Zero-Shot PAL | 69.33 | 48.25 | **38.05** | 29.14 | **23.33** |
| Iterative STaR-PAL | 64.01 | 46.09 | 34.90 | 25.90 | 10.00 |
| **Plan-PAL** | **70.76** | **51.93** | 37.60 | **35.05** | 20.67 |

- **Repairing shortest-program bias on deep problems:** Plan-PAL leads Iterative STaR-PAL by **+10.67 pp** (95% CI `[+6.67, +15.11]`) on $\ge 6$-step problems (+9.56 pp from Stage-1 training targets alone).
- **Error bottleneck:** 48.34% of queries are valid Stage-1 programs that pass the guard yet output a wrong number, vs. 1.31% ending without a valid answer (98.69% validity).
- **Two-system complementarity:** Combining Plan-PAL (3-seed majority) and frozen Zero-Shot PAL with an oracle selector reaches **57.01%** (+9.48 pp over Plan-PAL).

### 3. Physical NVIDIA Jetson Orin Nano Super Telemetry (`MAXN_SUPER`, 7,485 MB Unified RAM, $P_{\text{idle}} = 4.59$ W, Exploratory $N = 200$)

| System Variant | Engine | Acc. (%) | Valid (%) | Mean Lat. (ms) | Eff. Tok/s | Peak RAM (MB) | Active Power (W) | Energy Tot. / Dyn. (J/q) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Few-Shot CoT | iGPU `Q4_K_M` | 36.0 | **100.0** | 1,384 | 58.73 | 2,838 | 15.67 | 21.69 / 15.33 |
| Few-Shot PAL | iGPU `Q4_K_M` | 30.0 | 96.5 | **1,033** | 54.62 | 2,863 | 15.16 | **15.66** / **10.92** |
| Zero-Shot PAL | iGPU `Q4_K_M` | 42.5 | 98.5 | 1,694 | **60.97** | 2,893 | 14.88 | 25.21 / 17.43 |
| Plan-PAL | ARM CPU `Q4_K_M` | 36.5 | 99.5 | 3,372 | 23.72 | **2,836** | **9.12** | 30.77 / 15.29 |
| Plan-PAL | iGPU `Q4_K_M` | 37.0 | 99.5 | 1,260 | 59.99 | 2,985 | 14.78 | 18.63 / 12.84 |
| **Plan-PAL** | **iGPU `FP16`** | **47.0** | **100.0** | 2,765 | 28.27 | 3,707 | 15.79 | 43.66 / 30.96 |
| *Thinking CoT* ($N=100$) | *iGPU `Q4_K_M`* | *55.0* | *74.0* | *23,569* | *48.47* | *3,308* | *13.86* | *326.55 / 218.34* |

---

## Quickstart & Reproduction

```bash
# 1. Clone and install core dependencies
git clone https://github.com/tuandang304/Plan-PAL.git
cd Plan-PAL
pip install -e ".[plots]"

# 2. Run unit tests (sandbox isolation, zero-rationale loader, domain checks, tegrastats parser)
pytest -v

# 3. Inspect verified summary tables, depth stratification, error taxonomy, and Jetson telemetry
python scripts/analyze_results.py

# 4. Regenerate paper figures from verified results/ JSON files
python scripts/generate_figures.py
```

For GPU self-bootstrapping & LoRA SFT, install `pip install -e ".[gpu]"`; for quantized CPU or Jetson Orin `llama.cpp` benchmarking, install `pip install -e ".[edge]"`.

---

## Repository Structure

```text
Plan-PAL/
├── configs/default.yaml              # Training, sandbox, and decoding hyperparameters
├── src/plan_pal/
│   ├── data.py                       # Zero-rationale GSM8K & GSM-Symbolic dataset loader
│   ├── sandbox.py                    # Multi-layer isolated Python execution sandbox
│   ├── checker.py                    # Numeric parser, AST hygiene filter, natural-domain guard
│   ├── prompts.py                    # Few-Shot CoT/PAL, Zero-Shot PAL, and Plan-PAL prompts
│   ├── bootstrap.py                  # Iterative STaR-PAL execution-verified bootstrapping
│   ├── sft.py                        # Completion-masked LoRA SFT & logit-equivalence merge check
│   ├── export_gguf.py                # FP16 & Q4_K_M GGUF export & argmax verification
│   ├── evaluate_cpu_edge.py          # 4-core x86 INT4 CPU benchmark runner
│   └── evaluate_jetson.py            # NVIDIA Jetson Orin Nano Super benchmark & tegrastats telemetry
├── results/                          # Verified 3-seed GPU, depth/error analysis, CPU, and Jetson JSON/CSV
├── scripts/                          # Result summary, depth/error analysis, and vector figure scripts
├── figures/                          # Standalone TikZ architecture source & generated vector figures
└── tests/                            # Automated unit test suite
```

## License

Released under the [MIT License](LICENSE).

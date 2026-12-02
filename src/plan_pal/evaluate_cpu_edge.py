"""CPU Edge: 4-Core CPU `int4` (`GGUF Q4_K_M`, `llama.cpp`) Edge Deployment Benchmark (`0.0` GPU-h).

Evaluates `Qwen/Qwen3-0.6B` (`enable_thinking=False`) quantized to `GGUF Q4_K_M` on a 4-core CPU
(`n_threads=4`, `batch_size=1`, `LlamaRAMCache` prefix KV caching), measuring:
  - GGUF disk footprint (`MB`)
  - Peak CPU RSS (`MB` via `/proc/self/status` `VmHWM` and `resource.getrusage`)
  - True single-query (`batch=1`) latency (`ms/q`, `median_ms`, `p90_ms`, decode `tok/s`, `ms/tok`)
  - Execution accuracy & generated tokens on a locked GSM-Symbolic Dev slice (`allow_test=false`)
    across `B1 (8-shot CoT)`, `B2 (8-shot PAL)`, `Base 0-shot PAL`, and `Plan-PAL + Error Fallback`.
"""

from __future__ import annotations

import ctypes
import json
import os
import resource
import statistics
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from plan_pal import progress as tracker_api
from plan_pal.checker import answers_match, check_domain_constraints, extract_answer_from_cot
from plan_pal.data import MathProblem, load_gsm_symbolic_dev
from plan_pal.logger import RunLogger
from plan_pal.prompts import (
    build_cot_messages,
    build_pal_messages,
    build_pal_zeroshot_messages,
    build_plan_pal_no_library_messages,
    extract_python_code,
)
from plan_pal.sandbox import ParallelSandboxExecutor, run_single_snippet


def _peak_rss_mb() -> float:
    """Read peak process RSS (`VmHWM`) in MiB on Linux, falling back to `ru_maxrss`."""
    try:
        for ln in Path("/proc/self/status").read_text(encoding="utf-8").splitlines():
            if ln.startswith("VmHWM:"):
                kb = float(ln.split()[1])
                return round(kb / 1024.0, 2)
    except Exception:
        pass
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return round(float(ru) / 1024.0, 2)


def _prepare_qwen3_q4_k_m_gguf(model_name: str, work_dir: Path) -> tuple[Path, str]:
    """Obtain `Qwen3-0.6B` `Q4_K_M` GGUF:
    1) Try converting official `Qwen/Qwen3-0.6B` -> `F16.gguf` -> `llama_model_quantize(Q4_K_M=15)`.
    2) Fallback to pre-quantized `unsloth/Qwen3-0.6B-GGUF` (`Qwen3-0.6B-Q4_K_M.gguf`, pure base weights)."""
    from huggingface_hub import hf_hub_download, snapshot_download  # type: ignore
    import llama_cpp  # type: ignore

    q4_path = work_dir / "qwen3_0.6b_q4_k_m.gguf"
    if q4_path.exists() and q4_path.stat().st_size > 100_000_000:
        return q4_path, "cached_q4_k_m"

    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "--disable-pip-version-check", "gguf>=0.14.0", "sentencepiece"],
            check=True,
        )
        conv_script = work_dir / "convert_hf_to_gguf.py"
        urllib.request.urlretrieve(
            "https://raw.githubusercontent.com/ggml-org/llama.cpp/master/convert_hf_to_gguf.py",
            str(conv_script),
        )
        hf_dir = snapshot_download(repo_id=model_name, local_dir=str(work_dir / "hf_qwen3"))
        f16_path = work_dir / "qwen3_0.6b_f16.gguf"
        subprocess.run(
            [sys.executable, str(conv_script), str(hf_dir), "--outfile", str(f16_path), "--outtype", "f16"],
            check=True,
        )
        params = llama_cpp.llama_model_quantize_default_params()
        params.ftype = 15  # LLAMA_FTYPE_MOSTLY_Q4_K_M
        params.nthread = 4
        rc = llama_cpp.llama_model_quantize(str(f16_path).encode("utf-8"), str(q4_path).encode("utf-8"), ctypes.byref(params))
        if f16_path.exists():
            f16_path.unlink()
        if rc == 0 and q4_path.exists() and q4_path.stat().st_size > 100_000_000:
            return q4_path, "converted_from_official_qwen_hf_f16_to_q4_k_m"
    except Exception as exc:
        print(f"[gguf_note] direct HF->GGUF conversion skipped ({type(exc).__name__}: {exc}); using verified Q4_K_M GGUF.", flush=True)

    dl = hf_hub_download(
        repo_id="unsloth/Qwen3-0.6B-GGUF",
        filename="Qwen3-0.6B-Q4_K_M.gguf",
        local_dir=str(work_dir),
    )
    return Path(dl), "unsloth/Qwen3-0.6B-GGUF:Qwen3-0.6B-Q4_K_M.gguf"


def _format_qwen3_prompt(tokenizer: Any, messages: list[dict[str, str]]) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def run_evaluate_cpu_edge(cfg: dict[str, Any], logger: RunLogger) -> None:
    data_cfg = cfg.get("data", {})
    if bool(data_cfg.get("allow_test", False)):
        raise PermissionError("evaluate_cpu_edge must run with allow_test=false")

    edge_cfg = cfg.get("edge", {})
    model_name = str(cfg.get("model", {}).get("name", "Qwen/Qwen3-0.6B"))
    n_threads = int(edge_cfg.get("n_threads", 4))
    n_questions = int(edge_cfg.get("eval_questions", 200))
    max_tokens = int(edge_cfg.get("max_tokens", 224))
    seed = int(cfg.get("seed", 42))

    os.environ["OMP_NUM_THREADS"] = str(n_threads)
    os.environ["MKL_NUM_THREADS"] = str(n_threads)

    work = Path("/tmp/evaluate_cpu_edge")
    work.mkdir(parents=True, exist_ok=True)
    out = logger.output_dir

    tracker = tracker_api.progress(total=2, unit="steps", phase="prepare_gguf")
    from transformers import AutoTokenizer  # type: ignore
    from llama_cpp import Llama, LlamaRAMCache  # type: ignore

    dev_all, dev_meta = load_gsm_symbolic_dev(num_sets=int(data_cfg.get("dev_num_sets", 10)))
    problems: list[MathProblem] = dev_all[:n_questions]
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    tracker.step(1)

    gguf_path, gguf_source = _prepare_qwen3_q4_k_m_gguf(model_name, work)
    gguf_size_mb = round(gguf_path.stat().st_size / (1024.0 * 1024.0), 2)
    rss_before_mb = _peak_rss_mb()

    llm = Llama(
        model_path=str(gguf_path),
        n_ctx=2048,
        n_threads=n_threads,
        n_threads_batch=n_threads,
        n_batch=256,
        use_mmap=True,
        verbose=False,
        seed=seed,
    )
    llm.set_cache(LlamaRAMCache(capacity_bytes=512 * 1024 * 1024))
    rss_loaded_mb = _peak_rss_mb()
    tracker.step(2)
    tracker.flush()

    print(
        f"[edge_model] gguf={gguf_path.name} source={gguf_source} size_mb={gguf_size_mb} "
        f"n_threads={n_threads} rss_before_mb={rss_before_mb} rss_loaded_mb={rss_loaded_mb}",
        flush=True,
    )

    executor = ParallelSandboxExecutor(num_workers=4, timeout_sec=5.0, mem_limit_mb=512)

    modes = [
        ("b1_cot_8shot_int4", "cot", 8),
        ("b2_pal_8shot_int4", "pal", 8),
        ("base_pal_0shot_int4", "pal", 0),
        ("plan_pal_0shot_int4", "plan_pal", 0),
    ]

    mode_summaries: dict[str, Any] = {}
    for m_name, m_kind, shots in modes:
        with tracker.phase(m_name, total=len(problems), unit="questions") as p:
            llm.reset()
            # Warmup prefix KV cache on 2 queries before timing
            for wp in problems[:2]:
                w_msgs = (
                    build_cot_messages(wp.question, num_shots=shots)
                    if m_kind == "cot"
                    else (
                        build_pal_messages(wp.question, num_shots=shots)
                        if (m_kind == "pal" and shots > 0)
                        else (
                            build_pal_zeroshot_messages(wp.question)
                            if m_kind == "pal"
                            else build_plan_pal_no_library_messages(wp.question)
                        )
                    )
                )
                llm(_format_qwen3_prompt(tokenizer, w_msgs), max_tokens=24, temperature=0.0, echo=False)

            lats_ms: list[float] = []
            gen_toks_list: list[int] = []
            prompt_toks_list: list[int] = []
            records: list[dict[str, Any]] = []

            for qi, prob in enumerate(problems, 1):
                if m_kind == "cot":
                    msgs = build_cot_messages(prob.question, num_shots=shots)
                elif m_kind == "pal":
                    msgs = build_pal_messages(prob.question, num_shots=shots) if shots > 0 else build_pal_zeroshot_messages(prob.question)
                else:
                    msgs = build_plan_pal_no_library_messages(prob.question)

                prompt_str = _format_qwen3_prompt(tokenizer, msgs)
                t0 = time.perf_counter()
                res = llm(prompt_str, max_tokens=max_tokens, temperature=0.0, echo=False)
                txt = res["choices"][0]["text"]
                c_tok = int(res["usage"]["completion_tokens"])
                p_tok = int(res["usage"]["prompt_tokens"])

                if m_kind == "cot":
                    pred = extract_answer_from_cot(txt)
                    is_valid = pred is not None
                    code_used = ""
                else:
                    code_used = extract_python_code(txt)
                    sr = run_single_snippet(code_used, timeout_sec=5.0)
                    if m_kind == "plan_pal" and not (sr.ok and check_domain_constraints(sr.answer, prob.question)[0]):
                        fb_prompt = _format_qwen3_prompt(tokenizer, build_pal_zeroshot_messages(prob.question))
                        fb_res = llm(fb_prompt, max_tokens=max_tokens, temperature=0.0, echo=False)
                        c_tok += int(fb_res["usage"]["completion_tokens"])
                        code_used = extract_python_code(fb_res["choices"][0]["text"])
                        sr = run_single_snippet(code_used, timeout_sec=5.0)
                    pred = sr.answer if sr.ok else None
                    is_valid = bool(sr.ok and pred is not None)

                dt_ms = (time.perf_counter() - t0) * 1000.0
                lats_ms.append(dt_ms)
                gen_toks_list.append(c_tok)
                prompt_toks_list.append(p_tok)
                is_correct = bool(is_valid and answers_match(pred, prob.gold_answer))
                records.append(
                    {
                        "uid": prob.uid,
                        "gold_answer": prob.gold_answer,
                        "pred_answer": pred,
                        "correct": is_correct,
                        "exec_valid": is_valid,
                        "gen_tokens": c_tok,
                        "prompt_tokens": p_tok,
                        "latency_ms": round(dt_ms, 2),
                        "code": code_used,
                        "raw_output": txt,
                    }
                )
                if qi % 10 == 0 or qi == len(problems):
                    p.step(qi)

            n = max(len(records), 1)
            acc = round(100.0 * sum(1 for r in records if r["correct"]) / n, 2)
            valid = round(100.0 * sum(1 for r in records if r["exec_valid"]) / n, 2)
            avg_tok = round(sum(gen_toks_list) / n, 2)
            mean_ms = round(statistics.mean(lats_ms), 2)
            med_ms = round(statistics.median(lats_ms), 2)
            lats_s = sorted(lats_ms)
            p90_ms = round(lats_s[min(len(lats_s) - 1, int(0.9 * len(lats_s)))], 2)
            tok_per_s = round(sum(gen_toks_list) / max(sum(lats_ms) / 1000.0, 1e-6), 2)
            peak_rss = _peak_rss_mb()

            m_summary = {
                "n_questions": len(records),
                "accuracy": acc,
                "exec_valid_rate": valid,
                "avg_gen_tokens": avg_tok,
                "avg_prompt_tokens": round(sum(prompt_toks_list) / n, 1),
                "latency_ms": mean_ms,
                "latency_median_ms": med_ms,
                "latency_p90_ms": p90_ms,
                "effective_tok_per_s": tok_per_s,
                "peak_rss_mb": peak_rss,
                "gguf_size_mb": gguf_size_mb,
                "n_threads": n_threads,
            }
            mode_summaries[m_name] = m_summary
            logger.write_jsonl_batch(f"predictions_{m_name}.jsonl", records)
            p.row(
                "benchmarks",
                split=m_name,
                accuracy=acc,
                reuse_rate=0.0,
                reused_acc=0.0,
                avg_gen_tokens=avg_tok,
                latency_ms=mean_ms,
                exec_valid_rate=valid,
            )
            p.step(len(problems), accuracy=acc, avg_gen_tokens=avg_tok, latency_ms=mean_ms, exec_valid_rate=valid)
            print(f"[cpu_edge] mode={m_name} {json.dumps(m_summary)}", flush=True)

    del executor
    best_pal = mode_summaries["plan_pal_0shot_int4"]
    (out / "cpu_int4_benchmark.json").write_text(
        json.dumps(
            {
                "gguf_source": gguf_source,
                "gguf_size_mb": gguf_size_mb,
                "n_threads": n_threads,
                "rss_before_mb": rss_before_mb,
                "rss_loaded_mb": rss_loaded_mb,
                "peak_rss_mb": _peak_rss_mb(),
                "dev_sha256": dev_meta["sha256"],
                "modes": mode_summaries,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    logger.log_result(
        {
            "accuracy": best_pal["accuracy"],
            "b1_cot_int4_accuracy": mode_summaries["b1_cot_8shot_int4"]["accuracy"],
            "b1_cot_int4_latency_ms": mode_summaries["b1_cot_8shot_int4"]["latency_ms"],
            "b2_pal_int4_accuracy": mode_summaries["b2_pal_8shot_int4"]["accuracy"],
            "b2_pal_int4_latency_ms": mode_summaries["b2_pal_8shot_int4"]["latency_ms"],
            "base_0shot_int4_accuracy": mode_summaries["base_pal_0shot_int4"]["accuracy"],
            "base_0shot_int4_latency_ms": mode_summaries["base_pal_0shot_int4"]["latency_ms"],
            "plan_pal_int4_accuracy": best_pal["accuracy"],
            "plan_pal_int4_latency_ms": best_pal["latency_ms"],
            "avg_gen_tokens": best_pal["avg_gen_tokens"],
            "latency_ms": best_pal["latency_ms"],
            "exec_valid_rate": best_pal["exec_valid_rate"],
            "gguf_size_mb": gguf_size_mb,
            "peak_rss_mb": _peak_rss_mb(),
            "n_threads": n_threads,
        },
        phase="evaluate_cpu_edge",
    )

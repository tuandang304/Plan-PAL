"""STaR Bootstrap: STaR / rejection-sampling self-improving bootstrap (no teacher model at any stage).

Round 0: base Qwen3-0.6B (8-shot PAL prompt) samples k programs per GSM8K train question.
Each sample runs in the sandbox; programs whose output matches the dataset's numeric answer are kept
(at most `keep_per_question`, preferring short and structurally diverse ones), pooled across rounds.
Round r >= 1: LoRA SFT from the BASE model on the accumulated pool (zero-shot PAL prompt), merge,
then (in one vLLM process) evaluate on Dev greedily and resample the train set with the new model.
Stop after `max_rounds` or when Dev accuracy improves by < `min_gain_pts` over the previous round.

All GPU work runs in `phase2_worker` subprocesses; this process does data, sandbox, selection, logging.
"""

from __future__ import annotations

import ast
import json
import math
import statistics
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable, Optional

from plan_pal import progress as tracker_api
from plan_pal.checker import answers_match
from plan_pal.data import MathProblem, load_gsm8k_train_bootstrap, load_gsm_symbolic_dev
from plan_pal.logger import RunLogger
from plan_pal.prompts import build_pal_messages, build_pal_zeroshot_messages, extract_python_code
from plan_pal.sandbox import ParallelSandboxExecutor

# --------------------------------------------------------------------------------------------
# Program selection (pure Python, unit-tested)
# --------------------------------------------------------------------------------------------


class _Canon(ast.NodeTransformer):
    """Rename identifiers and blank numeric literals so only program structure remains."""

    def visit_Name(self, node: ast.Name) -> ast.AST:
        return ast.copy_location(ast.Name(id="v", ctx=node.ctx), node)

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if isinstance(node.value, (int, float, complex)) and not isinstance(node.value, bool):
            return ast.copy_location(ast.Constant(value=0), node)
        return node

    def visit_arg(self, node: ast.arg) -> ast.AST:
        node.arg = "a"
        node.annotation = None
        return node

    def visit_FunctionDef(self, node: ast.FunctionDef) -> ast.AST:
        node.name = "f"
        self.generic_visit(node)
        return node


def normalize_code_text(code: str) -> str:
    return "\n".join(ln.rstrip() for ln in code.strip().splitlines() if ln.strip())


def program_shape(code: str) -> str:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return "TXT:" + normalize_code_text(code)
    return ast.dump(_Canon().visit(tree), annotate_fields=False, include_attributes=False)


def select_programs(cands: list[dict[str, Any]], max_keep: int = 2) -> list[dict[str, Any]]:
    """Pick at most `max_keep` correct programs: dedupe by text, shortest first (generated tokens,
    then characters), and prefer a different AST shape for each additional pick."""
    seen: set[str] = set()
    uniq: list[dict[str, Any]] = []
    for c in sorted(cands, key=lambda c: (int(c.get("gen_tokens", 0)), len(c["code"]))):
        key = normalize_code_text(c["code"])
        if not key or key in seen:
            continue
        seen.add(key)
        uniq.append(c)
    chosen: list[dict[str, Any]] = []
    shapes: set[str] = set()
    for c in uniq:
        if len(chosen) >= max_keep:
            break
        s = program_shape(c["code"])
        if s not in shapes:
            chosen.append(c)
            shapes.add(s)
    for c in uniq:
        if len(chosen) >= max_keep:
            break
        if not any(c is x for x in chosen):
            chosen.append(c)
    return chosen


# --------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(ln) for ln in f if ln.strip()]


def _run_worker(spec: dict[str, Any], spec_path: Path) -> None:
    spec_path.parent.mkdir(parents=True, exist_ok=True)
    spec_path.write_text(json.dumps(spec, indent=1), encoding="utf-8")
    t0 = time.perf_counter()
    proc = subprocess.run([sys.executable, "-m", "plan_pal.phase2_worker", "--spec", str(spec_path)])
    print(f"[worker] kind={spec['kind']} spec={spec_path.name} rc={proc.returncode} wall_s={time.perf_counter() - t0:.1f}", flush=True)
    if proc.returncode != 0:
        raise RuntimeError(f"phase2_worker ({spec['kind']}, {spec_path.name}) exited with code {proc.returncode}")


def _execute_unique(
    codes: list[str], executor: ParallelSandboxExecutor, progress: Optional[Callable[[int, int], None]] = None
) -> tuple[list[Any], dict[str, Any]]:
    """Sandbox each distinct program once (duplicates are common at T=0.7) and fan results back out."""
    index: dict[str, int] = {}
    order: list[str] = []
    for c in codes:
        if c not in index:
            index[c] = len(order)
            order.append(c)
    results, stats = executor.run_batch(order, progress_callback=progress)
    return [results[index[c]] for c in codes], {"unique_programs": len(order), **stats}


def _score_dev(
    problems: list[MathProblem], gen_file: Path, executor: ParallelSandboxExecutor, max_tokens: int
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    gens = _read_jsonl(gen_file)
    meta_path = Path(str(gen_file) + ".meta.json")
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
    texts = [g["texts"][0] for g in gens]
    toks = [g["gen_tokens"][0] for g in gens]
    ptoks = [g["prompt_tokens"] for g in gens]
    codes = [extract_python_code(t) for t in texts]
    t0 = time.perf_counter()
    res, _ = _execute_unique(codes, executor)
    sbx_s = time.perf_counter() - t0
    recs: list[dict[str, Any]] = []
    for p, txt, code, c_tok, p_tok, r in zip(problems, texts, codes, toks, ptoks, res):
        recs.append(
            {
                "uid": p.uid,
                "instance_id": p.instance_id,
                "template_id": p.template_id,
                "question": p.question,
                "gold_answer": p.gold_answer,
                "pred_answer": r.answer,
                "correct": bool(r.ok and answers_match(r.answer, p.gold_answer)),
                "exec_valid": bool(r.ok and r.answer is not None),
                "error_type": r.error_type,
                "prompt_tokens": p_tok,
                "gen_tokens": c_tok,
                "hit_max_tokens": c_tok >= max_tokens,
                "code": code,
                "raw_output": txt,
            }
        )
    n = max(len(recs), 1)
    by_set: dict[int, list[bool]] = defaultdict(list)
    for r in recs:
        if r["instance_id"] is not None:
            by_set[int(r["instance_id"])].append(r["correct"])
    set_accs = [100.0 * sum(v) / len(v) for v in by_set.values() if v]
    lat = meta.get("latency", {})
    metrics = {
        "n_questions": len(recs),
        "accuracy": round(100.0 * sum(r["correct"] for r in recs) / n, 2),
        "set_accuracy_std": round(statistics.stdev(set_accs), 2) if len(set_accs) > 1 else 0.0,
        "exec_valid_rate": round(100.0 * sum(r["exec_valid"] for r in recs) / n, 2),
        "avg_gen_tokens": round(sum(r["gen_tokens"] for r in recs) / n, 2),
        "avg_prompt_tokens": round(sum(r["prompt_tokens"] for r in recs) / n, 1),
        "truncation_rate": round(100.0 * sum(r["hit_max_tokens"] for r in recs) / n, 2),
        "gen_wall_s": meta.get("gen_wall_s"),
        "sandbox_wall_s": round(sbx_s, 2),
        "latency_ms": lat.get("mean_ms"),
        "latency_median_ms": lat.get("median_ms"),
    }
    return recs, metrics


def _score_train_samples(
    problems: list[MathProblem],
    gen_file: Path,
    executor: ParallelSandboxExecutor,
    max_tokens: int,
    progress: Optional[Callable[[int, int], None]] = None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    gens = _read_jsonl(gen_file)
    flat_codes: list[str] = []
    for g in gens:
        flat_codes.extend(extract_python_code(t) for t in g["texts"])
    res, sbx_stats = _execute_unique(flat_codes, executor, progress)
    out: list[dict[str, Any]] = []
    k_idx = 0
    n_samples = n_correct = n_valid = n_trunc = 0
    solved = 0
    tok_sum = 0
    for p, g in zip(problems, gens):
        samples = []
        for txt, c_tok in zip(g["texts"], g["gen_tokens"]):
            code = flat_codes[k_idx]
            r = res[k_idx]
            k_idx += 1
            ok = bool(r.ok and answers_match(r.answer, p.gold_answer))
            samples.append(
                {
                    "code": code,
                    "gen_tokens": c_tok,
                    "answer": r.answer,
                    "correct": ok,
                    "exec_valid": bool(r.ok and r.answer is not None),
                    "error_type": r.error_type,
                }
            )
            n_samples += 1
            n_correct += ok
            n_valid += bool(r.ok and r.answer is not None)
            n_trunc += c_tok >= max_tokens
            tok_sum += c_tok
        solved += any(s["correct"] for s in samples)
        out.append({"uid": p.uid, "question": p.question, "gold_answer": p.gold_answer, "samples": samples})
    nq = max(len(problems), 1)
    ns = max(n_samples, 1)
    stats = {
        "train_questions": len(problems),
        "train_samples": n_samples,
        "train_solved_rate": round(100.0 * solved / nq, 2),
        "sample_correct_rate": round(100.0 * n_correct / ns, 2),
        "sample_valid_rate": round(100.0 * n_valid / ns, 2),
        "sample_trunc_rate": round(100.0 * n_trunc / ns, 2),
        "sample_avg_tokens": round(tok_sum / ns, 2),
        "unique_programs": sbx_stats.get("unique_programs"),
        "sandbox_wall_s": sbx_stats.get("wall_time_s"),
    }
    return out, stats


def _update_pool(
    pool: dict[str, list[dict[str, Any]]], scored: list[dict[str, Any]], round_idx: int, keep: int
) -> None:
    for item in scored:
        new = [dict(s, round=round_idx) for s in item["samples"] if s["correct"] and s["code"].strip()]
        if not new and item["uid"] not in pool:
            continue
        pool[item["uid"]] = select_programs(pool.get(item["uid"], []) + new, max_keep=keep)


def _pool_to_sft_records(pool: dict[str, list[dict[str, Any]]], questions: dict[str, str]) -> list[dict[str, Any]]:
    recs = []
    for uid in sorted(pool):
        for prog in pool[uid]:
            msgs = build_pal_zeroshot_messages(questions[uid])
            msgs.append({"role": "assistant", "content": f"```python\n{prog['code']}\n```"})
            recs.append({"uid": uid, "round": prog.get("round"), "messages": msgs})
    return recs


def _prompts_file(path: Path, problems: list[MathProblem], few_shot: int) -> Path:
    rows = []
    for p in problems:
        msgs = build_pal_messages(p.question, num_shots=few_shot) if few_shot > 0 else build_pal_zeroshot_messages(p.question)
        rows.append({"uid": p.uid, "messages": msgs})
    return _write_jsonl(path, rows)


# --------------------------------------------------------------------------------------------
# STaR Bootstrap driver
# --------------------------------------------------------------------------------------------


def run_phase2(cfg: dict[str, Any], logger: RunLogger) -> None:
    model_cfg = cfg.get("model", {})
    data_cfg = cfg.get("data", {})
    sbx_cfg = cfg.get("sandbox", {})
    bs_cfg = cfg.get("bootstrap", {})
    seed = int(cfg.get("seed", 42))
    base_model = str(model_cfg.get("name", "Qwen/Qwen3-0.6B"))
    dtype = str(model_cfg.get("dtype", "auto"))

    k = int(bs_cfg.get("k", 8))
    temp = float(bs_cfg.get("temperature", 0.7))
    max_tokens = int(bs_cfg.get("max_tokens", 256))
    keep = int(bs_cfg.get("keep_per_question", 2))
    max_rounds = int(bs_cfg.get("max_rounds", 3))
    min_gain = float(bs_cfg.get("min_gain_pts", 1.0))
    round0_shots = int(bs_cfg.get("round0_num_shots", 8))
    dry_n = int(bs_cfg.get("dry_run_questions", 50))
    lat_n = int(bs_cfg.get("latency_questions", 50))
    hparams = dict(bs_cfg.get("sft", {}))
    work = Path(str(bs_cfg.get("work_dir", "/tmp/phase2_work")))
    out = logger.output_dir
    work.mkdir(parents=True, exist_ok=True)

    base_spec = {
        "kind": "vllm",
        "dtype": dtype,
        "max_model_len": int(model_cfg.get("max_model_len", 4096)),
        "enable_thinking": bool(model_cfg.get("enable_thinking", False)),
        "seed": seed,
    }

    # ---- setup: data + sandbox
    tracker = tracker_api.progress(total=2, unit="datasets", phase="setup")
    train, train_meta = load_gsm8k_train_bootstrap(
        subsample_size=int(data_cfg.get("train_subsample_size", 1500)),
        seed=int(data_cfg.get("train_subsample_seed", 42)),
    )
    tracker.step(1)
    dev, dev_meta = load_gsm_symbolic_dev(num_sets=int(data_cfg.get("dev_num_sets", 10)))
    tracker.step(2)
    tracker.flush()
    print(
        f"[data] train={len(train)} sha256={train_meta['sha256'][:12]} dev={len(dev)} sha256={dev_meta['sha256'][:12]}",
        flush=True,
    )
    questions = {p.uid: p.question for p in train}
    executor = ParallelSandboxExecutor(
        num_workers=int(sbx_cfg.get("num_workers", 0)),
        timeout_sec=float(sbx_cfg.get("timeout_sec", 5.0)),
        mem_limit_mb=int(sbx_cfg.get("mem_limit_mb", 512)),
    )

    # ---- dry run: the whole loop on `dry_n` train and `dry_n` dev questions (Working Rule: 50-question dry run)
    if dry_n > 0:
        with tracker.phase("dry_run", total=5, unit="steps") as p:
            d = work / "dry"
            tr, dv = train[:dry_n], dev[:dry_n]
            spec = dict(
                base_spec,
                model=base_model,
                enforce_eager=True,
                report_progress=False,
                jobs=[
                    {"name": "dry_dev_base", "prompts_file": str(_prompts_file(d / "dev_prompts.jsonl", dv, 0)),
                     "out_file": str(d / "dev_base.jsonl"), "n": 1, "temperature": 0.0, "max_tokens": max_tokens},
                    {"name": "dry_train_r0", "prompts_file": str(_prompts_file(d / "train_prompts.jsonl", tr, round0_shots)),
                     "out_file": str(d / "train_r0.jsonl"), "n": k, "temperature": temp, "max_tokens": max_tokens,
                     "chunk": 64},
                ],
            )
            _run_worker(spec, d / "spec_gen.json")
            p.step(1)
            _, dm0 = _score_dev(dv, d / "dev_base.jsonl", executor, max_tokens)
            scored, ts = _score_train_samples(tr, d / "train_r0.jsonl", executor, max_tokens)
            p.step(2)
            dpool: dict[str, list[dict[str, Any]]] = {}
            _update_pool(dpool, scored, 0, keep)
            recs = _pool_to_sft_records(dpool, questions)
            if not recs:
                raise RuntimeError(f"Dry run: no correct programs among {ts['train_samples']} samples: {ts}")
            _write_jsonl(d / "sft.jsonl", recs)
            _run_worker(
                {"kind": "sft", "base_model": base_model, "dtype": dtype, "seed": seed, "hparams": hparams,
                 "train_file": str(d / "sft.jsonl"), "out_dir": str(d / "sft"), "merged_dir": str(d / "merged"),
                 "result_file": str(d / "sft_result.json"), "max_steps": 8, "report_progress": False,
                 "step0_check": True},
                d / "spec_sft.json",
            )
            sres = json.loads((d / "sft_result.json").read_text())
            if not math.isfinite(float(sres["train_loss"])):
                raise RuntimeError(f"Dry run: non-finite SFT loss {sres['train_loss']}")
            p.step(3)
            spec = dict(
                base_spec, model=str(d / "merged"), enforce_eager=True, report_progress=False,
                jobs=[{"name": "dry_dev_r1", "prompts_file": str(d / "dev_prompts.jsonl"),
                       "out_file": str(d / "dev_r1.jsonl"), "n": 1, "temperature": 0.0, "max_tokens": max_tokens,
                       "latency_n": 5}],
            )
            _run_worker(spec, d / "spec_eval.json")
            p.step(4)
            _, dm1 = _score_dev(dv, d / "dev_r1.jsonl", executor, max_tokens)
            if dm1["avg_gen_tokens"] <= 0 or dm0["avg_gen_tokens"] <= 0:
                raise RuntimeError(f"Dry run: zero generated tokens base={dm0} merged={dm1}")
            dry = {"dev_base_0shot": dm0, "train": ts, "sft_records": len(recs), "sft": {k2: sres[k2] for k2 in ("train_loss", "total_steps", "num_samples")}, "dev_merged_8steps": dm1}
            (out / "dry_run_summary.json").write_text(json.dumps(dry, indent=2))
            print(f"[dry_run] {json.dumps(dry)}", flush=True)
            p.step(5)

    # ---- bootstrap rounds
    dev_prompts = _prompts_file(work / "dev_prompts_0shot.jsonl", dev, 0)
    train_prompts_r0 = _prompts_file(work / "train_prompts_r0.jsonl", train, round0_shots)
    train_prompts_0shot = _prompts_file(work / "train_prompts_0shot.jsonl", train, 0)

    pool: dict[str, list[dict[str, Any]]] = {}
    history: list[dict[str, Any]] = []
    model_path = base_model
    prev_acc: Optional[float] = None
    sft_info: dict[str, Any] = {}
    stop_reason = f"reached max_rounds={max_rounds}"
    ever_solved: set[str] = set()

    for r in range(0, max_rounds + 1):
        last = r == max_rounds
        rd = work / f"round{r}"
        jobs = [
            {"name": f"dev_r{r}", "prompts_file": str(dev_prompts), "out_file": str(rd / "dev_gen.jsonl"),
             "n": 1, "temperature": 0.0, "max_tokens": max_tokens, "latency_n": lat_n},
        ]
        if not last:
            jobs.append(
                {"name": f"train_r{r}", "prompts_file": str(train_prompts_r0 if r == 0 else train_prompts_0shot),
                 "out_file": str(rd / "train_gen.jsonl"), "n": k, "temperature": temp, "max_tokens": max_tokens,
                 "seed": seed + 100_000 * r, "chunk": 128}
            )
        n_prompts = len(dev) + (0 if last else len(train))
        with tracker.phase(f"r{r}_eval" if last else f"r{r}_sample", total=n_prompts, unit="prompts") as p:
            _run_worker(dict(base_spec, model=model_path, jobs=jobs), rd / "spec_gen.json")
            p.step(n_prompts)

        dev_recs, dm = _score_dev(dev, rd / "dev_gen.jsonl", executor, max_tokens)
        _write_jsonl(out / f"dev_predictions_round{r}.jsonl", dev_recs)
        row: dict[str, Any] = {
            "round": r,
            "model": "base" if r == 0 else f"lora_round{r}",
            "dev_prompt": "0-shot PAL",
            "accuracy": dm["accuracy"],
            "set_accuracy_std": dm["set_accuracy_std"],
            "exec_valid_rate": dm["exec_valid_rate"],
            "avg_gen_tokens": dm["avg_gen_tokens"],
            "avg_prompt_tokens": dm["avg_prompt_tokens"],
            "truncation_rate": dm["truncation_rate"],
            "latency_ms": dm["latency_ms"],
            "sft_samples": sft_info.get("num_samples", 0),
            "sft_loss": sft_info.get("train_loss"),
        }

        if not last:
            n_samples_total = len(train) * k
            with tracker.phase(f"r{r}_filter", total=n_samples_total, unit="programs") as p:
                scored, ts = _score_train_samples(
                    train, rd / "train_gen.jsonl", executor, max_tokens, progress=lambda done, tot: p.step(min(done, n_samples_total))
                )
                p.step(n_samples_total)
            _write_jsonl(out / f"train_samples_round{r}.jsonl", scored)
            _update_pool(pool, scored, r, keep)
            ever_solved |= {s["uid"] for s in scored if any(x["correct"] for x in s["samples"])}
            pool_size = sum(len(v) for v in pool.values())
            row.update(
                {
                    "train_solved_rate": ts["train_solved_rate"],
                    "sample_correct_rate": ts["sample_correct_rate"],
                    "sample_valid_rate": ts["sample_valid_rate"],
                    "sample_avg_tokens": ts["sample_avg_tokens"],
                    "cumulative_solved_rate": round(100.0 * len(ever_solved) / len(train), 2),
                    "pool_questions": len(pool),
                    "pool_size": pool_size,
                }
            )
            print(f"[filter] round={r} {json.dumps(ts)} pool_questions={len(pool)} pool_size={pool_size}", flush=True)

        history.append(row)
        print(f"[round] {json.dumps(row)}", flush=True)
        tracker.row(
            "rounds",
            round=r,
            accuracy=row["accuracy"],
            avg_gen_tokens=row["avg_gen_tokens"],
            latency_ms=row["latency_ms"],
            train_solved_rate=row.get("train_solved_rate"),
            pool_size=row.get("pool_size"),
            sft_loss=row.get("sft_loss"),
        )
        # round summary gets its own one-step stage so the bar of the previous stage stays honest
        with tracker.phase(f"r{r}_result", total=1, unit="round"):
            tracker.step(
                1,
                accuracy=row["accuracy"],
                exec_valid_rate=row["exec_valid_rate"],
                avg_gen_tokens=row["avg_gen_tokens"],
                latency_ms=row["latency_ms"],
                train_solved_rate=row.get("train_solved_rate"),
                cumulative_solved_rate=row.get("cumulative_solved_rate"),
                pool_size=row.get("pool_size"),
                sft_loss=row.get("sft_loss"),
            )

        if r >= 2 and prev_acc is not None and row["accuracy"] - prev_acc < min_gain:
            stop_reason = f"round {r} gained {row['accuracy'] - prev_acc:+.2f} pts < {min_gain} over round {r - 1}"
            break
        if last:
            break
        prev_acc = row["accuracy"]

        # ---- SFT for round r+1: from the base model on the accumulated pool
        recs = _pool_to_sft_records(pool, questions)
        _write_jsonl(out / f"sft_data_round{r + 1}.jsonl", recs)
        nd = work / f"round{r + 1}"
        eff_bs = int(hparams.get("batch_size", 8)) * int(hparams.get("grad_accum", 2))
        n_steps = math.ceil(len(recs) / eff_bs) * int(hparams.get("epochs", 1))
        with tracker.phase(f"r{r + 1}_sft", total=n_steps, unit="steps") as p:
            _run_worker(
                {"kind": "sft", "base_model": base_model, "dtype": dtype, "seed": seed, "hparams": hparams,
                 "train_file": str(out / f"sft_data_round{r + 1}.jsonl"), "out_dir": str(out / f"lora_round{r + 1}"),
                 "merged_dir": str(nd / "merged"), "result_file": str(nd / "sft_result.json"),
                 "step0_check": r == 0},
                nd / "spec_sft.json",
            )
            sft_info = json.loads((nd / "sft_result.json").read_text())
            (out / f"lora_round{r + 1}" / "sft_result.json").write_text(json.dumps(sft_info, indent=1))
            p.step(n_steps, sft_loss=sft_info["train_loss"])
        model_path = str(nd / "merged")

    # ---- summary
    trained = [h for h in history if h["round"] >= 1]
    best = max(trained, key=lambda h: h["accuracy"]) if trained else history[0]
    cols = [
        "round", "model", "accuracy", "set_accuracy_std", "exec_valid_rate", "avg_gen_tokens", "avg_prompt_tokens",
        "latency_ms", "train_solved_rate", "cumulative_solved_rate", "sample_correct_rate", "pool_size", "sft_samples",
        "sft_loss",
    ]
    logger.save_summary_table("phase2_rounds", history, cols)
    (out / "phase2_history.json").write_text(json.dumps(history, indent=2))
    final_pool = [{"uid": uid, "question": questions[uid], "programs": progs} for uid, progs in sorted(pool.items())]
    _write_jsonl(out / "final_pool.jsonl", final_pool)
    print(f"[stop] {stop_reason}; best_round={best['round']} best_accuracy={best['accuracy']}", flush=True)
    logger.log_result(
        {
            "accuracy": best["accuracy"],
            "best_round": best["round"],
            "rounds_evaluated": len(history),
            "stop_reason": stop_reason,
            "base_0shot_accuracy": history[0]["accuracy"],
            "avg_gen_tokens": best["avg_gen_tokens"],
            "exec_valid_rate": best["exec_valid_rate"],
            "latency_ms": best["latency_ms"],
            "train_solved_rate_round0": history[0].get("train_solved_rate"),
            "cumulative_solved_rate": max((h.get("cumulative_solved_rate") or 0) for h in history),
            "final_pool_questions": len(pool),
            "final_pool_size": sum(len(v) for v in pool.values()),
            "dev_sha256": dev_meta["sha256"],
            "train_sha256": train_meta["sha256"],
            "history": history,
        },
        phase="phase2",
    )

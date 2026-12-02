"""LoRA SFT trainer (PEFT + HF Trainer) with completion-only loss masking, Playbook §3.8 step-0 check,
and adapter merge for vLLM serving."""

from __future__ import annotations

import json
import math
import tempfile
import time
from pathlib import Path
from typing import Any

from plan_pal.llm import resolve_torch_dtype_str


def _load_causal_lm(model_name: str, torch_dtype: Any) -> Any:
    from transformers import AutoModelForCausalLM  # type: ignore

    try:
        return AutoModelForCausalLM.from_pretrained(model_name, dtype=torch_dtype)
    except TypeError:
        return AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch_dtype)


def _emit_progress(record: dict[str, Any]) -> None:
    print("[progress] " + json.dumps(record, separators=(",", ":")), flush=True)


def assert_step0_lora_equivalence(model_name: str, lora_config: Any, torch_dtype: Any, device: str) -> dict[str, float]:
    """Playbook §3.8 self-check: at step 0 (zero-init lora_B), LoRA output must match pretrained
    model output before save, after save+reload, and after merge_and_unload()."""
    import torch  # type: ignore
    from peft import PeftModel, get_peft_model  # type: ignore
    from transformers import AutoTokenizer  # type: ignore

    tok = AutoTokenizer.from_pretrained(model_name)
    sample_ids = tok("Solve: 12 * 3 + 4", return_tensors="pt").input_ids.to(device)

    base = _load_causal_lm(model_name, torch_dtype).to(device)
    base.eval()
    with torch.no_grad():
        ref_logits = base(sample_ids).logits.detach().float().cpu()

    peft_m = get_peft_model(base, lora_config)
    peft_m.eval()
    with torch.no_grad():
        step0_logits = peft_m(sample_ids).logits.detach().float().cpu()
    max_diff_step0 = float((ref_logits - step0_logits).abs().max().item())
    assert max_diff_step0 < 1e-3, f"Step-0 LoRA logits diverged from pretrained model: max_diff={max_diff_step0}"

    with tempfile.TemporaryDirectory(prefix="lora_chk_") as tmpdir:
        peft_m.save_pretrained(tmpdir)
        base_reload = _load_causal_lm(model_name, torch_dtype).to(device)
        reloaded = PeftModel.from_pretrained(base_reload, tmpdir).to(device)
        reloaded.eval()
        with torch.no_grad():
            reload_logits = reloaded(sample_ids).logits.detach().float().cpu()
        max_diff_reload = float((ref_logits - reload_logits).abs().max().item())
        assert max_diff_reload < 1e-3, f"Reloaded step-0 LoRA diverged: max_diff={max_diff_reload}"

        merged = reloaded.merge_and_unload()
        merged.eval()
        with torch.no_grad():
            merged_logits = merged(sample_ids).logits.detach().float().cpu()
        max_diff_merged = float((ref_logits - merged_logits).abs().max().item())
        assert max_diff_merged < 1e-2, f"Merged step-0 LoRA diverged: max_diff={max_diff_merged}"

    del base, peft_m, base_reload, reloaded, merged
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    diffs = {"step0": max_diff_step0, "reload": max_diff_reload, "merged": max_diff_merged}
    print(f"[sft_check] step0_lora_equivalence max_abs_logit_diff={diffs}", flush=True)
    return diffs


def run_lora_sft(
    train_records: list[dict[str, Any]],
    output_dir: Path,
    logger: Any = None,
    model_name: str = "Qwen/Qwen3-0.6B",
    dtype: str = "auto",
    lora_r: int = 16,
    lora_alpha: int = 32,
    lora_dropout: float = 0.05,
    lr: float = 2e-4,
    num_epochs: int = 1,
    per_device_batch_size: int = 8,
    grad_accum_steps: int = 2,
    max_seq_length: int = 512,
    enable_thinking: bool = False,
    seed: int = 42,
    run_step0_check: bool = True,
    max_steps: int = -1,
    report_progress: bool = True,
    gradient_checkpointing: bool = False,
) -> dict[str, Any]:
    """Train a LoRA adapter on chat records with assistant-completion-only loss masking."""
    import torch  # type: ignore
    from datasets import Dataset  # type: ignore
    from peft import LoraConfig, get_peft_model  # type: ignore
    from transformers import AutoTokenizer, PrinterCallback, Trainer, TrainerCallback, TrainingArguments  # type: ignore

    dtype_str = resolve_torch_dtype_str(dtype)
    torch_dtype = torch.bfloat16 if dtype_str == "bfloat16" else torch.float16
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        torch_dtype = torch.float32

    lora_cfg = LoraConfig(
        r=lora_r,
        lora_alpha=lora_alpha,
        lora_dropout=lora_dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    )

    if run_step0_check:
        assert_step0_lora_equivalence(model_name, lora_cfg, torch_dtype, device)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Tokenize with strict prompt masking (labels = -100 on prompt tokens; supervise ONLY the assistant turn)
    all_input_ids: list[list[int]] = []
    all_labels: list[list[int]] = []
    prefix_mismatch = 0
    truncated = 0
    sup_tokens = 0
    for rec in train_records:
        msgs = rec["messages"]
        prompt_msgs = msgs[:-1]
        try:
            prompt_txt = tokenizer.apply_chat_template(
                prompt_msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
            )
            full_txt = tokenizer.apply_chat_template(
                msgs, tokenize=False, add_generation_prompt=False, enable_thinking=enable_thinking
            )
        except TypeError:
            prompt_txt = tokenizer.apply_chat_template(prompt_msgs, tokenize=False, add_generation_prompt=True)
            full_txt = tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)

        prompt_ids = tokenizer(prompt_txt, add_special_tokens=False)["input_ids"]
        full_ids_all = tokenizer(full_txt, add_special_tokens=False)["input_ids"]
        if len(full_ids_all) > max_seq_length:
            truncated += 1
        full_ids = full_ids_all[:max_seq_length]
        if full_ids[: len(prompt_ids)] != prompt_ids:
            prefix_mismatch += 1
        prompt_len = min(len(prompt_ids), len(full_ids))
        labels = [-100] * prompt_len + full_ids[prompt_len:]
        n_sup = sum(1 for x in labels if x != -100)
        if n_sup > 0:
            all_input_ids.append(full_ids)
            all_labels.append(labels)
            sup_tokens += n_sup

    print(
        f"[sft_data] records={len(train_records)} kept={len(all_input_ids)} prefix_mismatch={prefix_mismatch} "
        f"truncated={truncated} supervised_tokens={sup_tokens}",
        flush=True,
    )
    if not all_input_ids:
        raise RuntimeError("SFT dataset is empty after tokenization")
    if prefix_mismatch > 0.05 * len(train_records):
        raise RuntimeError(
            f"Chat-template prompt prefix mismatch on {prefix_mismatch}/{len(train_records)} records; "
            "completion-only masking would be wrong"
        )

    hf_ds = Dataset.from_dict({"input_ids": all_input_ids, "labels": all_labels})

    def _collate_completion_only(features: list[dict[str, Any]]) -> dict[str, Any]:
        max_len = max(len(f["input_ids"]) for f in features)
        pad_id = tokenizer.pad_token_id
        batch_ids, batch_mask, batch_lbls = [], [], []
        for f in features:
            ids = f["input_ids"]
            lbls = f["labels"]
            pad_n = max_len - len(ids)
            batch_ids.append(ids + [pad_id] * pad_n)
            batch_mask.append([1] * len(ids) + [0] * pad_n)
            batch_lbls.append(lbls + [-100] * pad_n)
        return {
            "input_ids": torch.tensor(batch_ids, dtype=torch.long),
            "attention_mask": torch.tensor(batch_mask, dtype=torch.long),
            "labels": torch.tensor(batch_lbls, dtype=torch.long),
        }

    base_model = _load_causal_lm(model_name, torch_dtype)
    peft_model = get_peft_model(base_model, lora_cfg)
    if gradient_checkpointing:
        peft_model.config.use_cache = False
        if hasattr(peft_model, "enable_input_require_grads"):
            peft_model.enable_input_require_grads()
        if hasattr(peft_model, "gradient_checkpointing_enable"):
            peft_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # fp16 AMP requires fp32 master weights for the trainable (LoRA) parameters
    for p in peft_model.parameters():
        if p.requires_grad:
            p.data = p.data.float()

    total_p = sum(p.numel() for p in peft_model.parameters())
    train_p = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    if logger is not None:
        logger.log_model(model_name, total_p, train_p, dtype_str)
    else:
        print(f"[model] name={model_name} params={total_p} trainable={train_p} dtype={dtype_str}", flush=True)

    eff_bs = per_device_batch_size * grad_accum_steps
    steps_per_epoch = math.ceil(len(all_input_ids) / eff_bs)
    total_steps = steps_per_epoch * num_epochs if max_steps <= 0 else max_steps
    warmup_steps = max(1, int(0.05 * total_steps))
    print(f"[sft_plan] samples={len(all_input_ids)} eff_batch={eff_bs} total_steps={total_steps}", flush=True)

    loss_log: list[tuple[int, float]] = []
    t_start = time.monotonic()

    class _ProgressCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if logs and "loss" in logs:
                loss_val = float(logs["loss"])
                loss_log.append((int(state.global_step), loss_val))
                print(
                    f"[sft] step={state.global_step}/{total_steps} loss={loss_val:.4f} "
                    f"lr={float(logs.get('learning_rate', lr)):.2e} elapsed_s={time.monotonic() - t_start:.1f}",
                    flush=True,
                )

        def on_step_end(self, args, state, control, **kwargs):
            if report_progress and (state.global_step % 5 == 0 or state.global_step == total_steps):
                _emit_progress({"step": int(state.global_step), "of": int(total_steps), "t": round(time.monotonic(), 2)})

    output_dir.mkdir(parents=True, exist_ok=True)
    train_args = TrainingArguments(
        output_dir=str(output_dir / "trainer_tmp"),
        num_train_epochs=num_epochs,
        max_steps=max_steps,
        per_device_train_batch_size=per_device_batch_size,
        gradient_accumulation_steps=grad_accum_steps,
        learning_rate=lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        fp16=(dtype_str == "float16" and torch.cuda.is_available()),
        bf16=(dtype_str == "bfloat16" and torch.cuda.is_available()),
        gradient_checkpointing=gradient_checkpointing,
        gradient_checkpointing_kwargs={"use_reentrant": False} if gradient_checkpointing else None,
        logging_steps=10 if total_steps >= 20 else 1,
        save_strategy="no",
        report_to="none",
        disable_tqdm=True,
        remove_unused_columns=False,
        seed=seed,
        data_seed=seed,
    )

    trainer = Trainer(
        model=peft_model,
        args=train_args,
        train_dataset=hf_ds,
        data_collator=_collate_completion_only,
        callbacks=[_ProgressCallback()],
    )
    trainer.remove_callback(PrinterCallback)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    train_out = trainer.train()
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1) if torch.cuda.is_available() else 0.0
    print(f"[sft_mem] peak_allocated_mb={peak_vram_mb}", flush=True)
    adapter_dir = output_dir / "adapter"
    peft_model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    del trainer, peft_model, base_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    train_loss = float(train_out.training_loss)
    final_loss = loss_log[-1][1] if loss_log else train_loss
    return {
        "adapter_dir": str(adapter_dir),
        "train_loss": train_loss,
        "final_logged_loss": final_loss,
        "loss_log": loss_log,
        "num_samples": len(all_input_ids),
        "total_steps": total_steps,
        "supervised_tokens": sup_tokens,
        "train_wall_s": round(time.monotonic() - t_start, 2),
    }


def merge_adapter(
    adapter_dir: str,
    merged_dir: str,
    model_name: str = "Qwen/Qwen3-0.6B",
    dtype: str = "auto",
) -> str:
    """Merge a LoRA adapter into the base weights and save a plain HF checkpoint vLLM can load."""
    import torch  # type: ignore
    from peft import PeftModel  # type: ignore
    from transformers import AutoTokenizer  # type: ignore

    dtype_str = resolve_torch_dtype_str(dtype)
    torch_dtype = torch.bfloat16 if dtype_str == "bfloat16" else torch.float16
    base = _load_causal_lm(model_name, torch_dtype)
    merged = PeftModel.from_pretrained(base, adapter_dir).merge_and_unload()
    merged = merged.to(torch_dtype)
    Path(merged_dir).mkdir(parents=True, exist_ok=True)
    merged.save_pretrained(merged_dir, safe_serialization=True)
    tok = AutoTokenizer.from_pretrained(model_name)
    tok.save_pretrained(merged_dir)
    try:
        from transformers import GenerationConfig  # type: ignore

        GenerationConfig.from_pretrained(model_name).save_pretrained(merged_dir)
    except Exception:
        pass
    del base, merged
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"[sft_merge] adapter={adapter_dir} -> merged={merged_dir}", flush=True)
    return merged_dir

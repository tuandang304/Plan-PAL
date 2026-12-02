"""Inference engine wrapper: primary vLLM (prefix caching on) with CUDA-safe HF SDPA fallback,
unique LoRA IDs across rounds, and true batch=1 single-query latency measurement."""

from __future__ import annotations

import hashlib
import statistics
import time
from dataclasses import dataclass
from typing import Any, Optional


@dataclass
class GenerationOutput:
    texts: list[str]
    prompt_tokens: int
    completion_tokens: list[int]
    latency_ms: float


def resolve_torch_dtype_str(requested: str = "auto") -> str:
    if requested in {"float16", "bfloat16"}:
        return requested
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            major, _ = torch.cuda.get_device_capability(0)
            return "bfloat16" if major >= 8 else "float16"
    except Exception:
        pass
    return "float16"


def _format_chat(tokenizer: Any, messages: list[dict[str, str]], enable_thinking: bool) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=enable_thinking,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def _lora_id_from_path(lora_path: str) -> int:
    h = hashlib.sha1(lora_path.encode("utf-8")).hexdigest()[:7]
    return max(1, int(h, 16))


class VLLMGenerator:
    """Prefix-cached vLLM engine for Qwen3-0.6B with unique LoRA adapter IDs."""

    engine_name = "vllm_prefix_cache"

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-0.6B",
        dtype: str = "auto",
        max_model_len: int = 4096,
        enable_prefix_caching: bool = True,
        enable_thinking: bool = False,
        gpu_memory_utilization: float = 0.85,
        lora_path: Optional[str] = None,
        max_lora_rank: int = 32,
        seed: int = 42,
        enforce_eager: bool = False,
    ) -> None:
        from transformers import AutoTokenizer  # type: ignore
        from vllm import LLM  # type: ignore

        self.model_name = model_name
        self.dtype = resolve_torch_dtype_str(dtype)
        self.enable_thinking = enable_thinking
        self.lora_path = lora_path
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        try:
            self.llm = LLM(
                model=model_name,
                dtype=self.dtype,
                max_model_len=max_model_len,
                enable_prefix_caching=enable_prefix_caching,
                gpu_memory_utilization=gpu_memory_utilization,
                enable_lora=bool(lora_path),
                max_lora_rank=max_lora_rank,
                seed=seed,
                enforce_eager=enforce_eager,
            )
        except Exception:
            if not enforce_eager and lora_path:
                self.llm = LLM(
                    model=model_name,
                    dtype=self.dtype,
                    max_model_len=max_model_len,
                    enable_prefix_caching=enable_prefix_caching,
                    gpu_memory_utilization=gpu_memory_utilization,
                    enable_lora=bool(lora_path),
                    max_lora_rank=max_lora_rank,
                    seed=seed,
                    enforce_eager=True,
                )
            else:
                raise

    def generate_batch(
        self,
        messages_batch: list[list[dict[str, str]]],
        max_tokens: int = 256,
        temperature: float = 0.0,
        n: int = 1,
        seed: int = 42,
        stop: Optional[list[str]] = None,
        batch_size: int = 64,
        use_lora: bool = True,
    ) -> list[GenerationOutput]:
        from vllm import SamplingParams  # type: ignore
        from vllm.lora.request import LoRARequest  # type: ignore

        prompts = [_format_chat(self.tokenizer, m, self.enable_thinking) for m in messages_batch]
        lora_req = (
            LoRARequest(f"adapter_{_lora_id_from_path(self.lora_path)}", _lora_id_from_path(self.lora_path), self.lora_path)
            if (self.lora_path and use_lora)
            else None
        )

        # Uniform SamplingParams avoids vLLM V1 heterogeneous-seed Triton fallback (~4x faster for SC@5 / k-sampling)
        if temperature > 0.0:
            params_list = SamplingParams(
                n=n,
                temperature=temperature,
                top_p=0.95,
                max_tokens=max_tokens,
                seed=seed,
                stop=stop or [],
            )
        else:
            params_list = SamplingParams(
                n=n,
                temperature=0.0,
                top_p=1.0,
                max_tokens=max_tokens,
                seed=seed,
                stop=stop or [],
            )

        t0 = time.perf_counter()
        raw_outputs = self.llm.generate(prompts, params_list, lora_request=lora_req, use_tqdm=False)
        total_ms = (time.perf_counter() - t0) * 1000.0
        per_item_ms = total_ms / max(len(prompts), 1)

        parsed: list[GenerationOutput] = []
        for req_out in raw_outputs:
            p_toks = len(req_out.prompt_token_ids)
            texts = [o.text for o in req_out.outputs]
            c_toks = [len(o.token_ids) for o in req_out.outputs]
            parsed.append(
                GenerationOutput(
                    texts=texts,
                    prompt_tokens=p_toks,
                    completion_tokens=c_toks,
                    latency_ms=per_item_ms,
                )
            )
        return parsed


class HFGenerator:
    """Container-safe PyTorch SDPA fp16/bf16 generator when vLLM cannot bind the host CUDA driver."""

    engine_name = "hf_sdpa"

    def __init__(
        self,
        model_name: str = "Qwen/Qwen3-0.6B",
        dtype: str = "auto",
        enable_thinking: bool = False,
        lora_path: Optional[str] = None,
        seed: int = 42,
    ) -> None:
        import torch  # type: ignore
        from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

        self.model_name = model_name
        self.dtype = resolve_torch_dtype_str(dtype)
        self.enable_thinking = enable_thinking
        self.seed = seed
        self.device = "cuda:0" if torch.cuda.is_available() else "cpu"
        torch_dtype = torch.bfloat16 if self.dtype == "bfloat16" else torch.float16
        if self.device == "cpu":
            torch_dtype = torch.float32

        self.tokenizer = AutoTokenizer.from_pretrained(model_name, padding_side="left")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        try:
            base = AutoModelForCausalLM.from_pretrained(
                model_name,
                dtype=torch_dtype,
                attn_implementation="sdpa",
            ).to(self.device)
        except TypeError:
            base = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch_dtype,
                attn_implementation="sdpa",
            ).to(self.device)
        self.has_peft_adapter = False
        if lora_path:
            from peft import PeftModel  # type: ignore

            base = PeftModel.from_pretrained(base, lora_path)
            self.has_peft_adapter = True
        base.eval()
        self.model = base

    def generate_batch(
        self,
        messages_batch: list[list[dict[str, str]]],
        max_tokens: int = 256,
        temperature: float = 0.0,
        n: int = 1,
        seed: int = 42,
        stop: Optional[list[str]] = None,
        batch_size: int = 32,
        use_lora: bool = True,
    ) -> list[GenerationOutput]:
        import torch  # type: ignore

        prompts = [_format_chat(self.tokenizer, m, self.enable_thinking) for m in messages_batch]
        eos_ids = self.model.generation_config.eos_token_id
        pad_id = self.tokenizer.pad_token_id
        results: list[GenerationOutput] = []

        # Reduce batch size automatically when max_tokens >= 1024 or n > 1 to prevent KV-cache OOM on 15GB T4
        eff_bs = batch_size
        if max_tokens >= 1024:
            eff_bs = min(eff_bs, 16)
        if n > 1:
            eff_bs = max(1, eff_bs // n)

        for start in range(0, len(prompts), eff_bs):
            chunk = prompts[start : start + eff_bs]
            enc = self.tokenizer(chunk, return_tensors="pt", padding=True)
            input_ids = enc["input_ids"].to(self.device)
            attn_mask = enc["attention_mask"].to(self.device)
            in_len = input_ids.shape[1]
            prompt_nonpad = attn_mask.sum(dim=1).tolist()

            if temperature > 0.0:
                torch.manual_seed(seed + start)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed + start)

            t0 = time.perf_counter()
            with torch.inference_mode():
                gen_kwargs: dict[str, Any] = {
                    "input_ids": input_ids,
                    "attention_mask": attn_mask,
                    "max_new_tokens": max_tokens,
                    "use_cache": True,
                    "pad_token_id": pad_id,
                    "eos_token_id": eos_ids,
                }
                if temperature > 0.0:
                    gen_kwargs.update(
                        {
                            "do_sample": True,
                            "temperature": temperature,
                            "top_p": 0.95,
                            "num_return_sequences": n,
                        }
                    )
                else:
                    gen_kwargs.update({"do_sample": False, "num_return_sequences": 1})
                    # remove sampling defaults from Qwen3 generation_config to suppress warnings
                    gen_kwargs["temperature"] = None
                    gen_kwargs["top_p"] = None
                    gen_kwargs["top_k"] = None
                if self.has_peft_adapter and not use_lora:
                    with self.model.disable_adapter():
                        out_ids = self.model.generate(**gen_kwargs)
                else:
                    out_ids = self.model.generate(**gen_kwargs)
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            chunk_ms = (time.perf_counter() - t0) * 1000.0
            per_q_ms = chunk_ms / max(len(chunk), 1)

            actual_n = n if temperature > 0.0 else 1
            for i in range(len(chunk)):
                texts_i: list[str] = []
                ctoks_i: list[int] = []
                for j in range(actual_n):
                    seq = out_ids[i * actual_n + j, in_len:]
                    # Trim trailing pad tokens after first EOS
                    seq_list = seq.tolist()
                    if isinstance(eos_ids, int):
                        eos_set = {eos_ids, pad_id}
                    elif isinstance(eos_ids, list):
                        eos_set = set(eos_ids) | {pad_id}
                    else:
                        eos_set = {pad_id}
                    trimmed: list[int] = []
                    for tid in seq_list:
                        if tid in eos_set:
                            break
                        trimmed.append(tid)
                    txt = self.tokenizer.decode(trimmed, skip_special_tokens=True)
                    if stop:
                        for st in stop:
                            if st and st in txt:
                                txt = txt.split(st, 1)[0]
                    texts_i.append(txt)
                    ctoks_i.append(len(trimmed))
                results.append(
                    GenerationOutput(
                        texts=texts_i,
                        prompt_tokens=int(prompt_nonpad[i]),
                        completion_tokens=ctoks_i,
                        latency_ms=per_q_ms,
                    )
                )
        return results


def create_generator(
    model_name: str = "Qwen/Qwen3-0.6B",
    dtype: str = "auto",
    max_model_len: int = 4096,
    enable_prefix_caching: bool = True,
    enable_thinking: bool = False,
    lora_path: Optional[str] = None,
    seed: int = 42,
    logger: Optional[Any] = None,
) -> Any:
    """Instantiate VLLMGenerator (primary); fall back to HFGenerator only on container driver mismatch."""
    try:
        gen = VLLMGenerator(
            model_name=model_name,
            dtype=dtype,
            max_model_len=max_model_len,
            enable_prefix_caching=enable_prefix_caching,
            enable_thinking=enable_thinking,
            lora_path=lora_path,
            seed=seed,
        )
        print(f"[engine] backend=vllm_prefix_cache dtype={gen.dtype} model={model_name}", flush=True)
        return gen
    except Exception as exc:
        if logger is not None:
            logger.anomaly("vllm_fallback", f"{type(exc).__name__}: {exc}")
        gen_hf = HFGenerator(
            model_name=model_name,
            dtype=dtype,
            enable_thinking=enable_thinking,
            lora_path=lora_path,
            seed=seed,
        )
        print(f"[engine] backend=hf_sdpa dtype={gen_hf.dtype} model={model_name}", flush=True)
        return gen_hf


def measure_single_query_latency(
    generator: Any,
    messages_samples: list[list[dict[str, str]]],
    max_tokens: int = 256,
    warmup_count: int = 5,
    seed: int = 42,
) -> dict[str, float]:
    """Measure true edge batch_size=1 per-question latency (unamortized)."""
    if not messages_samples:
        return {"mean_ms": 0.0, "median_ms": 0.0, "p90_ms": 0.0}

    warm = messages_samples[: min(warmup_count, len(messages_samples))]
    for m in warm:
        generator.generate_batch([m], max_tokens=min(max_tokens, 64), temperature=0.0, n=1, seed=seed, batch_size=1)

    latencies_ms: list[float] = []
    for m in messages_samples:
        t0 = time.perf_counter()
        generator.generate_batch([m], max_tokens=max_tokens, temperature=0.0, n=1, seed=seed, batch_size=1)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    latencies_sorted = sorted(latencies_ms)
    p90_idx = min(len(latencies_sorted) - 1, int(0.9 * len(latencies_sorted)))
    return {
        "mean_ms": round(statistics.mean(latencies_ms), 2),
        "median_ms": round(statistics.median(latencies_ms), 2),
        "p90_ms": round(latencies_sorted[p90_idx], 2),
        "n_measured": len(latencies_ms),
    }

"""Verify post-merge LoRA logit equivalence and export merged Hugging Face
checkpoints to GGUF FP16 and Q4_K_M formats for edge deployment."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_post_train_merge_equivalence(
    base_model: str,
    adapter_dir: Path,
    merged_dir: Path,
    dtype_str: str = "float16",
) -> dict[str, Any]:
    """Verify trained PeftModel logits match merge_and_unload() saved weights before GGUF export."""
    import torch  # type: ignore
    from peft import PeftModel  # type: ignore
    from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    torch_dtype = torch.float16 if (dtype_str == "float16" and device != "cpu") else torch.float32
    tok = AutoTokenizer.from_pretrained(base_model)
    prompts = [
        " Janet has 3 apples and buys 5 more. How many apples does she have?",
        " A shirt costs $24 and is discounted by 25%. What is the sale price?",
        " Tom reads 18 pages a day for 7 days. How many pages did he read?",
        " Four friends split a $96 dinner bill equally. How much does each pay?",
    ]

    base = AutoModelForCausalLM.from_pretrained(base_model, torch_dtype=torch_dtype).to(device)
    peft_m = PeftModel.from_pretrained(base, str(adapter_dir)).to(device)
    peft_m.eval()

    peft_logits_list = []
    with torch.no_grad():
        for pr in prompts:
            ids = tok(pr, return_tensors="pt").input_ids.to(device)
            peft_logits_list.append(peft_m(ids).logits.detach().float().cpu())

    del peft_m, base
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    merged_m = AutoModelForCausalLM.from_pretrained(str(merged_dir), torch_dtype=torch_dtype).to(device)
    merged_m.eval()

    max_abs_diff = 0.0
    argmax_matches = 0
    total_positions = 0
    with torch.no_grad():
        for pr, ref_l in zip(prompts, peft_logits_list):
            ids = tok(pr, return_tensors="pt").input_ids.to(device)
            m_l = merged_m(ids).logits.detach().float().cpu()
            diff = float((ref_l - m_l).abs().max().item())
            max_abs_diff = max(max_abs_diff, diff)
            argmax_matches += int((ref_l.argmax(dim=-1) == m_l.argmax(dim=-1)).sum().item())
            total_positions += int(ref_l.shape[1])

    del merged_m
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    match_rate = round(100.0 * argmax_matches / max(total_positions, 1), 2)
    info = {
        "max_abs_logit_diff": round(max_abs_diff, 6),
        "argmax_token_match_pct": match_rate,
        "positions_checked": total_positions,
    }
    if max_abs_diff > 5e-2:
        raise RuntimeError(f"Merged checkpoint diverged from PeftModel: {info}")
    return info


def convert_merged_hf_to_gguf(
    merged_dir: Path,
    f16_out: Path,
    q4_out: Path,
    llama_cpp_dir: Path | None = None,
) -> dict[str, Any]:
    """Convert merged HF checkpoint -> GGUF F16 -> GGUF Q4_K_M via llama.cpp."""
    llama_repo = llama_cpp_dir or Path("/tmp/llama_cpp_conv")
    if not (llama_repo / "convert_hf_to_gguf.py").exists():
        shutil.rmtree(llama_repo, ignore_errors=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/ggml-org/llama.cpp.git", str(llama_repo)],
            check=True,
        )
    f16_out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [sys.executable, str(llama_repo / "convert_hf_to_gguf.py"), str(merged_dir), "--outfile", str(f16_out), "--outtype", "f16"],
        check=True,
    )

    import llama_cpp  # type: ignore

    q4_out.parent.mkdir(parents=True, exist_ok=True)
    params = llama_cpp.llama_model_quantize_default_params()
    params.ftype = 15  # LLAMA_FTYPE_MOSTLY_Q4_K_M
    params.nthread = 4
    rc = llama_cpp.llama_model_quantize(str(f16_out).encode("utf-8"), str(q4_out).encode("utf-8"), ctypes.byref(params))
    if rc != 0 or not q4_out.exists():
        raise RuntimeError(f"llama_model_quantize failed with rc={rc}")

    return {
        "f16_size_mb": round(f16_out.stat().st_size / (1024**2), 2),
        "f16_sha256": _sha256_file(f16_out),
        "q4_k_m_size_mb": round(q4_out.stat().st_size / (1024**2), 2),
        "q4_k_m_sha256": _sha256_file(q4_out),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Verify LoRA merge equivalence and export GGUF FP16/Q4_K_M checkpoints.")
    ap.add_argument("--base-model", default="Qwen/Qwen3-0.6B")
    ap.add_argument("--adapter-dir", type=Path, default=None)
    ap.add_argument("--merged-dir", type=Path, required=True)
    ap.add_argument("--f16-out", type=Path, required=True)
    ap.add_argument("--q4-out", type=Path, required=True)
    args = ap.parse_args()

    manifest: dict[str, Any] = {"base_model": args.base_model}
    if args.adapter_dir is not None:
        manifest["merge_verification"] = verify_post_train_merge_equivalence(
            base_model=args.base_model,
            adapter_dir=args.adapter_dir,
            merged_dir=args.merged_dir,
        )
    manifest["gguf"] = convert_merged_hf_to_gguf(args.merged_dir, f16_out=args.f16_out, q4_out=args.q4_out)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()

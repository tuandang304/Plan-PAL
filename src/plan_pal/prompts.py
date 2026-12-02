"""Matched 8-shot prompt templates and Python code extraction for CoT, Thinking-CoT, PAL, and Function-Call.

B1 (CoT) and B2 (PAL) share the EXACT same 8 elementary arithmetic exemplars (classic 8-shot GSM8K
exemplars adapted with clean rationales / Python programs) so exemplar content is 100% controlled.
"""

from __future__ import annotations

import re

# Matched 8-shot exemplars: (question, cot_answer, pal_code)
MATCHED_8_SHOT: list[tuple[str, str, str]] = [
    (
        "There are 15 trees in the grove. Grove workers will plant trees in the grove today. After they are done, there will be 21 trees. How many trees did the grove workers plant today?",
        "There are 15 trees originally, and 21 trees after planting. So they planted 21 - 15 = 6 trees. #### 6",
        "trees_initial = 15\ntrees_after = 21\nans = trees_after - trees_initial\nprint(ans)",
    ),
    (
        "If there are 3 cars in the parking lot and 2 more cars arrive, how many cars are in the parking lot?",
        "There are originally 3 cars and 2 more arrive, giving 3 + 2 = 5 cars. #### 5",
        "cars_initial = 3\ncars_arrived = 2\nans = cars_initial + cars_arrived\nprint(ans)",
    ),
    (
        "Leah had 32 chocolates and her sister had 42. If they ate 35, how many pieces do they have left in total?",
        "Leah and her sister had 32 + 42 = 74 chocolates. After eating 35, they have 74 - 35 = 39 left. #### 39",
        "leah = 32\nsister = 42\neaten = 35\nans = (leah + sister) - eaten\nprint(ans)",
    ),
    (
        "Jason had 20 lollipops. He gave Denny some lollipops. Now Jason has 12 lollipops. How many lollipops did Jason give to Denny?",
        "Jason started with 20 lollipops and has 12 left, so he gave Denny 20 - 12 = 8 lollipops. #### 8",
        "jason_initial = 20\njason_left = 12\nans = jason_initial - jason_left\nprint(ans)",
    ),
    (
        "Shawn has five toys. For Christmas, he got two toys each from his mom and dad. How many toys does he have now?",
        "Shawn started with 5 toys. He got 2 * 2 = 4 toys from his parents, so he now has 5 + 4 = 9 toys. #### 9",
        "toys_initial = 5\nfrom_parents = 2 * 2\nans = toys_initial + from_parents\nprint(ans)",
    ),
    (
        "There were nine computers in the server room. Five more computers were installed each day, from monday to thursday. How many computers are now in the server room?",
        "From Monday to Thursday is 4 days. At 5 computers per day, 4 * 5 = 20 computers were added, giving 9 + 20 = 29. #### 29",
        "computers_initial = 9\ndays = 4\nper_day = 5\nans = computers_initial + days * per_day\nprint(ans)",
    ),
    (
        "Michael had 58 golf balls. On tuesday, he lost 23 golf balls. On wednesday, he lost 2 more. How many golf balls did he have at the end of wednesday?",
        "Michael started with 58 golf balls, lost 23 on Tuesday (58 - 23 = 35), and lost 2 on Wednesday (35 - 2 = 33). #### 33",
        "golf_initial = 58\nlost_tuesday = 23\nlost_wednesday = 2\nans = golf_initial - lost_tuesday - lost_wednesday\nprint(ans)",
    ),
    (
        "Olivia has $23. She bought five bagels for $3 each. How much money does she have left?",
        "Five bagels at $3 each cost 5 * 3 = 15 dollars. Subtracting from $23 leaves 23 - 15 = 8 dollars. #### 8",
        "money_initial = 23\nbagels = 5\nprice_per_bagel = 3\nans = money_initial - bagels * price_per_bagel\nprint(ans)",
    ),
]

_CODE_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def build_cot_messages(question: str, num_shots: int = 8) -> list[dict[str, str]]:
    sys_msg = (
        "Solve the math word problem concisely step by step. "
        "End your response with '#### <number>' where <number> is the final numeric answer."
    )
    msgs: list[dict[str, str]] = [{"role": "system", "content": sys_msg}]
    for q, cot, _ in MATCHED_8_SHOT[: max(0, num_shots)]:
        msgs.append({"role": "user", "content": q})
        msgs.append({"role": "assistant", "content": cot})
    msgs.append({"role": "user", "content": question})
    return msgs


def build_thinking_cot_messages(question: str) -> list[dict[str, str]]:
    """Zero-shot prompt for Qwen3 native thinking mode (`enable_thinking=True`)."""
    return [
        {
            "role": "user",
            "content": (
                f"{question}\n\n"
                "Solve this math problem step by step and end your final answer with '#### <number>'."
            ),
        }
    ]


def build_pal_messages(question: str, num_shots: int = 8) -> list[dict[str, str]]:
    sys_msg = (
        "Solve the math word problem by writing a short Python program that computes and prints "
        "only the final numeric answer. Output valid Python code inside a ```python block, with no prose."
    )
    msgs: list[dict[str, str]] = [{"role": "system", "content": sys_msg}]
    for q, _, code in MATCHED_8_SHOT[: max(0, num_shots)]:
        msgs.append({"role": "user", "content": q})
        msgs.append({"role": "assistant", "content": f"```python\n{code}\n```"})
    msgs.append({"role": "user", "content": question})
    return msgs


def build_pal_zeroshot_messages(question: str) -> list[dict[str, str]]:
    """Zero-shot PAL prompt (same system instruction as B2, no exemplars).

    Used for STaR Bootstrap SFT data and for sampling / evaluating fine-tuned rounds: after SFT the
    model has internalised the format, so the ~700-token 8-shot prefix is no longer needed.
    """
    return build_pal_messages(question, num_shots=0)


def build_function_call_messages(question: str, retrieved_signatures: list[str]) -> list[dict[str, str]]:
    sig_block = "\n".join(retrieved_signatures) if retrieved_signatures else "# (No matching library functions)"
    sys_msg = (
        "You have access to the verified Python math functions below.\n"
        "- If one of the functions exactly computes the answer to the word problem, output ONLY a single "
        "Python function call inside a ```python block passing the numbers from the question "
        "(for example: `op_...(p0=..., p1=...)`).\n"
        "- If no listed function fits, write a concise Python program (with brief `#` step comments) "
        "that computes and prints the numeric answer inside a ```python block.\n\n"
        f"Available functions:\n{sig_block}"
    )
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": question},
    ]


def build_plan_pal_no_library_messages(question: str) -> list[dict[str, str]]:
    """Matched No-Library Plan-PAL control prompt: identical `# Plan:` + concise Python structure
    as `build_plan_gated_library_messages`, with zero library menu or `# Mode: call|code` tag."""
    sys_msg = (
        "Solve the math word problem inside a ```python block using this exact structure:\n"
        "1. Line 1: `# Plan: <brief 1-line mathematical plan>`\n"
        "2. Write concise Python statements that compute and `print(...)` the numeric answer."
    )
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": question},
    ]


def build_plan_gated_library_messages(question: str, menu_signatures: list[str]) -> list[dict[str, str]]:
    """Prompt for Plan-PAL/4d Plan-Gated Canonical Library:
    Static prefix-cacheable function menu + 1-line `# Plan:` + calibrated `# Mode: call|code` switch."""
    sig_block = "\n".join(menu_signatures) if menu_signatures else "# (No active library functions)"
    sys_msg = (
        "Solve the math word problem inside a ```python block using this exact structure:\n"
        "1. Line 1: `# Plan: <brief 1-line mathematical plan>`\n"
        "2. Line 2: `# Mode: call` if an available function below exactly computes your plan, otherwise `# Mode: code`.\n"
        "3. Under `# Mode: call`, output `print(fn_name(arg1, arg2, ...))` matching the function's parameter order.\n"
        "   Under `# Mode: code`, write concise Python statements that compute and `print(...)` the numeric answer.\n\n"
        f"Available functions:\n{sig_block}"
    )
    return [
        {"role": "system", "content": sys_msg},
        {"role": "user", "content": question},
    ]


def extract_python_code(model_output: str) -> str:
    """Extract executable Python code or function call from raw SLM generation."""
    if not model_output:
        return ""
    text = model_output
    if "</think>" in text:
        text = text.split("</think>")[-1]
    elif "<think>" in text:
        return ""
    text = text.strip()

    fences = _CODE_FENCE_RE.findall(text)
    if fences:
        return fences[0].strip()

    if text.startswith("```"):
        lines = text.splitlines()[1:]
        cleaned = [ln for ln in lines if not ln.strip().startswith("```")]
        return "\n".join(cleaned).strip()

    return text

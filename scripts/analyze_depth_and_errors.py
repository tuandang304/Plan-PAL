"""Reasoning-depth stratification, outcome decomposition, library-variant evaluation, and complementarity analysis."""
import json, sys, collections, statistics as st
import pyarrow as pa

PRED = sys.argv[1]   # phase5_test_3seed/predictions
ARROW = sys.argv[2]  # gsm8k-test.arrow
OUT = sys.argv[3]
SEEDS = ["42", "123", "456"]

def load(name):
    return {r["uid"]: r for r in map(json.loads, open(f"{PRED}/{name}"))}

# gold rationale step count = non-empty lines before '####' (standard GSM8K proxy)
with pa.memory_map(ARROW) as src:
    try:
        tbl = pa.ipc.open_stream(src).read_all()
    except pa.ArrowInvalid:
        tbl = pa.ipc.open_file(src).read_all()
answers = tbl.column("answer").to_pylist()
steps = {f"gsm8k_test_{i:04d}": len([l for l in a.split("####")[0].strip().split("\n") if l.strip()])
         for i, a in enumerate(answers)}
assert len(steps) == 1319

def bucket(n):
    return "2" if n <= 2 else ("6+" if n >= 6 else str(n))
BUCKETS = ["2", "3", "4", "5", "6+"]

methods = {
    "Few-Shot CoT": ["base_b1_cot_gsm8k_test_greedy.jsonl"],
    "Few-Shot PAL": ["base_b2_pal_gsm8k_test_greedy.jsonl"],
    "Zero-Shot PAL": ["base_base_0shot_gsm8k_test_greedy.jsonl"],
    "Iterative STaR-PAL": [f"s{s}_star_r2_gsm8k_test_greedy.jsonl" for s in SEEDS],
    "Plan-PAL": [f"s{s}_nolib_gsm8k_test_greedy.jsonl" for s in SEEDS],
}
res = {"step_counts": dict(collections.Counter(bucket(v) for v in steps.values())), "by_steps": {}}
for m, files in methods.items():
    runs = [load(f) for f in files]
    for r in runs:
        assert set(r) == set(steps), m
    row = {}
    for b in BUCKETS:
        uids = [u for u in steps if bucket(steps[u]) == b]
        row[b] = round(100 * st.mean(st.mean(float(bool(r[u]["correct"])) for r in runs) for u in uids), 2)
    res["by_steps"][m] = row

# Plan-PAL outcome decomposition (per seed, then mean)
def outcome(r):
    if not r["used_error_fallback"]:
        return "S1 accepted, correct" if r["correct"] else "S1 accepted, wrong"
    reason = r["stage1_fail_reason"] or ""
    kind = "domain" if reason.startswith("domain_negative") or reason.startswith("domain_non_integer") else "exec"
    if r["correct"]:
        return f"S2 ({kind}) correct"
    return f"S2 ({kind}) {'wrong' if r['exec_valid'] else 'invalid'}"

dec, reasons = collections.defaultdict(list), collections.Counter()
for s in SEEDS:
    r = load(f"s{s}_nolib_gsm8k_test_greedy.jsonl")
    c = collections.Counter(outcome(x) for x in r.values())
    reasons.update(x["stage1_fail_reason"] for x in r.values() if x["used_error_fallback"])
    for k in set(dec) | set(c):
        dec[k].append(c.get(k, 0))
    for k in dec:
        dec[k] += [0] * (SEEDS.index(s) + 1 - len(dec[k]))
res["planpal_outcomes_counts_per_seed"] = dict(dec)
res["planpal_outcomes_pct_mean"] = {k: round(100 * st.mean(v) / 1319, 2) for k, v in dec.items()}
res["stage1_fail_reasons_3seed_total"] = dict(reasons)
total = {k: sum(v) for k, v in dec.items()}
assert sum(total.values()) == 3 * 1319

# Library-augmented variant (dropped from the method): held-out test greedy + reuse
lib = {}
for split in ["gsm8k_test", "gsmsym_main_heldout", "gsmsym_p1", "gsmsym_p2"]:
    accs, reuse = [], []
    for s in SEEDS:
        r = list(load(f"s{s}_p4d_{split}_greedy.jsonl").values())
        accs.append(100 * st.mean(float(bool(x["correct"])) for x in r))
        reuse.append(100 * st.mean(float(bool(x.get("reused_library"))) for x in r))
    lib[split] = {"mean": round(st.mean(accs), 2), "sd": round(st.stdev(accs), 2),
                  "per_seed": [round(a, 2) for a in accs], "reuse_pct_mean": round(st.mean(reuse), 2)}
res["library_variant_test"] = lib

# Complementarity of Plan-PAL (seed-majority) and frozen Zero-Shot PAL
zs = load("base_base_0shot_gsm8k_test_greedy.jsonl")
pp = [load(f"s{s}_nolib_gsm8k_test_greedy.jsonl") for s in SEEDS]
maj = {u: sum(bool(r[u]["correct"]) for r in pp) >= 2 for u in zs}
both = sum(maj[u] and zs[u]["correct"] for u in zs); only_pp = sum(maj[u] and not zs[u]["correct"] for u in zs)
only_zs = sum(zs[u]["correct"] and not maj[u] for u in zs)
res["complementarity"] = {"both": both, "only_planpal_maj": only_pp, "only_zeroshot": only_zs,
                          "neither": 1319 - both - only_pp - only_zs,
                          "oracle_union_pct": round(100 * (both + only_pp + only_zs) / 1319, 2)}

json.dump(res, open(OUT, "w"), indent=1)
print(json.dumps(res, indent=1))

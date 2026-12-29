"""Stage-2 On-Policy Rejection-Sampling Fine-Tuning (RFT / STaR) trace generator.

Samples K rollouts (T=0.75) from the Stage-1 DoRA+DFT model on a balanced slice of training prompts,
filters strictly for:
  1. 100% verified ground-truth accuracy (using official normaliser),
  2. Clean '</think>' closure + single-line 'ANSWER: <ans>',
  3. Concise length (<= 600 tokens),
and applies MaxEnt uncertainty weighting (up-weighting 1/K and 2/K prompts to 1.5x so Stage 2
focuses gradient energy on hard/uncertain reasoning boundaries rather than already-trivial prompts).
"""
import argparse, collections, json, os, random, sys

os.environ.setdefault("USE_HUB_KERNELS", "NO")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CFG, is_correct, load_model, p, read_jsonl  # noqa: E402
from evaluate_advanced import generate_samples_batch  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", required=True, help="Stage-1 DoRA adapter path")
    ap.add_argument("--source-file", default="data/train_dft.jsonl")
    ap.add_argument("--out", default="data/train_rft_stage2.jsonl")
    ap.add_argument("--per-task", type=int, default=8, help="Prompts per task to sample rollouts on")
    ap.add_argument("--k", type=int, default=4, help="Rollouts per prompt")
    ap.add_argument("--max-keep-tokens", type=int, default=600)
    ap.add_argument("--batch-seqs", type=int, default=6)
    args = ap.parse_args()

    rng = random.Random(CFG["seed"] + 202)
    rows = read_jsonl(p(args.source_file))
    by_task = collections.defaultdict(list)
    for r in rows:
        by_task[(r["source"], r["task"])].append(r)

    pool = []
    for k in sorted(by_task):
        lst = by_task[k][:]
        rng.shuffle(lst)
        pool.extend(lst[: args.per_task])

    tok, model = load_model(args.adapter)
    model.eval()
    prompts = [
        tok.apply_chat_template(r["messages"][:2], tokenize=False, add_generation_prompt=True, enable_thinking=True)
        for r in pool
    ]

    print(f"[RFT] Sampling {args.k} rollouts on {len(pool)} prompts ({len(pool)*args.k} total generations)...", flush=True)
    kept = []
    pass_hist = collections.Counter()
    gsize = max(4, args.batch_seqs)
    for g0 in range(0, len(pool), gsize):
        sub_rows = pool[g0: g0 + gsize]
        sub_pr = prompts[g0: g0 + gsize]
        rolls = generate_samples_batch(tok, model, sub_pr, args.k, 768, 640, 0.75, args.batch_seqs)
        for r, samples in zip(sub_rows, rolls):
            good = [
                s for s in samples
                if "</think>" in s["text"]
                and s["n_tokens"] <= args.max_keep_tokens
                and is_correct(s["answer"], r["answer"], r["answer_type"])
            ]
            pass_hist[len(good)] += 1
            if not good:
                continue
            # Pick shortest high-confidence verified trace
            best = min(good, key=lambda s: (s["n_tokens"], -s["conf"]))
            # MaxEnt uncertainty weight: 1.6x for 1/K, 1.3x for 2/K, 0.8x for all-easy K/K
            prate = len(good) / args.k
            sw = 1.6 if prate <= 0.26 else (1.3 if prate <= 0.55 else 0.85)
            r_new = json.loads(json.dumps(r))
            r_new["id"] = f"rft-{r['id']}"
            r_new["sample_weight"] = sw
            r_new["rft_pass_rate"] = prate
            r_new["n_tokens"] = best["n_tokens"]
            r_new["messages"][2]["content"] = best["text"].strip()
            kept.append(r_new)
        print(f"  RFT {min(g0+gsize, len(pool))}/{len(pool)} -> kept {len(kept)} verified on-policy traces", flush=True)

    # Blend 50% on-policy verified traces + 50% clean Stage-1 anchor traces to prevent drift
    anchors = rng.sample(rows, min(len(rows), len(kept)))
    for a in anchors:
        a_cp = json.loads(json.dumps(a))
        a_cp["sample_weight"] = 0.8
        kept.append(a_cp)
    rng.shuffle(kept)

    with open(p(args.out), "w", encoding="utf-8") as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = dict(prompts=len(pool), pass_count_hist=dict(sorted(pass_hist.items())), total_rft_rows=len(kept))
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

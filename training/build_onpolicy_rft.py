"""Pure On-Policy Concise Rejection-Sampling Fine-Tuning (RFT / STaR) Corpus Builder.

Why this solves the 'textbook SFT vs native <think>' trade-off:
  - Generates K rollouts directly from Qwen3-1.7B (with light 0.25 dft_v2 format prior) in native
    enable_thinking=True mode across all 22 legal training tasks (kit + procedural_step + ood_aptitude;
    ZERO held-out unseen tasks, ZERO validation/test prompts).
  - Keeps ONLY rollouts that:
      (a) close </think> naturally within <= max_keep_tokens (default 640), AND
      (b) reach the 100% verified ground-truth answer.
  - Preserves 100% of Qwen3-1.7B's OWN native <think>...</think> reasoning tokens verbatim, while
    standardizing the post-</think> output to strictly '\\n\\nANSWER: <exact_clean_answer>'!
  - Applies MaxEnt uncertainty weighting (1.6x on hard 1/K prompts, 1.25x on 2/K, 0.85x on K/K).
"""
import argparse, collections, gc, json, os, random, re, sys, time

os.environ.setdefault("USE_HUB_KERNELS", "NO")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CFG, extract_answer, is_correct, load_model, p, read_jsonl  # noqa: E402
from evaluate_advanced import make_budget_processor  # noqa: E402

THINK_BLOCK_RE = re.compile(r"<think>\s*(.*?)\s*</think>", re.DOTALL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-adapter", default="models/checkpoints/dft_v2/checkpoint-60")
    ap.add_argument("--lora-scale", type=float, default=0.25)
    ap.add_argument("--source", default="data/train_dft.jsonl")
    ap.add_argument("--out", default="data/train_onpolicy_rft.jsonl")
    ap.add_argument("--per-task", type=int, default=9, help="9 prompts x 22 tasks = 198 prompts")
    ap.add_argument("--k", type=int, default=3, help="Rollouts per prompt")
    ap.add_argument("--max-keep-tokens", type=int, default=640)
    ap.add_argument("--batch-seqs", type=int, default=6)
    args = ap.parse_args()

    import torch
    from transformers import LogitsProcessorList

    rng = random.Random(CFG["seed"] + 303)
    rows = read_jsonl(p(args.source))
    by_task = collections.defaultdict(list)
    for r in rows:
        by_task[(r["source"], r["task"])].append(r)

    pool = []
    for key in sorted(by_task):
        lst = by_task[key][:]
        rng.shuffle(lst)
        # Prioritize slightly richer kit puzzles alongside procedural & OOD tasks
        cap = args.per_task + (3 if key[0] == "kit" else 0)
        pool.extend(lst[:cap])

    tok, model = load_model(p(args.init_adapter) if args.init_adapter else None)
    if args.init_adapter and abs(args.lora_scale - 1.0) > 1e-6:
        for mod in model.modules():
            if hasattr(mod, "scaling") and isinstance(mod.scaling, dict):
                for k in mod.scaling:
                    mod.scaling[k] = mod.scaling[k] * args.lora_scale
    tok.padding_side = "left"
    model.eval()

    prompts = [
        tok.apply_chat_template(r["messages"][:2], tokenize=False, add_generation_prompt=True, enable_thinking=True)
        for r in pool
    ]
    order = sorted(range(len(pool)), key=lambda i: len(prompts[i]))
    pool = [pool[i] for i in order]
    prompts = [prompts[i] for i in order]

    out_path = p(args.out)
    kept = []
    pass_hist = collections.Counter()
    t0 = time.time()

    print(f"[On-Policy RFT] Sampling K={args.k} rollouts on {len(pool)} prompts ({len(pool)*args.k} gens)...", flush=True)
    # Process 2 prompts x K=3 = 6 sequences per GPU batch -> fast, minimal padding, ~2.1 GB VRAM!
    p_step = max(1, args.batch_seqs // args.k)
    with open(out_path, "w", encoding="utf-8") as f:
        for g0 in range(0, len(pool), p_step):
            sub_rows = pool[g0: g0 + p_step]
            sub_pr = [pr for pr in prompts[g0: g0 + p_step] for _ in range(args.k)]
            enc = tok(sub_pr, return_tensors="pt", padding=True).to(model.device)
            plen = enc["input_ids"].shape[1]
            proc = LogitsProcessorList([make_budget_processor(tok, plen, args.max_keep_tokens)])
            with torch.no_grad():
                seqs = model.generate(
                    **enc, max_new_tokens=args.max_keep_tokens + 48,
                    do_sample=True, temperature=0.70, top_p=0.95, top_k=20,
                    logits_processor=proc, pad_token_id=tok.pad_token_id,
                )[:, plen:]

            for r_i, r in enumerate(sub_rows):
                good_traces = []
                for k_i in range(args.k):
                    b_idx = r_i * args.k + k_i
                    cids = []
                    for tid in seqs[b_idx].tolist():
                        if tid == tok.eos_token_id:
                            cids.append(tid)
                            break
                        if tid != tok.pad_token_id:
                            cids.append(tid)
                    # Require natural </think> closure before budget cutoff
                    if len(cids) >= args.max_keep_tokens:
                        continue
                    raw_txt = tok.decode(cids, skip_special_tokens=False)
                    clean_txt = tok.decode(cids, skip_special_tokens=True)
                    pred = extract_answer(clean_txt)
                    # Also check if final line contains the exact answer inside a short sentence (e.g. "Zara is level 2.")
                    ok = is_correct(pred, r["answer"], r["answer_type"])
                    if not ok and pred:
                        toks_last = re.findall(r"[+-]?\d+(?:\.\d+)?|[A-Za-z]+(?:-[A-Za-z]+)*", pred)
                        if toks_last and is_correct(toks_last[-1], r["answer"], r["answer_type"]):
                            ok = True
                    if not ok:
                        continue
                    m_th = THINK_BLOCK_RE.search(raw_txt)
                    if not m_th:
                        continue
                    think_inner = m_th.group(1).strip()
                    if len(think_inner) < 30:
                        continue
                    good_traces.append((len(cids), think_inner))

                pass_hist[len(good_traces)] += 1
                if not good_traces:
                    continue
                # Choose shortest naturally-closed verified native <think> trace!
                best_len, best_think = min(good_traces, key=lambda x: x[0])
                prate = len(good_traces) / args.k
                sw = 1.6 if prate <= 0.35 else (1.25 if prate <= 0.70 else 0.85)
                r_out = dict(
                    id=f"onpol-{r['id']}",
                    source=r["source"],
                    task=r["task"],
                    family_split="train",
                    answer_type=r["answer_type"],
                    answer=r["answer"],
                    sample_weight=sw,
                    rft_pass_rate=round(prate, 2),
                    n_tokens=best_len,
                    messages=[
                        r["messages"][0],
                        r["messages"][1],
                        {"role": "assistant", "content": f"<think>\n{best_think}\n</think>\n\nANSWER: {r['answer']}"},
                    ],
                )
                kept.append(r_out)
                f.write(json.dumps(r_out, ensure_ascii=False) + "\n")
            f.flush()
            del enc, seqs
            if (g0 // p_step) % 8 == 0:
                gc.collect()
                torch.cuda.empty_cache()
                el = (time.time() - t0) / 60
                print(f"  [{min(g0+p_step, len(pool))}/{len(pool)}] {el:.1f} min | kept {len(kept)} pure on-policy traces", flush=True)

    summary = dict(
        total_prompts=len(pool),
        kept_onpolicy_rows=len(kept),
        solve_rate=round(len(kept) / max(1, len(pool)), 3),
        pass_hist=dict(sorted(pass_hist.items())),
        by_source=dict(collections.Counter(r["source"] for r in kept)),
    )
    json.dump(summary, open(p("data", "processed", "onpolicy_rft_summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

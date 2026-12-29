"""Crash-Proof, Round-Robin Balanced 8-Class + Public HF On-Policy RFT Corpus Builder.

Key Improvements:
  1. Incremental persistence to data/onpolicy_harvest_cache.jsonl (flushed after EVERY batch)
     so server restarts lose ZERO rollouts and resume automatically!
  2. Round-robin scheduling prioritizing previously under-sampled official classes FIRST
     (seating -> scheduling -> coding -> direction -> blood -> series -> arith -> calendar ->
     WildEval/ZebraLogic -> MiniMaxAI/SynLogic -> openai/gsm8k -> deepmind/aqua_rat) instead of
     sorting short series/calendar prompts ahead of long seating/scheduling CSPs.
  3. Blends pure on-policy verified <think> traces (weight 1.25..1.65) with strictly balanced
     L1 + L2 + L3 verified multi-step traces from train_master_s1.jsonl (45 per official class:
     15 L1 + 15 L2 + 15 L3, plus public HF & OOD traces at weight 0.50) so ALL 8 OFFICIAL
     CLASSES have >= 50-60 deep L1/L2/L3 training examples!
"""
import argparse, collections, gc, json, os, random, re, sys, time

os.environ.setdefault("USE_HUB_KERNELS", "NO")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_master_8class_corpus import OFFICIAL_8, norm_hash  # noqa: E402
from common import CFG, SYSTEM, extract_answer, is_correct, load_model, p, read_jsonl  # noqa: E402
from evaluate_advanced import make_budget_processor  # noqa: E402

THINK_BLOCK_RE = re.compile(r"<think>\s*(.*?)\s*</think>", re.DOTALL)


def load_wildeval_zebralogic_prompts(rng, limit=16):
    import pandas as pd
    fp = p("raw", "hf_datasets", "WildEval__ZebraLogic", "mc_mode", "test-00000-of-00001.parquet")
    df = pd.read_parquet(fp)
    df["size"] = df["id"].str.extract(r"lgp-test-(\dx\d)-")
    compact = df[df["size"].isin(["2x2", "2x3", "3x2", "3x3", "2x4", "3x4", "4x2", "4x3"])]
    idxs = list(range(len(compact)))
    rng.shuffle(idxs)
    out = []
    for i in idxs:
        if len(out) >= limit:
            break
        r = compact.iloc[i]
        ans = str(r["answer"]).strip()
        if not ans or len(ans) > 32 or "\n" in ans:
            continue
        q = f"{str(r['puzzle']).strip()}\n\n{str(r['question']).strip()} Answer with just the final answer."
        atype = "integer" if re.fullmatch(r"-?\d+", ans) else ("word" if " " not in ans else "text")
        out.append(dict(
            id=f"hf-zebralogic-{i:04d}",
            source="hf_zebralogic",
            task="zebra_grid_csp",
            family_split="train",
            answer_type=atype,
            answer=ans,
            messages=[
                {"role": "system", "content": SYSTEM},
                {"role": "user", "content": q},
                {"role": "assistant", "content": f"ANSWER: {ans}"},
            ],
        ))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default="models/adapters/rft_v3")
    ap.add_argument("--master-s1", default="data/train_master_s1.jsonl")
    ap.add_argument("--prev-rft", default="data/train_onpolicy_rft.jsonl")
    ap.add_argument("--cache", default="data/onpolicy_harvest_cache.jsonl")
    ap.add_argument("--out", default="data/train_master_rft_v4.jsonl")
    ap.add_argument("--target-onpol-per-class", type=int, default=9)
    ap.add_argument("--anchor-per-class", type=int, default=45, help="15 L1 + 15 L2 + 15 L3 per official class")
    ap.add_argument("--k", type=int, default=3)
    ap.add_argument("--max-keep-tokens", type=int, default=780)
    ap.add_argument("--batch-seqs", type=int, default=6)
    args = ap.parse_args()

    import torch
    from transformers import LogitsProcessorList

    rng = random.Random(CFG["seed"] + 606)
    master = read_jsonl(p(args.master_s1))
    prev = read_jsonl(p(args.prev_rft)) if os.path.exists(p(args.prev_rft)) else []

    cache_path = p(args.cache)
    attempted_hashes = set()
    cached_kept = []
    if os.path.exists(cache_path):
        for l in open(cache_path, encoding="utf-8"):
            if not l.strip():
                continue
            rec = json.loads(l)
            attempted_hashes.add(rec["qhash"])
            if rec.get("row") is not None:
                cached_kept.append(rec["row"])

    onpol_rows = list(prev) + cached_kept
    used_q = {norm_hash(r["messages"][1]["content"]) for r in onpol_rows} | attempted_hashes
    kit_onpol_counts = collections.Counter(r["task"] for r in onpol_rows if r["source"] == "kit")
    print(f"Resumed with {len(cached_kept)} cached traces | 8-class onpol={dict(sorted(kit_onpol_counts.items()))}", flush=True)

    # Priority order: starved official classes FIRST, then HF datasets
    priority_fams = ["seating", "scheduling", "coding", "direction", "series", "blood", "arith", "calendar"]
    buckets = collections.defaultdict(list)
    for r in master:
        qh = norm_hash(r["messages"][1]["content"])
        if qh in used_q:
            continue
        if r["source"] == "kit":
            need = max(0, args.target_onpol_per_class - kit_onpol_counts[r["task"]])
            if need > 0 and len(buckets[f"kit/{r['task']}"]) < max(6, need * 2):
                buckets[f"kit/{r['task']}"].append(r)
        elif r["source"].startswith("hf_"):
            key = f"{r['source']}/{r['task']}"
            if len(buckets[key]) < 6:
                buckets[key].append(r)

    for zr in load_wildeval_zebralogic_prompts(rng, limit=10):
        if norm_hash(zr["messages"][1]["content"]) not in used_q:
            buckets["hf_zebralogic/zebra_grid_csp"].append(zr)

    for k in buckets:
        rng.shuffle(buckets[k])

    # Round-robin interleave across buckets so EVERY starved class gets rollouts immediately!
    ordered_keys = [f"kit/{f}" for f in priority_fams if buckets.get(f"kit/{f}")] + [
        k for k in sorted(buckets) if not k.startswith("kit/")
    ]
    queue = []
    max_len_b = max((len(buckets[k]) for k in ordered_keys), default=0)
    for i in range(max_len_b):
        for k in ordered_keys:
            if i < len(buckets[k]):
                queue.append(buckets[k][i])

    if queue:
        tok, model = load_model(p(args.adapter))
        tok.padding_side = "left"
        model.eval()
        prompts = [
            tok.apply_chat_template(r["messages"][:2], tokenize=False, add_generation_prompt=True, enable_thinking=True)
            for r in queue
        ]
        print(f"[Round-Robin 8-Class RFT] Harvesting K={args.k} on {len(queue)} prompts (crash-proof incremental)...", flush=True)
        p_step = max(1, args.batch_seqs // args.k)
        t0 = time.time()
        newly_kept = 0
        with open(cache_path, "a", encoding="utf-8") as cf:
            for g0 in range(0, len(queue), p_step):
                sub_rows = queue[g0: g0 + p_step]
                active_rows, active_pr = [], []
                for idx_local, r in enumerate(sub_rows):
                    if r["source"] == "kit" and kit_onpol_counts[r["task"]] >= args.target_onpol_per_class:
                        continue
                    active_rows.append(r)
                    pr = prompts[g0 + idx_local]
                    active_pr.extend([pr] * args.k)
                if not active_rows:
                    continue

                enc = tok(active_pr, return_tensors="pt", padding=True).to(model.device)
                plen = enc["input_ids"].shape[1]
                proc = LogitsProcessorList([make_budget_processor(tok, plen, args.max_keep_tokens)])
                with torch.no_grad():
                    seqs = model.generate(
                        **enc, max_new_tokens=args.max_keep_tokens + 48,
                        do_sample=True, temperature=0.68, top_p=0.95, top_k=20,
                        logits_processor=proc, pad_token_id=tok.pad_token_id,
                    )[:, plen:]

                for r_i, r in enumerate(active_rows):
                    qh = norm_hash(r["messages"][1]["content"])
                    good = []
                    for k_i in range(args.k):
                        b_idx = r_i * args.k + k_i
                        cids = []
                        for tid in seqs[b_idx].tolist():
                            if tid == tok.eos_token_id:
                                cids.append(tid)
                                break
                            if tid != tok.pad_token_id:
                                cids.append(tid)
                        if len(cids) >= args.max_keep_tokens:
                            continue
                        raw_txt = tok.decode(cids, skip_special_tokens=False)
                        clean_txt = tok.decode(cids, skip_special_tokens=True)
                        pred = extract_answer(clean_txt)
                        if not is_correct(pred, r["answer"], r["answer_type"]):
                            continue
                        m_th = THINK_BLOCK_RE.search(raw_txt)
                        if not m_th or len(m_th.group(1).strip()) < 30:
                            continue
                        good.append((len(cids), m_th.group(1).strip()))

                    if good:
                        best_len, best_think = min(good, key=lambda x: x[0])
                        prate = len(good) / args.k
                        sw = 1.65 if prate <= 0.35 else (1.30 if prate <= 0.70 else 0.95)
                        r_out = dict(
                            id=f"onpol4-{r['id']}",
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
                        onpol_rows.append(r_out)
                        used_q.add(qh)
                        newly_kept += 1
                        if r["source"] == "kit":
                            kit_onpol_counts[r["task"]] += 1
                        cf.write(json.dumps({"qhash": qh, "row": r_out}, ensure_ascii=False) + "\n")
                    else:
                        cf.write(json.dumps({"qhash": qh, "row": None}) + "\n")
                cf.flush()
                del enc, seqs
                if (g0 // p_step) % 4 == 0:
                    gc.collect()
                    torch.cuda.empty_cache()
                    el = (time.time() - t0) / 60
                    print(f"  [{min(g0+p_step, len(queue))}/{len(queue)}] {el:.1f}m | +{newly_kept} | 8-class={dict(sorted(kit_onpol_counts.items()))}", flush=True)

    # Assemble deeply balanced final training set:
    # 1. All pure on-policy verified <think> rows (weight 0.95..1.65)
    # 2. Strictly balanced L1 + L2 + L3 official 8-class rows (45 per class = 15 L1 + 15 L2 + 15 L3 = 360 rows)
    # 3. Permissive public HF rows (GSM8K + AQuA-RAT + SynLogic = 150 rows) & custom OOD aptitude (100 rows)
    final_rows = list(onpol_rows)
    final_q = {norm_hash(r["messages"][1]["content"]) for r in final_rows}
    per_diff = max(1, args.anchor_per_class // 3)

    by_fam_diff = collections.defaultdict(list)
    by_hf_src = collections.defaultdict(list)
    ood_pool = []
    for r in master:
        if norm_hash(r["messages"][1]["content"]) in final_q:
            continue
        if r["source"] == "kit":
            by_fam_diff[(r["task"], r.get("difficulty", 2))].append(r)
        elif r["source"].startswith("hf_"):
            by_hf_src[r["source"]].append(r)
        else:
            ood_pool.append(r)

    for fam in OFFICIAL_8:
        for d in [1, 2, 3]:
            cands = by_fam_diff[(fam, d)][:]
            rng.shuffle(cands)
            for r in cands[:per_diff]:
                rc = json.loads(json.dumps(r))
                rc["sample_weight"] = 0.50
                final_rows.append(rc)

    for hsrc in sorted(by_hf_src):
        cands = by_hf_src[hsrc][:]
        rng.shuffle(cands)
        for r in cands[:50]:
            rc = json.loads(json.dumps(r))
            rc["sample_weight"] = 0.50
            final_rows.append(rc)

    rng.shuffle(ood_pool)
    for r in ood_pool[:100]:
        rc = json.loads(json.dumps(r))
        rc["sample_weight"] = 0.50
        final_rows.append(rc)

    rng.shuffle(final_rows)
    with open(p(args.out), "w", encoding="utf-8") as f:
        for r in final_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    final_kit = collections.Counter(r["task"] for r in final_rows if r["source"] == "kit")
    summary = dict(
        total_rows=len(final_rows),
        pure_onpolicy_rows=len(onpol_rows),
        official_8_onpolicy_counts=dict(sorted(kit_onpol_counts.items())),
        official_8_total_counts=dict(sorted(final_kit.items())),
        by_source=dict(collections.Counter(r["source"] for r in final_rows)),
        n_distinct_tasks=len({(r["source"], r["task"]) for r in final_rows}),
    )
    json.dump(summary, open(p("data", "processed", "train_master_rft_v4_summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

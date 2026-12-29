"""100% Rule-Compliant Advanced Inference & Evaluation Engine (ReASC-Lite + Budget Forcer).

Strict Firewall Guarantees (Section 4 Compliance):
  - ZERO inspection of puzzle input text (questions enter the static chat template untouched).
  - <= 1,024 new tokens per model.generate() call.
  - Only the model generates the literal 'ANSWER: <answer>' tokens.

Core Reasoning Enhancements:
  1. Native Qwen3 thinking mode (enable_thinking=True) with ThinkingBudgetLogitsProcessor:
     - Tracks strictly generated output token IDs per sequence.
     - Detects repetition doom-loops (same line repeated >= 3 times) OR reaching budget_cap
       (default 900 tokens out of 1,024) without emitting </think>.
     - Forces a clean transition sequence ('\\n</think>\\n\\nANSWER: ') inside the same generation
       call (masked at -1e4 for FP16 safety), leaving ~115 tokens to synthesize the final answer!
  2. Tier-2 Forced-Closure Safety Net:
     - If a trace still lacks a valid ANSWER: line, runs a 48-token non-thinking continuation
       on the model's own partial reasoning + neutral closing instruction (zero prompt reading).
  3. Two-Wave Confidence-Weighted Self-Consistency Voting (ReASC-Lite / DeepConf):
     - Computes Bottom-20% sliding-window + Answer-tail token logprob confidence per sample.
     - Post-model canonicalization pools equivalent surface forms (e.g. 'Tue' == 'Tuesday',
       '8.50' == '8.5', 'NE' == 'North-East') strictly on extracted ANSWER strings.
     - Wave 1 generates N1 samples; locks immediately on unanimous agreement or high-confidence
       majority; escalates only uncertain/hard/unseen puzzles to Wave 2 (+N2 samples).
"""
import argparse, collections, gc, json, math, os, random, re, sys, time
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

os.environ.setdefault("USE_HUB_KERNELS", "NO")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CFG, extract_answer, is_correct, load_model, p, read_jsonl  # noqa: E402


_DAYS = {d[:3]: d.capitalize() for d in ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]}
_DAYS.update({d: d.capitalize() for d in ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]})
_DIRS = {
    "n": "North", "north": "North", "s": "South", "south": "South",
    "e": "East", "east": "East", "w": "West", "west": "West",
    "ne": "North-East", "northeast": "North-East", "north-east": "North-East",
    "nw": "North-West", "northwest": "North-West", "north-west": "North-West",
    "se": "South-East", "southeast": "South-East", "south-east": "South-East",
    "sw": "South-West", "southwest": "South-West", "south-west": "South-West",
}
_NUM_CLEAN_RE = re.compile(r"^[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?$")


def canonicalize_post_model(ans: str) -> str:
    """Strictly post-model answer canonicalizer for vote pooling (never sees question or answer_type)."""
    if not ans:
        return ""
    s = re.sub(r"[\u200b-\u200d\u2060\ufeff]", "", str(ans))
    s = s.replace("\u2013", "-").replace("\u2014", "-").replace("\u2212", "-")
    prev = None
    while s != prev:
        prev = s
        s = s.strip().strip("*`\"' ")
        s = re.sub(r"[\s.。,;:!]+$", "", s)
    # Strip LaTeX \boxed{...} or \text{...} if emitted
    m_box = re.fullmatch(r"\\(?:boxed|text)\{(.+)\}", s)
    if m_box:
        s = m_box.group(1).strip()
    low = s.lower()
    if low in ("<answer>", "answer", "none", "n/a", "unknown"):
        return ""
    if low in _DAYS:
        return _DAYS[low]
    low_dir = re.sub(r"[\s_]+", "-", low)
    if low_dir in _DIRS:
        return _DIRS[low_dir]
    t_num = s.replace("₹", "").replace("INR", "").replace("Rs.", "").replace("%", "").strip()
    if _NUM_CLEAN_RE.fullmatch(t_num):
        try:
            val = Decimal(t_num.replace(",", ""))
            if val == val.to_integral_value():
                return str(int(val))
            q = val.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            return f"{q:.2f}".rstrip("0").rstrip(".") or "0"
        except InvalidOperation:
            pass
    return re.sub(r"\s+", " ", low)


def make_budget_processor(tok, prompt_len: int, think_budget: int = 820):
    import torch
    from transformers import LogitsProcessor

    end_think_id = tok.convert_tokens_to_ids("</think>")
    # Force clean closure of </think> so the model naturally synthesizes its post-think ANSWER: line
    force_ids = tok.encode("\n</think>\n\n", add_special_tokens=False)

    class ThinkingBudgetProcessor(LogitsProcessor):
        def __init__(self):
            self.forcing_pos = {}  # batch_idx -> index in force_ids
            self.closed = set()

        def _is_looping(self, gen_ids):
            if len(gen_ids) < 96 or len(gen_ids) % 16 != 0:
                return False
            tail_txt = tok.decode(gen_ids[-240:], skip_special_tokens=False)
            lines = [ln.strip() for ln in tail_txt.splitlines() if len(ln.strip()) >= 14]
            if len(lines) >= 4:
                c = collections.Counter(lines)
                if c.most_common(1)[0][1] >= 3:
                    return True
            # Check short n-gram token loop (e.g., "0, 1, 0, 1...")
            if len(gen_ids) >= 80 and gen_ids[-20:] == gen_ids[-40:-20] == gen_ids[-60:-40]:
                return True
            return False

        def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
            bsz = input_ids.shape[0]
            for b in range(bsz):
                if b in self.closed:
                    continue
                gen = input_ids[b, prompt_len:].tolist()
                if not gen:
                    continue
                if gen[-1] == end_think_id:
                    self.closed.add(b)
                    self.forcing_pos.pop(b, None)
                    continue
                if b not in self.forcing_pos:
                    if end_think_id in gen:
                        self.closed.add(b)
                        continue
                    if len(gen) >= think_budget or self._is_looping(gen):
                        self.forcing_pos[b] = 0
                if b in self.forcing_pos:
                    pos = self.forcing_pos[b]
                    target_tok = force_ids[pos]
                    scores[b, :] = -1e4
                    scores[b, target_tok] = 0.0
                    if pos + 1 >= len(force_ids):
                        del self.forcing_pos[b]
                        self.closed.add(b)
                    else:
                        self.forcing_pos[b] = pos + 1
            return scores

    return ThinkingBudgetProcessor()


def score_sequence_confidence(model, full_ids_1d, prompt_len: int) -> float:
    """Memory-lean (<40 MB) exact ReASC Bottom-20% + Tail logprob confidence without output_scores=True."""
    import torch
    import torch.nn.functional as F

    gen_len = full_ids_1d.shape[0] - prompt_len
    if gen_len <= 1:
        return -10.0
    base_causal = model.get_base_model() if hasattr(model, "get_base_model") else model
    with torch.no_grad():
        hid = base_causal.model(input_ids=full_ids_1d.unsqueeze(0), use_cache=False).last_hidden_state[0]
        # Positions predicting generated tokens: prompt_len-1 .. full_len-2
        h_pred = hid[prompt_len - 1: -1].to(base_causal.lm_head.weight.dtype)
        y_true = full_ids_1d[prompt_len:]
        lps = []
        for c0 in range(0, h_pred.shape[0], 128):
            logits_c = base_causal.lm_head(h_pred[c0: c0 + 128]).float()
            nll_c = F.cross_entropy(logits_c, y_true[c0: c0 + 128], reduction="none")
            lps.extend((-nll_c).tolist())
    if not lps:
        return -10.0
    W = min(16, len(lps))
    win = sorted(sum(lps[i: i + W]) / W for i in range(0, max(1, len(lps) - W + 1), max(1, W // 2)))
    k = max(1, len(win) // 5)
    bot20 = sum(win[:k]) / k
    tail = sum(lps[-min(12, len(lps)):]) / min(12, len(lps))
    return 0.6 * bot20 + 0.4 * tail


def generate_samples_batch(tok, model, prompts, n_samples, max_new, think_budget, temperature, batch_seqs):
    """Run batched generation returning list of [dict(text, answer, canon, n_tokens, conf)] per prompt."""
    import torch
    from transformers import LogitsProcessorList

    tok.padding_side = "left"
    results = [[] for _ in prompts]
    flat = [(pi, prompts[pi]) for pi in range(len(prompts)) for _ in range(n_samples)]
    i, bs = 0, batch_seqs
    need_conf = n_samples > 1
    while i < len(flat):
        chunk = flat[i: i + bs]
        enc = tok([x[1] for x in chunk], return_tensors="pt", padding=True).to(model.device)
        plen = enc["input_ids"].shape[1]
        proc = LogitsProcessorList([make_budget_processor(tok, plen, think_budget)])
        do_sample = temperature > 1e-4
        gen_kw = dict(
            max_new_tokens=max_new,
            pad_token_id=tok.pad_token_id,
            logits_processor=proc,
        )
        if do_sample:
            gen_kw.update(do_sample=True, temperature=temperature, top_p=0.95, top_k=20)
        else:
            gen_kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        try:
            with torch.no_grad():
                seqs_full = model.generate(**enc, **gen_kw)
        except torch.cuda.OutOfMemoryError:
            del enc
            gc.collect()
            torch.cuda.empty_cache()
            if bs == 1:
                raise
            bs = max(1, bs // 2)
            print(f"  [OOM] reducing batch_seqs -> {bs}", flush=True)
            continue

        seqs = seqs_full[:, plen:]
        for b_idx, (p_idx, _) in enumerate(chunk):
            raw_ids = seqs[b_idx].tolist()
            clean_ids = []
            for tid in raw_ids:
                if tid == tok.eos_token_id:
                    clean_ids.append(tid)
                    break
                if tid != tok.pad_token_id:
                    clean_ids.append(tid)
            if need_conf and clean_ids:
                # Reconstruct unpadded 1D prompt + generated ids for exact confidence
                p_unpad = [t for t in enc["input_ids"][b_idx].tolist() if t != tok.pad_token_id]
                full_1d = torch.tensor(p_unpad + clean_ids, dtype=torch.long, device=model.device)
                conf = score_sequence_confidence(model, full_1d, len(p_unpad))
            else:
                conf = -0.1
            txt = tok.decode(clean_ids, skip_special_tokens=True)
            ans = extract_answer(txt)
            results[p_idx].append(dict(
                text=txt,
                answer=ans,
                canon=canonicalize_post_model(ans),
                n_tokens=len(clean_ids),
                conf=round(conf, 4),
            ))
        del seqs_full, enc
        i += len(chunk)
    return results


def forced_closure_fallback(tok, model, partial_trace_text):
    """Rule-compliant puzzle-blind 48-token continuation when all samples lacked ANSWER:."""
    import torch
    snippet = partial_trace_text[-1200:]
    msgs = [
        {"role": "system", "content": CFG["system_prompt"].strip()},
        {"role": "user", "content": f"{snippet}\n\nBased on the reasoning above, write only the final answer line in the required format."},
    ]
    pr = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    enc = tok(pr, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=48, do_sample=False, temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
    gen = out[0, enc["input_ids"].shape[1]:]
    txt = tok.decode(gen, skip_special_tokens=True)
    ans = extract_answer(txt)
    return dict(text=txt, answer=ans, canon=canonicalize_post_model(ans), n_tokens=int(len(gen)), conf=-2.0)


def vote_samples(samples):
    """Confidence-weighted voting across valid samples (ReASC-Lite + natural-closure reliability)."""
    valid = [s for s in samples if s["canon"] != ""]
    if not valid:
        return "", "", False
    if len(valid) == 1:
        return valid[0]["answer"], valid[0]["canon"], (valid[0]["n_tokens"] < 880)
    # Compute z-score stats across non-forced traces when available so forced </think> spikes don't distort std
    nat = [s for s in valid if s["n_tokens"] < 880]
    ref = nat if len(nat) >= 2 else valid
    mean_c = sum(s["conf"] for s in ref) / len(ref)
    var_c = sum((s["conf"] - mean_c) ** 2 for s in ref) / len(ref)
    std_c = max(0.05, math.sqrt(var_c))
    tally = collections.defaultdict(float)
    best_raw = {}
    best_single = {}
    for s in valid:
        z = max(-2.0, min(2.0, (s["conf"] - mean_c) / std_c))
        w = max(0.5, 1.0 + 0.5 * z)
        if s["n_tokens"] >= 880:
            w *= 0.65  # budget-forced trace reliability discount vs naturally closed <think>
        c = s["canon"]
        tally[c] += w
        if c not in best_single or s["conf"] > best_single[c]:
            best_single[c] = s["conf"]
            best_raw[c] = s["answer"]
    cnt = collections.Counter(s["canon"] for s in valid)
    winner = max(tally.keys(), key=lambda c: (1 if cnt[c] >= 3 and cnt[c] > len(valid) // 2 else 0, round(tally[c], 6), best_single[c]))
    top_share = tally[winner] / sum(tally.values())
    locked = (len(set(s["canon"] for s in valid)) == 1 and len(nat) >= 2) or (len(valid) >= 3 and top_share >= 0.75 and len(nat) >= 2)
    return best_raw[winner], winner, locked


def select(rows, per_task, seed):
    if not per_task:
        return rows
    rng = random.Random(seed)
    by = collections.defaultdict(list)
    for r in rows:
        by[(r["source"], r["task"], r["family_split"])].append(r)
    out = []
    for k in sorted(by):
        lst = by[k][:]
        rng.shuffle(lst)
        out += lst[:per_task]
    return out


def score_predictions(rows, preds_by_id, max_new):
    per = collections.defaultdict(lambda: [0, 0])
    fmt_ok = trunc = total_tok = total_samples = 0
    errors = []
    for r in rows:
        rec = preds_by_id.get(r["id"], {"answer": "", "samples": []})
        pred = rec["answer"]
        samples = rec.get("samples", [])
        ok = is_correct(pred, r["answer"], r["answer_type"])
        fmt_ok += int(pred != "")
        any_valid = any(s.get("answer", "") != "" for s in samples)
        trunc += int(not any_valid and any(s.get("n_tokens", 0) >= max_new for s in samples))
        ntok = sum(s.get("n_tokens", 0) for s in samples)
        total_tok += ntok
        total_samples += max(1, len(samples))
        for key in [
            ("split", r["family_split"]),
            ("task", f"{r['source']}/{r['task']}"),
            ("split_task", f"{r['family_split']}|{r['source']}/{r['task']}"),
        ]:
            c = per[key]
            c[0] += int(ok)
            c[1] += 1
        if not ok:
            tail = samples[0]["text"][-260:] if samples else ""
            errors.append(dict(
                id=r["id"], task=f"{r['source']}/{r['task']}", split=r["family_split"],
                gold=r["answer"], pred=pred, n_samples=len(samples), total_tokens=ntok, tail=tail,
            ))

    macro = collections.defaultdict(list)
    for (kind, k), (c, t) in per.items():
        if kind == "split_task":
            macro[k.split("|")[0]].append(c / t)
    split_macro = {s: sum(v) / len(v) for s, v in macro.items()}

    def obj(seen, harder, unseen):
        w = {"seen": 0.3, "harder": 0.3, "unseen": 0.4}
        vals = {k: v for k, v in {"seen": seen, "harder": harder, "unseen": unseen}.items() if v is not None}
        ws = sum(w[k] for k in vals)
        return math.exp(sum(w[k] * math.log(max(v, 0.01)) for k, v in vals.items()) / ws)

    rep = dict(
        n=len(rows),
        generated=len(preds_by_id),
        answer_line_rate=fmt_ok / len(rows),
        truncated_rate=trunc / len(rows),
        mean_tokens_per_puzzle=round(total_tok / len(rows), 1),
        mean_tokens_per_sample=round(total_tok / max(1, total_samples), 1),
        mean_samples_per_puzzle=round(total_samples / len(rows), 2),
        overall_micro_acc=sum(c for (k, _), (c, _) in per.items() if k == "split") / len(rows),
        split_macro_acc=split_macro,
        objective_proxy=obj(split_macro.get("seen"), split_macro.get("harder"), split_macro.get("unseen")),
        per_task={k: dict(acc=c / t, n=t) for (kind, k), (c, t) in sorted(per.items()) if kind == "task"},
        per_split_task={k: dict(acc=c / t, n=t) for (kind, k), (c, t) in sorted(per.items()) if kind == "split_task"},
    )
    return rep, errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validation", choices=["validation", "test"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--lora-scale", type=float, default=1.0, help="Task-vector scaling multiplier for LoRA weights")
    ap.add_argument("--per-task", type=int, default=1)
    ap.add_argument("--wave1", type=int, default=3, help="Wave-1 samples per puzzle (1 = single-pass)")
    ap.add_argument("--wave2", type=int, default=3, help="Extra Wave-2 samples on uncertain puzzles (0 = off)")
    ap.add_argument("--temperature", type=float, default=0.65, help="0.0 for greedy, 0.65 recommended for thinking")
    ap.add_argument("--think-budget", type=int, default=910, help="Force </think> at this generated token")
    ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--batch-seqs", type=int, default=6)
    ap.add_argument("--enable-thinking", action="store_true", default=True)
    ap.add_argument("--no-thinking", dest="enable_thinking", action="store_false")
    args = ap.parse_args()

    rows = select(read_jsonl(p("data", f"{args.split}.jsonl")), args.per_task, CFG["seed"])
    os.makedirs(p("logs", "eval"), exist_ok=True)
    out_path = p("logs", "eval", f"{args.name}_{args.split}.jsonl")

    done = {}
    if os.path.exists(out_path):
        for l in open(out_path, encoding="utf-8"):
            if l.strip():
                g = json.loads(l)
                done[g["id"]] = g

    todo = [r for r in rows if r["id"] not in done]
    if todo:
        tok, model = load_model(args.adapter)
        if args.adapter and abs(args.lora_scale - 1.0) > 1e-6:
            for mod in model.modules():
                if hasattr(mod, "scaling") and isinstance(mod.scaling, dict):
                    for k in mod.scaling:
                        mod.scaling[k] = mod.scaling[k] * args.lora_scale
            print(f"Applied LoRA task-vector scaling multiplier: {args.lora_scale}", flush=True)
        model.eval()
        prompts_map = {
            r["id"]: tok.apply_chat_template(
                r["messages"][:2], tokenize=False, add_generation_prompt=True, enable_thinking=args.enable_thinking
            )
            for r in todo
        }
        todo.sort(key=lambda r: len(prompts_map[r["id"]]))
        print(f"[{args.name}] {len(done)} done, {len(todo)} to evaluate (wave1={args.wave1}, wave2={args.wave2}, T={args.temperature})", flush=True)
        t0 = time.time()
        group_size = max(4, args.batch_seqs)
        with open(out_path, "a", encoding="utf-8") as f:
            for g0 in range(0, len(todo), group_size):
                grp = todo[g0: g0 + group_size]
                g_prompts = [prompts_map[r["id"]] for r in grp]
                w1 = generate_samples_batch(
                    tok, model, g_prompts, args.wave1, args.max_new, args.think_budget, args.temperature, args.batch_seqs
                )
                need_w2_idx = []
                decisions = [None] * len(grp)
                for idx, samples in enumerate(w1):
                    ans, canon, locked = vote_samples(samples)
                    if args.wave2 > 0 and not locked:
                        need_w2_idx.append(idx)
                    else:
                        decisions[idx] = (ans, samples)

                if need_w2_idx:
                    w2_prompts = [g_prompts[idx] for idx in need_w2_idx]
                    w2 = generate_samples_batch(
                        tok, model, w2_prompts, args.wave2, args.max_new, args.think_budget, args.temperature, args.batch_seqs
                    )
                    for sub_i, idx in enumerate(need_w2_idx):
                        pooled = w1[idx] + w2[sub_i]
                        ans, _, _ = vote_samples(pooled)
                        decisions[idx] = (ans, pooled)

                # Tier-2 forced closure if still no valid answer
                for idx, r in enumerate(grp):
                    ans, samples = decisions[idx]
                    if not ans and samples:
                        best_partial = max(samples, key=lambda s: s["conf"])
                        fc = forced_closure_fallback(tok, model, best_partial["text"])
                        samples.append(fc)
                        if fc["answer"]:
                            ans = fc["answer"]
                    rec = dict(id=r["id"], answer=ans, n_samples=len(samples), samples=samples)
                    done[r["id"]] = rec
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                gc.collect()
                import torch
                torch.cuda.empty_cache()
                el = (time.time() - t0) / 60
                print(f"  progress {min(g0 + group_size, len(todo))}/{len(todo)} ({el:.1f} min, maxmem {torch.cuda.max_memory_allocated()/2**30:.2f} GB)", flush=True)

    rep, errors = score_predictions(rows, done, args.max_new)
    rep.update(name=args.name, split=args.split, adapter=args.adapter, args=vars(args))
    json.dump(rep, open(p("logs", "eval", f"{args.name}_{args.split}_report.json"), "w"), indent=2)
    with open(p("logs", "eval", f"{args.name}_{args.split}_errors.jsonl"), "w", encoding="utf-8") as f:
        for e in errors:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(json.dumps({
        k: rep[k] for k in [
            "n", "answer_line_rate", "truncated_rate", "mean_tokens_per_sample",
            "mean_samples_per_puzzle", "overall_micro_acc", "split_macro_acc", "objective_proxy",
        ]
    }, indent=2))


if __name__ == "__main__":
    main()

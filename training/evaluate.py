"""Generate answers with the local model (base or base+LoRA) and score them.

  python training/evaluate.py --split validation --name baseline [--per-task 10]
  python training/evaluate.py --split test --name final --adapter models/final/adapter

Predictions are appended to logs/eval/<name>_<split>.jsonl, so an interrupted run resumes.
Scoring uses the organisers' normaliser for kit rows. The report is written to logs/eval/<name>_<split>_report.json.
"""
import argparse, collections, json, math, os, random, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CFG, build_prompt, extract_answer, is_correct, load_model, p, read_jsonl  # noqa: E402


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


def generate(rows, tok, model, out_path, batch, max_new):
    import torch
    from transformers import StoppingCriteria, StoppingCriteriaList
    done = set()
    if os.path.exists(out_path):
        done = {json.loads(l)["id"] for l in open(out_path, encoding="utf-8") if l.strip()}
    todo = [r for r in rows if r["id"] not in done]
    tok.padding_side = "left"
    prompts = {r["id"]: build_prompt(tok, r["messages"][:2]) for r in todo}
    todo.sort(key=lambda r: len(prompts[r["id"]]))
    print(f"{len(done)} already done, {len(todo)} to generate", flush=True)
    t0, ntok = time.time(), 0
    with open(out_path, "a", encoding="utf-8") as f:
        i, bs = 0, batch
        while i < len(todo):
            chunk = todo[i:i + bs]
            enc = tok([prompts[r["id"]] for r in chunk], return_tensors="pt", padding=True).to(model.device)
            try:
                with torch.no_grad():
                    out = model.generate(**enc, max_new_tokens=max_new, do_sample=False, temperature=None,
                                         top_p=None, top_k=None, pad_token_id=tok.pad_token_id)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                bs = max(1, bs // 2)
                print("OOM -> batch", bs, flush=True)
                continue
            gen = out[:, enc["input_ids"].shape[1]:]
            for r, g in zip(chunk, gen):
                ids = [t for t in g.tolist() if t != tok.pad_token_id]
                text = tok.decode(ids, skip_special_tokens=True)
                ntok += len(ids)
                f.write(json.dumps(dict(id=r["id"], n_tokens=len(ids), text=text), ensure_ascii=False) + "\n")
            f.flush()
            i += len(chunk)
            el = time.time() - t0
            print(f"{i}/{len(todo)}  {ntok/el:.1f} tok/s  {el/60:.1f} min  maxmem {torch.cuda.max_memory_allocated()/2**30:.2f} GB",
                  flush=True)


def score(rows, gen_path, max_new):
    gens = {}
    for l in open(gen_path, encoding="utf-8"):
        if l.strip():
            g = json.loads(l)
            gens[g["id"]] = g
    per = collections.defaultdict(lambda: [0, 0])
    fmt_ok = trunc = tokens = 0
    errors = []
    for r in rows:
        g = gens.get(r["id"], {"text": "", "n_tokens": 0})
        pred = extract_answer(g["text"])
        ok = is_correct(pred, r["answer"], r["answer_type"])
        fmt_ok += int(pred != "")
        trunc += int(g["n_tokens"] >= max_new)
        tokens += g["n_tokens"]
        for key in [("split", r["family_split"]), ("task", f"{r['source']}/{r['task']}"),
                    ("split_task", f"{r['family_split']}|{r['source']}/{r['task']}")]:
            c = per[key]
            c[0] += int(ok)
            c[1] += 1
        if not ok:
            errors.append(dict(id=r["id"], task=f"{r['source']}/{r['task']}", split=r["family_split"],
                               gold=r["answer"], pred=pred, n_tokens=g["n_tokens"], tail=g["text"][-300:]))
    # macro over tasks within each split (as the official metric does over families)
    macro = collections.defaultdict(list)
    for (kind, k), (c, t) in per.items():
        if kind == "split_task":
            macro[k.split("|")[0]].append(c / t)
    split_macro = {s: sum(v) / len(v) for s, v in macro.items()}

    def obj(seen, harder, unseen):
        w = {"seen": 0.3, "harder": 0.3, "unseen": 0.4}
        vals = {"seen": seen, "harder": harder, "unseen": unseen}
        vals = {k: v for k, v in vals.items() if v is not None}
        ws = sum(w[k] for k in vals)
        return math.exp(sum(w[k] * math.log(max(v, 0.01)) for k, v in vals.items()) / ws)

    rep = dict(
        n=len(rows), generated=sum(r["id"] in gens for r in rows),
        answer_line_rate=fmt_ok / len(rows), truncated_rate=trunc / len(rows), mean_tokens=tokens / len(rows),
        overall_micro_acc=sum(c for (k, _), (c, t) in per.items() if k == "split") / len(rows),
        split_macro_acc=split_macro,
        objective_proxy=obj(split_macro.get("seen"), split_macro.get("harder"), split_macro.get("unseen")),
        objective_proxy_note="seen/harder = kit families (difficulty<3 / =3); unseen = never-trained external task families",
        per_task={k: dict(acc=c / t, n=t) for (kind, k), (c, t) in sorted(per.items()) if kind == "task"},
        per_split_task={k: dict(acc=c / t, n=t) for (kind, k), (c, t) in sorted(per.items()) if kind == "split_task"},
    )
    return rep, errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="validation", choices=["validation", "test"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--per-task", type=int, default=0, help="stratified subset size per (source,task,split); 0 = all")
    ap.add_argument("--batch", type=int, default=CFG["eval"]["batch_size"])
    ap.add_argument("--score-only", action="store_true")
    args = ap.parse_args()
    max_new = CFG["eval"]["max_new_tokens"]
    rows = select(read_jsonl(p("data", f"{args.split}.jsonl")), args.per_task, CFG["seed"])
    os.makedirs(p("logs", "eval"), exist_ok=True)
    gen_path = p("logs", "eval", f"{args.name}_{args.split}.jsonl")
    if not args.score_only:
        tok, model = load_model(args.adapter)
        model.eval()
        generate(rows, tok, model, gen_path, args.batch, max_new)
    rep, errors = score(rows, gen_path, max_new)
    rep.update(name=args.name, split=args.split, adapter=args.adapter, per_task_subset=args.per_task)
    json.dump(rep, open(p("logs", "eval", f"{args.name}_{args.split}_report.json"), "w"), indent=1)
    with open(p("logs", "eval", f"{args.name}_{args.split}_errors.jsonl"), "w", encoding="utf-8") as f:
        for e in errors:
            f.write(json.dumps(e, ensure_ascii=False) + "\n")
    print(json.dumps({k: rep[k] for k in ["n", "generated", "answer_line_rate", "truncated_rate", "mean_tokens",
                                          "overall_micro_acc", "split_macro_acc", "objective_proxy"]}, indent=1))


if __name__ == "__main__":
    main()

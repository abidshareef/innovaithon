"""Local inference script for the fine-tuned Qwen3-1.7B adapter.

Supports single-prompt CLI usage or batch JSONL input. Validates inputs, applies the Qwen3
non-thinking chat template, enforces the official 1,024-token budget and <=64-char single-line
ANSWER extraction rule, and logs predictions to logs/inference/.

Examples:
  python training/inference.py --adapter models/adapters/sft_v1 --question "What is 12 + 30? Answer with just the integer."
  python training/inference.py --adapter models/adapters/sft_v1 --input raw/starter/small_brain_big_reasoning_starter_kit/data/dev_unlabeled.jsonl --limit 20
"""
import argparse, json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CFG, SYSTEM, build_prompt, extract_answer, load_model, p  # noqa: E402


def predict_one(tok, model, question, max_new_tokens=1024):
    import torch
    if not isinstance(question, str) or not question.strip():
        return dict(error="Empty or invalid question", answer="", raw_output="", n_tokens=0, format_valid=False)
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question.strip()}]
    prompt = build_prompt(tok, msgs)
    enc = tok(prompt, return_tensors="pt").to(model.device)
    t0 = time.time()
    with torch.no_grad():
        out = model.generate(
            **enc, max_new_tokens=max_new_tokens, do_sample=False,
            temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id,
        )
    gen = out[0, enc["input_ids"].shape[1]:]
    raw = tok.decode(gen, skip_special_tokens=True)
    ans = extract_answer(raw)
    return dict(
        answer=ans,
        format_valid=bool(ans and "\n" not in ans and "\r" not in ans and len(ans) <= 64),
        truncated=int(len(gen)) >= max_new_tokens,
        n_tokens=int(len(gen)),
        latency_s=round(time.time() - t0, 2),
        raw_output=raw,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None, help="Path to LoRA adapter directory (omit for base model)")
    ap.add_argument("--question", default=None, help="Single puzzle question to solve")
    ap.add_argument("--input", default=None, help="JSONL file with {id, question}")
    ap.add_argument("--limit", type=int, default=0, help="Max rows from --input (0 = all)")
    ap.add_argument("--max-new-tokens", type=int, default=CFG["eval"]["max_new_tokens"])
    ap.add_argument("--out", default=None, help="Output JSONL path for batch mode")
    args = ap.parse_args()

    if not args.question and not args.input:
        ap.error("Provide either --question or --input")

    tok, model = load_model(args.adapter)
    model.eval()

    if args.question:
        res = predict_one(tok, model, args.question, args.max_new_tokens)
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return

    rows = [json.loads(l) for l in open(args.input, encoding="utf-8") if l.strip()]
    if args.limit:
        rows = rows[:args.limit]
    os.makedirs(p("logs", "inference"), exist_ok=True)
    out_path = args.out or p("logs", "inference", f"pred_{int(time.time())}.jsonl")
    with open(out_path, "w", encoding="utf-8") as f:
        for i, r in enumerate(rows, 1):
            res = predict_one(tok, model, r.get("question", ""), args.max_new_tokens)
            res["id"] = r.get("id", f"row-{i}")
            f.write(json.dumps(res, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{i}/{len(rows)}] {res['id']} -> {res['answer']!r} ({res['n_tokens']} tok, {res['latency_s']}s)", flush=True)
    print(f"Saved {len(rows)} predictions to {out_path}")


if __name__ == "__main__":
    main()

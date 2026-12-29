"""Build train / validation / test JSONL in Qwen3 chat format.

Sources (raw files are never modified):
  kit        raw/starter/.../data/{train,dev}.jsonl   8 families, official format
  reasoning  raw/reasoning/{train,validation,test,challenge}.jsonl
  family     raw/family/{train,validation,test}.jsonl

Split policy (no leakage):
  * test        = kit dev (1,000, frozen; "seen" + "harder" = difficulty 3)
                  + reasoning test/challenge + family test samples
                  + held-out "unseen" task families (never trained on).
  * validation  = held-out slice of kit train + external validation samples + unseen-family validation samples.
  * train       = remaining kit train + external train samples for non-held-out tasks.
  * Every eval question (normalised) is removed from train; duplicates inside train are dropped.

Each output row: {id, source, task, family_split, answer_type, answer, messages:[system,user,assistant]}.
The assistant turn always ends with a single "ANSWER: <answer>" line (the official extraction rule).
"""
import argparse, collections, hashlib, json, os, random, re, sys

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = yaml.safe_load(open(os.path.join(ROOT, "training", "config.yaml"), encoding="utf-8"))
SYSTEM = CFG["system_prompt"].strip()
KIT = os.path.join(ROOT, "raw", "starter", "small_brain_big_reasoning_starter_kit", "data")
RS = os.path.join(ROOT, "raw", "reasoning")
FM = os.path.join(ROOT, "raw", "family")
R_SUFFIX = re.compile(r'\s*Explain briefly, then end with a separate line starting with "Answer: "\.\s*$')
INT_RE = re.compile(r"^-?\d+$")
DEC_RE = re.compile(r"^-?\d+\.\d+$")


def norm(q):
    return hashlib.md5(re.sub(r"\s+", " ", q.strip().lower()).encode()).hexdigest()


def read(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def guess_type(ans):
    if INT_RE.match(ans):
        return "integer"
    if DEC_RE.match(ans):
        return "decimal"
    return "word" if " " not in ans else "text"


def hint(ans):
    t = guess_type(ans)
    return {"integer": "Answer with just the integer.",
            "decimal": "Answer with just the number, rounded to 2 decimal places if needed."}.get(
        t, "Answer with just the final answer.")


def row(rid, source, task, fsplit, atype, question, body, answer):
    answer = str(answer).strip()
    body = body.rstrip()
    assert "\n" not in answer and len(answer) <= 64, (rid, answer)
    return dict(id=rid, source=source, task=task, family_split=fsplit, answer_type=atype, answer=answer,
                messages=[{"role": "system", "content": SYSTEM},
                          {"role": "user", "content": question.strip()},
                          {"role": "assistant", "content": f"{body}\nANSWER: {answer}" if body else f"ANSWER: {answer}"}])


def from_kit(r, fsplit):
    sol = r["solution"].rstrip()
    m = list(re.finditer(r"^ANSWER\s*:.*$", sol, re.M))
    body = sol[:m[-1].start()].rstrip() if m else sol
    return row(r["id"], "kit", r["family"], fsplit, r["answer_type"], r["question"], body, r["answer"])


def from_reasoning(r, fsplit):
    u = next(m["content"] for m in r["messages"] if m["role"] == "user")
    a = next(m["content"] for m in r["messages"] if m["role"] == "assistant")
    q = R_SUFFIX.sub("", u)
    q = f"{q} {hint(r['answer'])}"
    lines = a.rstrip().split("\n")
    if lines and lines[-1].startswith("Answer:"):
        lines = lines[:-1]
    return row(r["id"], "reasoning", r["task"], fsplit, guess_type(r["answer"]), q, "\n".join(lines), r["answer"])


def from_family(r, rid, fsplit):
    return row(rid, "family", r["task"], fsplit, guess_type(r["answer"]), r["question"], r["reasoning"], r["answer"])


def per_task_sample(rows, task_key, n, rng, exclude=frozenset(), qkey=None):
    by = collections.defaultdict(list)
    for r in rows:
        if r[task_key] in exclude:
            continue
        by[r[task_key]].append(r)
    out = []
    for t in sorted(by):
        lst = by[t][:]
        rng.shuffle(lst)
        out.extend(lst[:n])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=1.0, help="multiply train_per_task counts (pilot runs)")
    args = ap.parse_args()
    rng = random.Random(CFG["seed"])
    d = CFG["data"]
    held_r = set(d["heldout_unseen"]["reasoning"])
    held_f = set(d["heldout_unseen"]["family"])

    # ---------- load ----------
    kit_train, kit_dev = read(os.path.join(KIT, "train.jsonl")), read(os.path.join(KIT, "dev.jsonl"))
    r_split = {s: read(os.path.join(RS, f"{s}.jsonl")) for s in ["validation", "test", "challenge"]}
    f_split = {s: read(os.path.join(FM, f"{s}.jsonl")) for s in ["validation", "test"]}
    for s, rows in f_split.items():
        for i, r in enumerate(rows):
            r["id"] = f"family-{s}-{r['task']}-{i:06d}"

    test, val = [], []
    # ---------- TEST (frozen) ----------
    for r in kit_dev:
        test.append(from_kit(r, "harder" if r["difficulty"] == 3 else "seen"))
    nt = d["external_test_per_task"]
    for r in per_task_sample(r_split["test"], "task", nt, rng):
        test.append(from_reasoning(r, "unseen" if r["task"] in held_r else "ext_seen"))
    for r in per_task_sample(r_split["challenge"], "task", nt, rng):
        test.append(from_reasoning(r, "unseen_harder" if r["task"] in held_r else "ext_harder"))
    for r in per_task_sample(f_split["test"], "task", nt, rng):
        test.append(from_family(r, r["id"], "unseen" if r["task"] in held_f else "ext_seen"))

    # ---------- VALIDATION ----------
    kit_by = collections.defaultdict(list)
    for r in kit_train:
        kit_by[r["family"]].append(r)
    kit_val_ids = set()
    for fam in sorted(kit_by):
        lst = kit_by[fam][:]
        rng.shuffle(lst)
        for r in lst[:d["kit_validation_per_family"]]:
            kit_val_ids.add(r["id"])
            val.append(from_kit(r, "harder" if r["difficulty"] == 3 else "seen"))
    nv = d["external_validation_per_task"]
    for r in per_task_sample(r_split["validation"], "task", nv, rng):
        val.append(from_reasoning(r, "unseen" if r["task"] in held_r else "ext_seen"))
    for r in per_task_sample(f_split["validation"], "task", nv, rng):
        val.append(from_family(r, r["id"], "unseen" if r["task"] in held_f else "ext_seen"))

    eval_q = {norm(r["messages"][1]["content"]) for r in test + val}
    eval_q |= {norm(r["question"]) for r in kit_dev}

    # ---------- TRAIN ----------
    train, seen, dropped = [], set(), collections.Counter()

    def add(rw):
        k = norm(rw["messages"][1]["content"])
        if k in eval_q:
            dropped["eval_overlap"] += 1
            return
        if k in seen:
            dropped["dup"] += 1
            return
        seen.add(k)
        train.append(rw)

    n_kit = int(d["train_per_task"]["kit"] * args.scale)
    for fam in sorted(kit_by):
        lst = [r for r in kit_by[fam] if r["id"] not in kit_val_ids]
        rng.shuffle(lst)
        for r in lst[:n_kit]:
            add(from_kit(r, "train"))

    # streaming reservoir per task for the big external train files
    def stream_sample(path, task_key, n, exclude):
        res, cnt = collections.defaultdict(list), collections.Counter()
        with open(path, encoding="utf-8") as f:
            for i, line in enumerate(f):
                r = json.loads(line)
                t = r[task_key]
                if t in exclude:
                    continue
                cnt[t] += 1
                if len(res[t]) < n:
                    res[t].append((i, r))
                else:
                    j = rng.randrange(cnt[t])
                    if j < n:
                        res[t][j] = (i, r)
        return [x for t in sorted(res) for x in res[t]]

    n_r = int(d["train_per_task"]["reasoning"] * args.scale)
    for _, r in stream_sample(os.path.join(RS, "train.jsonl"), "task", n_r, held_r):
        add(from_reasoning(r, "train"))
    n_f = int(d["train_per_task"]["family"] * args.scale)
    for i, r in stream_sample(os.path.join(FM, "train.jsonl"), "task", n_f, held_f):
        add(from_family(r, f"family-train-{r['task']}-{i:07d}", "train"))
    rng.shuffle(train)

    os.makedirs(os.path.join(ROOT, "data", "processed"), exist_ok=True)
    for name, rows in [("train", train), ("validation", val), ("test", test)]:
        with open(os.path.join(ROOT, "data", f"{name}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    summary = {name: dict(rows=len(rows),
                          by_source=dict(collections.Counter(r["source"] for r in rows)),
                          by_family_split=dict(collections.Counter(r["family_split"] for r in rows)),
                          tasks=len({(r["source"], r["task"]) for r in rows}))
               for name, rows in [("train", train), ("validation", val), ("test", test)]}
    summary["train_dropped"] = dict(dropped)
    summary["heldout_unseen"] = d["heldout_unseen"]
    summary["seed"] = CFG["seed"]
    summary["scale"] = args.scale
    json.dump(summary, open(os.path.join(ROOT, "data", "processed", "split_summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

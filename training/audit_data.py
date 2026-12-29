"""Dataset audit for the Small Brain, Big Reasoning project (stdlib only).

Reads the extracted raw data under raw/ and writes reports/audit_stats.json.
Checks: record counts, fields, missing/empty values, exact + normalised duplicates,
cross-split and cross-dataset question overlap, answer-line presence/consistency,
character lengths, non-ASCII share, simple PII patterns.
"""
import collections, hashlib, json, os, re, statistics, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "raw")
KIT = os.path.join(RAW, "starter", "small_brain_big_reasoning_starter_kit", "data")

EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
PHONE = re.compile(r"(?<!\d)(?:\+?\d[\d -]{8,}\d)(?!\d)")
ANS_KIT = re.compile(r"ANSWER[*_`]*\s*[:：]\s*(.+)", re.I)


def norm(q):
    return re.sub(r"\s+", " ", q.strip().lower())


def h(s):
    return hashlib.md5(s.encode("utf-8")).hexdigest()


def load(path):
    rows, bad = [], 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                bad += 1
    return rows, bad


def view(ds, r):
    """Return (question, target_text, answer, task) uniformly."""
    if ds == "kit":
        return r.get("question", ""), r.get("solution", ""), r.get("answer", ""), r.get("family", "")
    if ds == "reasoning":
        msgs = r.get("messages", [])
        u = next((m["content"] for m in msgs if m["role"] == "user"), "")
        a = next((m["content"] for m in msgs if m["role"] == "assistant"), "")
        return u, a, r.get("answer", ""), r.get("task", "")
    return r.get("question", ""), r.get("reasoning", ""), r.get("answer", ""), r.get("task", "")


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p / 100 * len(xs)))] if xs else 0


def audit():
    sources = {
        "kit": {s: os.path.join(KIT, f"{s}.jsonl") for s in ["train", "dev", "dev_unlabeled"]},
        "reasoning": {s: os.path.join(RAW, "reasoning", f"{s}.jsonl") for s in ["train", "validation", "test", "challenge"]},
        "family": {s: os.path.join(RAW, "family", f"{s}.jsonl") for s in ["train", "validation", "test"]},
    }
    out, qsets = {}, {}
    for ds, splits in sources.items():
        for sp, path in splits.items():
            rows, bad = load(path)
            key = f"{ds}/{sp}"
            fields = collections.Counter(k for r in rows for k in r)
            missing = collections.Counter()
            tasks = collections.Counter()
            qlen, tlen, nonascii, pii_email, pii_phone = [], [], 0, 0, 0
            ans_mismatch, ans_missing = 0, 0
            hashes = collections.Counter()
            for r in rows:
                for k in fields:
                    if k not in r or r[k] in (None, "", []):
                        missing[k] += 1
                q, t, a, task = view(ds, r)
                tasks[task] += 1
                qlen.append(len(q)); tlen.append(len(t))
                if any(ord(c) > 127 for c in q + t):
                    nonascii += 1
                if EMAIL.search(q + " " + t): pii_email += 1
                if PHONE.search(q): pii_phone += 1
                hashes[h(norm(q))] += 1
                if sp != "dev_unlabeled":
                    if ds == "kit":
                        m = ANS_KIT.findall(t)
                        if not m: ans_missing += 1
                        elif m[-1].strip() != str(a).strip(): ans_mismatch += 1
                    elif ds == "reasoning":
                        m = re.findall(r"^Answer:\s*(.+)$", t, re.M)
                        if not m: ans_missing += 1
                        elif m[-1].strip() != str(a).strip(): ans_mismatch += 1
            dups = sum(c - 1 for c in hashes.values() if c > 1)
            qsets[key] = set(hashes)
            out[key] = dict(rows=len(rows), malformed_lines=bad, fields=dict(fields), missing=dict(missing),
                            tasks=dict(tasks), n_tasks=len(tasks), dup_questions=dups,
                            q_chars=dict(mean=round(statistics.mean(qlen)), p50=pct(qlen, 50), p95=pct(qlen, 95), max=max(qlen)),
                            target_chars=dict(mean=round(statistics.mean(tlen)), p50=pct(tlen, 50), p95=pct(tlen, 95), max=max(tlen)),
                            non_ascii_rows=nonascii, pii_email_rows=pii_email, pii_phone_like_rows=pii_phone,
                            answer_line_missing=ans_missing, answer_line_mismatch=ans_mismatch)
            print(key, len(rows), "dups", dups, file=sys.stderr)
    overlap = {}
    keys = list(qsets)
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            n = len(qsets[a] & qsets[b])
            if n:
                overlap[f"{a} & {b}"] = n
    out["_cross_overlap_normalised_questions"] = overlap
    # answer-type and difficulty for kit
    kit_train, _ = load(sources["kit"]["train"])
    out["_kit_answer_types"] = dict(collections.Counter(r["answer_type"] for r in kit_train))
    out["_kit_difficulty_by_family"] = {f: dict(collections.Counter(r["difficulty"] for r in kit_train if r["family"] == f))
                                        for f in sorted({r["family"] for r in kit_train})}
    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    json.dump(out, open(os.path.join(ROOT, "reports", "audit_stats.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    audit()

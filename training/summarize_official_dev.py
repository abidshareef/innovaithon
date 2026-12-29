"""Score out/predictions.csv against dev.jsonl with official evaluate.py logic and extract real error cases."""
from __future__ import annotations

import collections
import csv
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import evaluate as official_eval  # noqa: E402


def main():
    pred_path = os.path.join(ROOT, "logs", "dev_eval_out", "predictions.csv")
    gen_path = os.path.join(ROOT, "logs", "dev_eval_out", "generations.jsonl")
    info_path = os.path.join(ROOT, "logs", "dev_eval_out", "run_info.json")
    dev_path = os.path.join(ROOT, "dev.jsonl")

    preds = official_eval.load_predictions(pred_path)
    labels = [json.loads(l) for l in open(dev_path, encoding="utf-8")]
    info = json.load(open(info_path, encoding="utf-8"))

    gens_by_id = collections.defaultdict(list)
    if os.path.exists(gen_path):
        for l in open(gen_path, encoding="utf-8"):
            if l.strip():
                g = json.loads(l)
                gens_by_id[g["id"]].append(g)

    # 1. Official single-split dev score (exactly as `python evaluate.py out/predictions.csv dev.jsonl --details` runs)
    obj_dev, split_acc_dev, per_dev = official_eval.score(preds, labels)

    # 2. Also stratify dev.jsonl by difficulty (1-2 = seen, 3 = harder) using official evaluate.py
    strat_labels = []
    for lab in labels:
        cp = dict(lab)
        cp["split"] = "harder" if int(lab.get("difficulty", 1)) >= 3 else "seen"
        strat_labels.append(cp)
    obj_strat, split_acc_strat, per_strat = official_eval.score(preds, strat_labels)

    per_family = {}
    total_correct = 0
    failures_by_fam = collections.defaultdict(list)

    for lab in labels:
        rid = lab["id"]
        fam = lab["family"]
        raw_p = preds.get(rid, "")
        np = official_eval.normalize_answer(raw_p, lab["answer_type"])
        ng = official_eval.normalize_answer(lab["answer"], lab["answer_type"])
        ok = bool(np != "" and np == ng)
        total_correct += int(ok)
        if not ok and len(failures_by_fam[fam]) < 4:
            glist = gens_by_id.get(rid, [])
            toks = sum(x["n_tokens"] for x in glist)
            max_single = max((x["n_tokens"] for x in glist), default=0)
            sample0_txt = glist[0]["text"] if glist else ""
            failures_by_fam[fam].append(dict(
                id=rid,
                family=fam,
                difficulty=lab.get("difficulty"),
                answer_type=lab["answer_type"],
                question=lab["question"],
                gold=lab["answer"],
                predicted=raw_p,
                n_samples=len(glist),
                total_tokens=toks,
                max_sample_tokens=max_single,
                sample0_tail=sample0_txt[-500:],
            ))

    for fam in sorted(per_dev["all"].keys()):
        c_all, t_all = per_dev["all"][fam]
        c_s, t_s = per_strat["seen"].get(fam, [0, 0])
        c_h, t_h = per_strat["harder"].get(fam, [0, 0])
        per_family[fam] = dict(
            correct=c_all,
            total=t_all,
            accuracy=round(c_all / max(1, t_all), 4),
            seen_l1_l2_correct=c_s,
            seen_l1_l2_total=t_s,
            seen_l1_l2_acc=round(c_s / max(1, t_s), 4),
            harder_l3_correct=c_h,
            harder_l3_total=t_h,
            harder_l3_acc=round(c_h / max(1, t_h), 4),
        )

    out_summary = dict(
        n_total=len(labels),
        total_correct=total_correct,
        overall_accuracy=round(total_correct / max(1, len(labels)), 4),
        official_evaluate_objective=round(obj_dev, 4),
        stratified_seen_harder_geometric_objective=round(obj_strat, 4),
        seen_l1_l2_macro_acc=round(split_acc_strat.get("seen", 0.0), 4),
        harder_l3_macro_acc=round(split_acc_strat.get("harder", 0.0), 4),
        mean_generated_tokens=info["mean_generated_tokens"],
        total_generated_tokens=info["total_generated_tokens"],
        wall_seconds=info["wall_seconds"],
        n_params=info["n_params"],
        weight_sha256=info["weight_sha256"],
        per_family=per_family,
        sample_failures=dict(failures_by_fam),
    )
    os.makedirs(os.path.join(ROOT, "logs", "eval"), exist_ok=True)
    out_file = os.path.join(ROOT, "logs", "eval", "official_dev_1000_score.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(out_summary, f, indent=2, ensure_ascii=False)
    print("Wrote", out_file)
    print(json.dumps({k: v for k, v in out_summary.items() if k != "sample_failures"}, indent=2))


if __name__ == "__main__":
    main()

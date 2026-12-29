"""QLoRA supervised fine-tuning of the local Qwen3-1.7B (base weights are never modified).

  python training/train.py --run pilot --max-steps 30          # smoke test
  python training/train.py --run sft_v1                        # full run (resumes automatically)

Loss is computed only on the assistant turn. Examples longer than max_seq_tokens are dropped, not truncated,
so the ANSWER line always survives. Writes adapter to models/adapters/<run>/, checkpoints to
models/checkpoints/<run>/, and logs (loss curves, GPU memory, config, versions) to logs/train/<run>/.
"""
import argparse, json, os, platform, random, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CFG, build_prompt, load_model, p, read_jsonl  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
from transformers import (EarlyStoppingCallback, Trainer, TrainerCallback, TrainingArguments,  # noqa: E402
                          set_seed)


def encode(tok, rows, max_len):
    out, dropped = [], 0
    for r in rows:
        prompt = build_prompt(tok, r["messages"][:2])
        target = r["messages"][2]["content"] + "<|im_end|>\n"
        pi = tok(prompt, add_special_tokens=False)["input_ids"]
        ti = tok(target, add_special_tokens=False)["input_ids"]
        if len(pi) + len(ti) > max_len:
            dropped += 1
            continue
        out.append(dict(input_ids=pi + ti, labels=[-100] * len(pi) + ti))
    return out, dropped


class Collate:
    def __init__(self, pad_id):
        self.pad = pad_id

    def __call__(self, feats):
        n = max(len(f["input_ids"]) for f in feats)
        ids = torch.full((len(feats), n), self.pad, dtype=torch.long)
        lab = torch.full((len(feats), n), -100, dtype=torch.long)
        att = torch.zeros((len(feats), n), dtype=torch.long)
        for i, f in enumerate(feats):
            L = len(f["input_ids"])
            ids[i, :L] = torch.tensor(f["input_ids"])
            lab[i, :L] = torch.tensor(f["labels"])
            att[i, :L] = 1
        return dict(input_ids=ids, labels=lab, attention_mask=att)


class LogCallback(TrainerCallback):
    def __init__(self, path):
        self.path = path

    def on_log(self, args, state, control, logs=None, **kw):
        rec = dict(step=state.global_step, epoch=state.epoch, time=time.time())
        rec.update(logs or {})
        if torch.cuda.is_available():
            rec["gpu_max_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
            rec["gpu_reserved_gb"] = round(torch.cuda.memory_reserved() / 2**30, 3)
        with open(self.path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--train-limit", type=int, default=0)
    ap.add_argument("--val-limit", type=int, default=300, help="validation rows used for eval_loss")
    ap.add_argument("--init-adapter", default=None, help="continue training from an existing adapter")
    args = ap.parse_args()
    t = CFG["train"]
    seed = CFG["seed"]
    set_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    logdir = p("logs", "train", args.run)
    ckdir = p(CFG["paths"]["checkpoints"], args.run)
    addir = p(CFG["paths"]["adapters"], args.run)
    os.makedirs(logdir, exist_ok=True)

    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    tok, model = load_model(args.init_adapter, for_training=True)
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=t["gradient_checkpointing"],
                                            gradient_checkpointing_kwargs={"use_reentrant": False})
    if not args.init_adapter:
        model = get_peft_model(model, LoraConfig(r=t["lora_r"], lora_alpha=t["lora_alpha"], lora_dropout=t["lora_dropout"],
                                                 target_modules=t["target_modules"], task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    max_len = CFG["data"]["max_seq_tokens"]
    train_rows = read_jsonl(p(CFG["paths"]["train"]))
    if args.train_limit:
        train_rows = train_rows[:args.train_limit]
    val_rows = read_jsonl(p(CFG["paths"]["validation"]))
    random.Random(seed).shuffle(val_rows)
    val_rows = val_rows[:args.val_limit]
    tr, d1 = encode(tok, train_rows, max_len)
    va, d2 = encode(tok, val_rows, max_len)
    lens = sorted(len(x["input_ids"]) for x in tr)
    stats = dict(train=len(tr), train_dropped_too_long=d1, val=len(va), val_dropped=d2,
                 tok_mean=float(np.mean(lens)), tok_p50=lens[len(lens) // 2], tok_p95=lens[int(.95 * len(lens))],
                 tok_max=lens[-1], target_tokens=int(sum(sum(1 for l in x["labels"] if l != -100) for x in tr)))
    print(json.dumps(stats), flush=True)

    import peft, transformers, trl, bitsandbytes
    meta = dict(run=args.run, config=CFG, args=vars(args), data_stats=stats, seed=seed,
                versions=dict(python=platform.python_version(), torch=torch.__version__, cuda=torch.version.cuda,
                              transformers=transformers.__version__, peft=peft.__version__, trl=trl.__version__,
                              bitsandbytes=bitsandbytes.__version__),
                hardware=dict(gpu=torch.cuda.get_device_name(0),
                              gpu_total_gb=round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2),
                              cpu=platform.processor(), os=platform.platform()))
    json.dump(meta, open(os.path.join(logdir, "run_meta.json"), "w"), indent=1)

    targs = TrainingArguments(
        output_dir=ckdir, per_device_train_batch_size=t["micro_batch_size"], per_device_eval_batch_size=1,
        gradient_accumulation_steps=t["grad_accum"], num_train_epochs=t["epochs"], max_steps=args.max_steps,
        learning_rate=t["learning_rate"], lr_scheduler_type=t["lr_scheduler"], warmup_steps=t["warmup_ratio"],
        weight_decay=t["weight_decay"], max_grad_norm=t["max_grad_norm"], optim=t["optim"], fp16=True,
        logging_steps=5, eval_strategy="steps", eval_steps=t["eval_every_steps"], save_strategy="steps",
        save_steps=t["save_every_steps"], save_total_limit=t["save_total_limit"], load_best_model_at_end=True,
        metric_for_best_model="eval_loss", greater_is_better=False, report_to=[], seed=seed, data_seed=seed,
        dataloader_num_workers=0, remove_unused_columns=False,
        gradient_checkpointing=t["gradient_checkpointing"],
        gradient_checkpointing_kwargs={"use_reentrant": False})
    trainer = Trainer(model=model, args=targs, train_dataset=tr, eval_dataset=va, data_collator=Collate(tok.pad_token_id),
                      callbacks=[LogCallback(os.path.join(logdir, "log_history.jsonl")),
                                 EarlyStoppingCallback(early_stopping_patience=t["early_stopping_patience"])])
    last = None
    if os.path.isdir(ckdir):
        cks = [d for d in os.listdir(ckdir) if d.startswith("checkpoint-")]
        if cks:
            last = os.path.join(ckdir, max(cks, key=lambda d: int(d.split("-")[1])))
            print("resuming from", last, flush=True)
    t0 = time.time()
    out = trainer.train(resume_from_checkpoint=last)
    secs = time.time() - t0
    model.save_pretrained(addir)
    tok.save_pretrained(addir)
    summary = dict(train_loss=out.training_loss, seconds=secs, steps=trainer.state.global_step,
                   best_checkpoint=trainer.state.best_model_checkpoint, best_eval_loss=trainer.state.best_metric,
                   gpu_max_alloc_gb=round(torch.cuda.max_memory_allocated() / 2**30, 3),
                   train_tokens_per_s=stats["tok_mean"] * t["micro_batch_size"] * t["grad_accum"] * trainer.state.global_step / secs)
    json.dump(summary, open(os.path.join(logdir, "summary.json"), "w"), indent=1)
    json.dump(trainer.state.log_history, open(os.path.join(logdir, "trainer_log_history.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()

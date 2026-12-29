"""Stage-1 & Stage-2 Trainer: All-Linear DoRA (r=32, alpha=64) + Floor-Stabilized DFT.

Implements:
  1. Weight-Decomposed LoRA (DoRA, use_dora=True, r=32, alpha=64) across all 7 linear
     projections in all 28 Qwen3 blocks (35.44M trainable parameters: per-node magnitude
     vectors + low-rank directional matrices) on 4-bit NF4 base weights.
  2. Floor-Stabilized Dynamic Fine-Tuning (DFT, Wu et al. ICLR 2026, arXiv:2508.05629):
       L_DFT(y_t) = -max(stop_grad(p_t), tau_floor) * log p_t
     Computed via fused cross_entropy with p_t = exp(-nll_t) -> zero extra logit tensor VRAM!
  3. Native Qwen3 enable_thinking=True (<think>...</think>\\n\\nANSWER: <ans>) with
     assistant-only loss masking and periodic CUDA cache defragmentation to avoid WDDM paging.
"""
import argparse, gc, json, os, platform, random, sys, time

os.environ.setdefault("USE_HUB_KERNELS", "NO")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CFG, load_model, p, read_jsonl  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from transformers import (  # noqa: E402
    EarlyStoppingCallback,
    Trainer,
    TrainerCallback,
    TrainingArguments,
    set_seed,
)


def encode_thinking(tok, rows, max_len):
    out, dropped = [], 0
    for r in rows:
        msgs = r["messages"]
        prompt = tok.apply_chat_template(
            msgs[:2], tokenize=False, add_generation_prompt=True, enable_thinking=True
        )
        full = tok.apply_chat_template(
            msgs, tokenize=False, add_generation_prompt=False, enable_thinking=True
        )
        assert full.startswith(prompt), f"Template prefix mismatch on {r['id']}"
        target = full[len(prompt):]
        pi = tok(prompt, add_special_tokens=False)["input_ids"]
        ti = tok(target, add_special_tokens=False)["input_ids"]
        if len(pi) + len(ti) > max_len:
            dropped += 1
            continue
        weight = float(r.get("sample_weight", 1.0))
        out.append(dict(input_ids=pi + ti, labels=[-100] * len(pi) + ti, sample_weight=weight))
    return out, dropped


class CollateDFT:
    def __init__(self, pad_id):
        self.pad = pad_id

    def __call__(self, feats):
        n = max(len(f["input_ids"]) for f in feats)
        ids = torch.full((len(feats), n), self.pad, dtype=torch.long)
        lab = torch.full((len(feats), n), -100, dtype=torch.long)
        att = torch.zeros((len(feats), n), dtype=torch.long)
        sw = torch.ones((len(feats), 1), dtype=torch.float32)
        for i, f in enumerate(feats):
            L = len(f["input_ids"])
            ids[i, :L] = torch.tensor(f["input_ids"], dtype=torch.long)
            lab[i, :L] = torch.tensor(f["labels"], dtype=torch.long)
            att[i, :L] = 1
            sw[i, 0] = f.get("sample_weight", 1.0)
        return dict(input_ids=ids, labels=lab, attention_mask=att, sample_weight=sw)


class DFTTrainer(Trainer):
    def __init__(self, *args, loss_mode="dft", tau_floor=0.15, chunk_tokens=64, **kwargs):
        super().__init__(*args, **kwargs)
        self.loss_mode = loss_mode
        self.tau_floor = tau_floor
        self.chunk_tokens = chunk_tokens

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        inputs = dict(inputs)
        labels = inputs.pop("labels")
        sw = inputs.pop("sample_weight", None)

        base_causal = model.get_base_model() if hasattr(model, "get_base_model") else model
        backbone_out = base_causal.model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs.get("attention_mask"),
            use_cache=False,
        )
        hidden = backbone_out.last_hidden_state  # (B, T, 2048) ~2.7 MB instead of (B, T, 151936) ~900 MB!

        shift_hidden = hidden[..., :-1, :]
        shift_labels = labels[..., 1:]
        mask = shift_labels.ne(-100)

        if not mask.any():
            loss = shift_hidden.sum() * 0.0
            return (loss, backbone_out) if return_outputs else loss

        h_valid = shift_hidden[mask]
        valid_labels = shift_labels[mask]
        row_w = sw.to(h_valid.device).expand_as(shift_labels)[mask] if (sw is not None and model.training) else None

        lm_head = base_causal.lm_head
        use_dft = (self.loss_mode == "dft" and model.training)
        tau = self.tau_floor

        def _chunk_fn(h_c, y_c, rw_c):
            logits_c = lm_head(h_c.to(lm_head.weight.dtype)).float()
            nll_c = F.cross_entropy(logits_c, y_c, reduction="none")
            if use_dft:
                w_c = torch.exp(-nll_c.detach()).clamp(min=tau)
                nll_c = w_c * nll_c
            if rw_c is not None:
                nll_c = nll_c * rw_c
            return nll_c.sum()

        chunk_sums = []
        C = self.chunk_tokens
        for c0 in range(0, h_valid.shape[0], C):
            hc = h_valid[c0: c0 + C]
            yc = valid_labels[c0: c0 + C]
            rwc = row_w[c0: c0 + C] if row_w is not None else None
            if model.training and torch.is_grad_enabled():
                csum = torch.utils.checkpoint.checkpoint(_chunk_fn, hc, yc, rwc, use_reentrant=False)
            else:
                csum = _chunk_fn(hc, yc, rwc)
            chunk_sums.append(csum)

        denom = num_items_in_batch if (num_items_in_batch is not None and model.training) else mask.sum().clamp(min=1)
        loss = torch.stack(chunk_sums).sum() / denom
        return (loss, backbone_out) if return_outputs else loss


class CleanAndLogCallback(TrainerCallback):
    def __init__(self, path, clean_every=15):
        self.path = path
        self.clean_every = clean_every

    def on_step_end(self, args, state, control, **kw):
        if state.global_step > 0 and state.global_step % self.clean_every == 0:
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    def on_evaluate(self, args, state, control, **kw):
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def on_log(self, args, state, control, logs=None, **kw):
        rec = dict(step=state.global_step, epoch=state.epoch, time=time.time())
        rec.update(logs or {})
        if torch.cuda.is_available():
            rec["gpu_max_alloc_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
            rec["gpu_reserved_gb"] = round(torch.cuda.memory_reserved() / 2**30, 3)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(json.dumps(rec), flush=True)


def val_to_thinking(val_rows):
    """Wrap validation targets in <think>...</think> so eval_loss matches the training format."""
    out = []
    for r in val_rows:
        r2 = json.loads(json.dumps(r))
        asst = r2["messages"][2]["content"]
        if "<think>" not in asst:
            lines = asst.rstrip().splitlines()
            ans_line = lines[-1] if lines and lines[-1].upper().startswith("ANSWER:") else f"ANSWER: {r2['answer']}"
            body = "\n".join(lines[:-1]).strip() if len(lines) > 1 else "Solve step by step."
            r2["messages"][2]["content"] = f"<think>\n{body}\n</think>\n\n{ans_line}"
        out.append(r2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--train-file", default="data/train_dft.jsonl")
    ap.add_argument("--max-steps", type=int, default=240)
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--lr", type=float, default=1.5e-4)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--use-dora", action="store_true", default=True)
    ap.add_argument("--no-dora", dest="use_dora", action="store_false")
    ap.add_argument("--loss-mode", default="dft", choices=["dft", "ce"])
    ap.add_argument("--tau-floor", type=float, default=0.15)
    ap.add_argument("--max-seq-tokens", type=int, default=720)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--eval-steps", type=int, default=60)
    ap.add_argument("--save-steps", type=int, default=60)
    ap.add_argument("--train-limit", type=int, default=0)
    ap.add_argument("--val-limit", type=int, default=160)
    ap.add_argument("--init-adapter", default=None)
    args = ap.parse_args()

    seed = CFG["seed"]
    set_seed(seed)
    random.seed(seed)
    np.random.seed(seed)

    logdir = p("logs", "train", args.run)
    ckdir = p(CFG["paths"]["checkpoints"], args.run)
    addir = p(CFG["paths"]["adapters"], args.run)
    os.makedirs(logdir, exist_ok=True)

    from peft import LoraConfig, get_peft_model
    tok, model = load_model(args.init_adapter, for_training=True)
    model.config.use_cache = False
    # Memory-optimal k-bit prep: keep 311M frozen embed_tokens in FP16 (saves 622 MB VRAM vs PEFT default!)
    for name, param in model.named_parameters():
        if not args.init_adapter:
            param.requires_grad = False
        if param.ndim == 1 and param.dtype in (torch.float16, torch.bfloat16):
            param.data = param.data.to(torch.float32)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    if not args.init_adapter:
        lcfg = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha,
            lora_dropout=0.0,
            use_dora=args.use_dora,
            target_modules=CFG["train"]["target_modules"],
            task_type="CAUSAL_LM",
        )
        model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()

    train_rows = read_jsonl(p(args.train_file))
    if args.train_limit:
        train_rows = train_rows[: args.train_limit]
    val_rows = val_to_thinking(read_jsonl(p(CFG["paths"]["validation"])))
    random.Random(seed).shuffle(val_rows)
    val_rows = val_rows[: args.val_limit]

    tr, d1 = encode_thinking(tok, train_rows, args.max_seq_tokens)
    va, d2 = encode_thinking(tok, val_rows, args.max_seq_tokens)
    lens = sorted(len(x["input_ids"]) for x in tr)
    stats = dict(
        train=len(tr),
        train_dropped_too_long=d1,
        val=len(va),
        val_dropped=d2,
        tok_mean=round(float(np.mean(lens)), 1),
        tok_p50=lens[len(lens) // 2],
        tok_p95=lens[int(0.95 * len(lens))],
        tok_max=lens[-1],
        target_tokens=int(sum(sum(1 for l in x["labels"] if l != -100) for x in tr)),
    )
    print(json.dumps(stats), flush=True)

    import bitsandbytes, peft, transformers, trl
    meta = dict(
        run=args.run,
        args=vars(args),
        data_stats=stats,
        seed=seed,
        versions=dict(
            python=platform.python_version(),
            torch=torch.__version__,
            cuda=torch.version.cuda,
            transformers=transformers.__version__,
            peft=peft.__version__,
            trl=trl.__version__,
            bitsandbytes=bitsandbytes.__version__,
        ),
        hardware=dict(
            gpu=torch.cuda.get_device_name(0),
            gpu_total_gb=round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2),
        ),
    )
    json.dump(meta, open(os.path.join(logdir, "run_meta.json"), "w"), indent=2)

    targs = TrainingArguments(
        output_dir=ckdir,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=0.05,
        weight_decay=0.01,
        max_grad_norm=1.0,
        optim="paged_adamw_8bit",
        fp16=True,
        logging_steps=5,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=5,
        prediction_loss_only=True,
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        report_to=[],
        seed=seed,
        data_seed=seed,
        dataloader_num_workers=0,
        remove_unused_columns=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
    )

    trainer = DFTTrainer(
        model=model,
        args=targs,
        train_dataset=tr,
        eval_dataset=va,
        data_collator=CollateDFT(tok.pad_token_id),
        loss_mode=args.loss_mode,
        tau_floor=args.tau_floor,
        callbacks=[
            CleanAndLogCallback(os.path.join(logdir, "log_history.jsonl")),
            EarlyStoppingCallback(early_stopping_patience=4),
        ],
    )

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
    summary = dict(
        train_loss=out.training_loss,
        seconds=round(secs, 1),
        steps=trainer.state.global_step,
        best_checkpoint=trainer.state.best_model_checkpoint,
        best_eval_loss=trainer.state.best_metric,
        gpu_max_alloc_gb=round(torch.cuda.max_memory_allocated() / 2**30, 3),
        train_tokens_per_s=round(stats["tok_mean"] * args.grad_accum * trainer.state.global_step / max(1.0, secs), 1),
    )
    json.dump(summary, open(os.path.join(logdir, "summary.json"), "w"), indent=2)
    json.dump(trainer.state.log_history, open(os.path.join(logdir, "trainer_log_history.json"), "w"), indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()

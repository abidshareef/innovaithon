"""Small Brain, Big Reasoning — Production Offline Submission Engine (solve.py).

Organiser execution contract:
    python solve.py --input dev_unlabeled.jsonl --output-dir out/ --weights-dir weights/

Hard Rule Compliance (Section 4 & Appendix B):
  1. <= 2.0B unique parameters (Qwen3-1.7B tied = 1,720,574,976; asserted at load time).
  2. <= 1,024 generated tokens per generation call (enforced in every call & logged to generations.jsonl).
  3. ZERO inspection of puzzle input text (raw question enters one static Qwen3 chat template verbatim;
     no solvers, code execution, regex/keyword routing, retrieval, lookup tables, or external tools).
  4. 100% offline/sandboxed (local_files_only=True, HF_HUB_OFFLINE=1, TRANSFORMERS_OFFLINE=1).
  5. Hard 110-minute Wall-Clock Governor (guarantees completion safely under the 120-minute ceiling).

Architecture:
  - Auto-selects vLLM continuous batching on >= 12 GB GPUs (1x RTX 4000 Ada 20 GB / T4 16 GB) with
    automatic seamless fallback to PyTorch SDPA FP16, or 4-bit NF4 on <= 8 GB local GPUs (4 GB RTX 3050).
  - Native Qwen3 thinking mode (<think>...</think>\\n\\nANSWER: <ans>) fine-tuned via Pure On-Policy RFT + DFT.
  - Confidence-Gated Adaptive Two-Wave Voting (Wave 1 deterministic pass -> Wave 2 diverse self-consistency
    rollouts only when model output confidence/length signals uncertainty), minimizing mean tokens/puzzle
    (Tie-Breaker #1) while preserving multi-sample voting accuracy on hard L3 CSPs.
"""
from __future__ import annotations

import argparse
import collections
import csv
import gc
import glob
import hashlib
import json
import math
import os
import platform
import re
import time
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP

os.environ.setdefault("USE_HUB_KERNELS", "NO")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
import torch.nn.functional as F
import transformers
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer, LogitsProcessor, LogitsProcessorList

MAX_NEW_TOKENS = 1024
THINK_BUDGET_TOKENS = 910
PARAM_CAP = 2_000_000_000
HARD_WALL_LIMIT_S = 110 * 60
SAFE_TARGET_S = 102 * 60

SYSTEM = (
    "You are an expert at logic and aptitude puzzles. Solve the puzzle step by step, "
    "concisely. Finish with a final line of the form 'ANSWER: <answer>'."
)

ANSWER_RE = re.compile(r"ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)
NESTED_RE = re.compile(r"[*_`#\s]*(?:final\s+)?ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)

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
_NUM_RE = re.compile(r"^[+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?$")


def clean_post_model_answer(ans: str) -> str:
    """Clean wrapper markup from model-emitted ANSWER line without reading puzzle input."""
    if not ans:
        return ""
    s = re.sub(r"[\u200b-\u200d\u2060\ufeff]", "", str(ans))
    s = s.replace("\r", " ").replace("\n", " ").strip()
    m_box = re.fullmatch(r"\\(?:boxed|text)\{(.+)\}", s)
    if m_box:
        s = m_box.group(1).strip()
    s = re.sub(r"\s*\([^)]*\)\s*$", "", s).strip()
    prev = None
    while s != prev:
        prev = s
        s = s.strip().strip("*`\"' ")
        s = re.sub(r"[\s.。,;:!]+$", "", s)
    if s.lower() in ("<answer>", "answer", "none", "n/a", "unknown"):
        return ""
    return s[:64]


def extract_answer(text: str) -> str:
    m = ANSWER_RE.findall(text or "")
    ans = m[-1].strip().splitlines()[0].strip() if m else ""
    n = NESTED_RE.match(ans)
    while n:
        ans = n.group(1).strip()
        n = NESTED_RE.match(ans)
    return clean_post_model_answer(ans)


def canonicalize_post_model(ans: str) -> str:
    """Strictly post-model answer canonicalization for vote pooling (never reads question text)."""
    s = clean_post_model_answer(ans)
    if not s:
        return ""
    s = s.replace("\u2013", "-").replace("\u2014", "-").replace("\u2212", "-")
    low = s.lower()
    if low in _DAYS:
        return _DAYS[low]
    low_dir = re.sub(r"[\s_]+", "-", low)
    if low_dir in _DIRS:
        return _DIRS[low_dir]
    t_num = s.replace("₹", "").replace("INR", "").replace("Rs.", "").replace("Rs", "").replace("%", "").strip()
    if _NUM_RE.fullmatch(t_num):
        try:
            val = Decimal(t_num.replace(",", ""))
            if val == val.to_integral_value():
                return str(int(val))
            q = val.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
            return f"{q:.2f}".rstrip("0").rstrip(".") or "0"
        except InvalidOperation:
            pass
    return re.sub(r"\s+", " ", low)


def unique_n_params(model) -> int:
    seen = set()
    total = 0
    for p in model.parameters():
        if p.data_ptr() not in seen:
            seen.add(p.data_ptr())
            mult = 2 if p.__class__.__name__ == "Params4bit" else 1
            total += p.numel() * mult
    return total


def count_checkpoint_params_on_disk(base_path: str, adapter_path: str | None) -> int:
    """Count unique tied parameters directly from safetensors headers (used by vLLM path)."""
    from safetensors import safe_open
    cfg = AutoConfig.from_pretrained(base_path, local_files_only=True)
    tied = bool(getattr(cfg, "tie_word_embeddings", True))
    tensors: dict[str, int] = {}
    for fp in sorted(glob.glob(os.path.join(base_path, "*.safetensors"))):
        with safe_open(fp, framework="pt", device="cpu") as f:
            for k in f.keys():
                shape = f.get_slice(k).get_shape()
                n = 1
                for d in shape:
                    n *= int(d)
                tensors[k] = n
    if tied and "lm_head.weight" in tensors and "model.embed_tokens.weight" in tensors:
        del tensors["lm_head.weight"]
    total = sum(tensors.values())
    if adapter_path:
        for fp in sorted(glob.glob(os.path.join(adapter_path, "*.safetensors"))):
            with safe_open(fp, framework="pt", device="cpu") as f:
                for k in f.keys():
                    shape = f.get_slice(k).get_shape()
                    n = 1
                    for d in shape:
                        n *= int(d)
                    total += n
    return total


def weight_hashes(weights_dir: str, roots: list[str]) -> dict[str, str]:
    out = {}
    w_abs = os.path.abspath(weights_dir)
    for root in roots:
        if not root or not os.path.exists(root):
            continue
        for fp in sorted(glob.glob(os.path.join(root, "**", "*"), recursive=True)):
            if os.path.isfile(fp) and fp.endswith((".safetensors", ".bin", ".pt", ".gguf")):
                h = hashlib.sha256()
                with open(fp, "rb") as f:
                    for chunk in iter(lambda: f.read(1 << 24), b""):
                        h.update(chunk)
                try:
                    key = os.path.relpath(os.path.abspath(fp), w_abs).replace("\\", "/")
                except ValueError:
                    key = os.path.basename(fp)
                out[key] = h.hexdigest()
    return out


def resolve_weight_paths(weights_dir: str) -> tuple[str, str | None]:
    base_sub = os.path.join(weights_dir, "base")
    adap_sub = os.path.join(weights_dir, "adapter")
    if os.path.isdir(base_sub):
        return base_sub, (adap_sub if os.path.isdir(adap_sub) else None)
    return weights_dir, None


def build_prompt_firewall(tok, question: str, enable_thinking: bool = True) -> str:
    """Firewall: raw question string enters static chat template untouched."""
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}]
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def conf_from_lps(lps: list[float]) -> float:
    if len(lps) <= 1:
        return -10.0
    W = min(16, len(lps))
    step = max(1, W // 2)
    win = sorted(sum(lps[j: j + W]) / W for j in range(0, max(1, len(lps) - W + 1), step))
    k_bot = max(1, len(win) // 5)
    bot = sum(win[:k_bot]) / k_bot
    k_tail = min(12, len(lps))
    tail = sum(lps[-k_tail:]) / k_tail
    return 0.6 * bot + 0.4 * tail


def vote_samples(samples: list[dict]) -> tuple[str, str, bool]:
    valid = [s for s in samples if s["canon"] != ""]
    if not valid:
        return "", "", False
    if len(valid) == 1:
        s0 = valid[0]
        return s0["answer"], s0["canon"], (s0["n_tokens"] < 550 and s0["conf"] >= -0.12)
    nat = [s for s in valid if s["n_tokens"] < 880]
    ref = nat if len(nat) >= 2 else valid
    mean_c = sum(s["conf"] for s in ref) / len(ref)
    std_c = max(0.05, math.sqrt(sum((s["conf"] - mean_c) ** 2 for s in ref) / len(ref)))
    tally = collections.defaultdict(float)
    best_raw, best_single = {}, {}
    for s in valid:
        z = max(-2.0, min(2.0, (s["conf"] - mean_c) / std_c))
        w = max(0.5, 1.0 + 0.5 * z)
        if s["n_tokens"] >= 880:
            w *= 0.65
        c = s["canon"]
        tally[c] += w
        if c not in best_single or s["conf"] > best_single[c]:
            best_single[c] = s["conf"]
            best_raw[c] = s["answer"]
    cnt = collections.Counter(s["canon"] for s in valid)
    winner = max(
        tally.keys(),
        key=lambda c: (
            1 if cnt[c] >= 3 and cnt[c] > len(valid) // 2 else 0,
            cnt[c] if len(valid) <= 3 and cnt[c] >= 2 else 0,
            round(tally[c], 6),
            best_single[c],
        ),
    )
    top_share = tally[winner] / sum(tally.values())
    locked = (len(set(s["canon"] for s in valid)) == 1 and len(nat) >= 2) or (
        len(valid) >= 3 and top_share >= 0.75 and len(nat) >= 2
    )
    return best_raw[winner], winner, locked


class ThinkingBudgetProcessor(LogitsProcessor):
    """GPU-vectorized </think> budget enforcer, loop breaker, and optional zero-sync logprob recorder."""

    def __init__(self, tok, prompt_len: int, batch_size: int, budget: int = THINK_BUDGET_TOKENS, track_logprobs: bool = True):
        self.prompt_len = prompt_len
        self.budget = budget
        self.batch_size = batch_size
        self.track_logprobs = track_logprobs
        self.eos_id = tok.eos_token_id
        self.pad_id = tok.pad_token_id
        self.end_think_id = tok.convert_tokens_to_ids("</think>")
        self.force_ids = tok.encode("\n</think>\n\n", add_special_tokens=False)
        self.forcing_pos: dict[int, int] = {}
        self.closed_cpu: set[int] = set()
        self.closed_gpu: torch.Tensor | None = None
        self.prev_scores: torch.Tensor | None = None
        self.prev_lse: torch.Tensor | None = None
        self.lp_buf: torch.Tensor | None = None
        self.steps_recorded = 0

    @staticmethod
    def _is_looping_ids(gen: list[int]) -> bool:
        n = len(gen)
        for span in (12, 16, 20, 24):
            if n >= 3 * span and gen[-span:] == gen[-2 * span: -span] == gen[-3 * span: -2 * span]:
                return True
        return False

    def finalize_logprobs(self, gen_seqs: torch.LongTensor) -> list[list[float]]:
        bsz, total_steps = gen_seqs.shape
        if not self.track_logprobs or self.lp_buf is None or total_steps == 0:
            return [[] for _ in range(bsz)]
        if self.prev_scores is not None and self.prev_lse is not None and self.steps_recorded < total_steps:
            last_tok = gen_seqs[:, -1]
            chosen = self.prev_scores.gather(1, last_tok.unsqueeze(1)).squeeze(1).float()
            self.lp_buf[:, self.steps_recorded] = chosen - self.prev_lse
            self.steps_recorded += 1
        self.prev_scores = None
        self.prev_lse = None
        lp_cpu = self.lp_buf[:, :total_steps].cpu().tolist()
        seqs_cpu = gen_seqs.cpu().tolist()
        out: list[list[float]] = []
        for b in range(bsz):
            row_lps = []
            for tid, lp in zip(seqs_cpu[b], lp_cpu[b]):
                if tid == self.eos_id:
                    row_lps.append(float(lp))
                    break
                if tid != self.pad_id:
                    row_lps.append(float(lp))
            out.append(row_lps)
        return out

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor) -> torch.FloatTensor:
        bsz, cur_len = input_ids.shape
        gen_len = cur_len - self.prompt_len
        if self.closed_gpu is None:
            self.closed_gpu = torch.zeros(bsz, dtype=torch.bool, device=input_ids.device)
            if self.track_logprobs:
                self.lp_buf = torch.zeros((bsz, MAX_NEW_TOKENS + 4), dtype=torch.float32, device=input_ids.device)

        if gen_len > 0:
            last_tok = input_ids[:, -1]
            if self.track_logprobs and self.prev_scores is not None and self.prev_lse is not None and gen_len - 1 < self.lp_buf.shape[1]:
                chosen = self.prev_scores.gather(1, last_tok.unsqueeze(1)).squeeze(1).float()
                self.lp_buf[:, gen_len - 1] = chosen - self.prev_lse
                self.steps_recorded = gen_len
            self.closed_gpu |= (last_tok == self.end_think_id) | (last_tok == self.eos_id)

            need_cpu_check = bool(self.forcing_pos) or gen_len >= self.budget or (gen_len >= 96 and (gen_len & 31) == 0)
            if need_cpu_check:
                closed_flags = self.closed_gpu.tolist()
                for b in range(bsz):
                    if b in self.closed_cpu:
                        continue
                    if closed_flags[b] and b not in self.forcing_pos:
                        self.closed_cpu.add(b)
                        continue
                    if b not in self.forcing_pos:
                        if gen_len >= self.budget:
                            self.forcing_pos[b] = 0
                        elif gen_len >= 96 and (gen_len & 31) == 0:
                            gen_tail = input_ids[b, max(self.prompt_len, cur_len - 72):].tolist()
                            if self._is_looping_ids(gen_tail):
                                self.forcing_pos[b] = 0
                    if b in self.forcing_pos:
                        pos = self.forcing_pos[b]
                        scores[b, :] = -1e4
                        scores[b, self.force_ids[pos]] = 0.0
                        if pos + 1 >= len(self.force_ids):
                            del self.forcing_pos[b]
                            self.closed_cpu.add(b)
                            self.closed_gpu[b] = True
                        else:
                            self.forcing_pos[b] = pos + 1

        if self.track_logprobs:
            self.prev_scores = scores.to(torch.float16).clone()
            self.prev_lse = torch.logsumexp(scores.float(), dim=-1)
        return scores


def load_hf_model(base_path: str, adapter_path: str | None, use_4bit: bool):
    tok = AutoTokenizer.from_pretrained(base_path, local_files_only=True)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    major, minor = (int(x) for x in transformers.__version__.split(".")[:2])
    dtype_kw = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"
    if use_4bit:
        from transformers import BitsAndBytesConfig
        bnb = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            base_path, quantization_config=bnb, device_map={"": 0},
            local_files_only=True, attn_implementation="sdpa", **{dtype_kw: torch.float16},
        )
        if adapter_path:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False)
    else:
        model = AutoModelForCausalLM.from_pretrained(
            base_path, device_map={"": 0}, local_files_only=True,
            attn_implementation="sdpa", **{dtype_kw: torch.float16},
        )
        if adapter_path:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, adapter_path, is_trainable=False).merge_and_unload()
        model.config.tie_word_embeddings = True
        model.tie_weights()
    n_p = unique_n_params(model)
    assert n_p <= PARAM_CAP, f"Parameter cap exceeded: {n_p:,} > {PARAM_CAP:,}"
    return tok, model.eval(), n_p


@torch.inference_mode()
def hf_generate_batch(
    tok,
    model,
    prompts: list[str],
    n_samples: int,
    temperature: float,
    batch_seqs: int,
    think_budget: int = THINK_BUDGET_TOKENS,
    track_logprobs: bool = True,
):
    results = [[] for _ in prompts]
    flat = [(pi, prompts[pi]) for pi in range(len(prompts)) for _ in range(n_samples)]
    i, bs = 0, batch_seqs
    max_new = min(MAX_NEW_TOKENS, think_budget + 72)
    while i < len(flat):
        chunk = flat[i: i + bs]
        enc = tok([x[1] for x in chunk], return_tensors="pt", padding=True).to(model.device)
        plen = enc["input_ids"].shape[1]
        tbp = ThinkingBudgetProcessor(tok, plen, len(chunk), think_budget, track_logprobs=track_logprobs)
        proc = LogitsProcessorList([tbp])
        gen_kw = dict(max_new_tokens=max_new, pad_token_id=tok.pad_token_id, logits_processor=proc)
        if temperature > 1e-4:
            gen_kw.update(do_sample=True, temperature=temperature, top_p=0.95, top_k=20)
        else:
            gen_kw.update(do_sample=False, temperature=None, top_p=None, top_k=None)
        try:
            seqs_full = model.generate(**enc, **gen_kw)
        except torch.cuda.OutOfMemoryError:
            tbp.prev_scores = None
            tbp.prev_lse = None
            tbp.lp_buf = None
            del enc
            gc.collect()
            torch.cuda.empty_cache()
            if bs == 1:
                raise
            bs = max(1, bs // 2)
            continue
        seqs = seqs_full[:, plen:]
        all_lps = tbp.finalize_logprobs(seqs) if track_logprobs else [[] for _ in chunk]
        seqs_cpu = seqs.cpu().tolist()
        for b_idx, (p_idx, _) in enumerate(chunk):
            clean_ids = []
            for tid in seqs_cpu[b_idx]:
                if tid == tok.eos_token_id:
                    clean_ids.append(tid)
                    break
                if tid != tok.pad_token_id:
                    clean_ids.append(tid)
            clean_ids = clean_ids[:MAX_NEW_TOKENS]
            lps = all_lps[b_idx][:len(clean_ids)]
            conf = conf_from_lps(lps) if track_logprobs else -0.05
            txt = tok.decode(clean_ids, skip_special_tokens=True)
            ans = extract_answer(txt)
            results[p_idx].append(dict(
                text=txt, answer=ans, canon=canonicalize_post_model(ans),
                n_tokens=len(clean_ids), conf=round(conf, 4),
            ))
        del seqs_full, enc, tbp
        i += len(chunk)
    return results


@torch.inference_mode()
def hf_forced_closure(tok, model, partial_text: str) -> dict:
    snippet = partial_text[-1200:]
    msgs = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"{snippet}\n\nBased on the reasoning above, write only the final answer line in the required format."},
    ]
    pr = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    enc = tok(pr, return_tensors="pt").to(model.device)
    out = model.generate(
        **enc, max_new_tokens=48, do_sample=False,
        temperature=None, top_p=None, top_k=None, pad_token_id=tok.pad_token_id,
    )
    gen = out[0, enc["input_ids"].shape[1]:][:48]
    txt = tok.decode(gen, skip_special_tokens=True)
    ans = extract_answer(txt)
    return dict(text=txt, answer=ans, canon=canonicalize_post_model(ans), n_tokens=int(len(gen)), conf=-2.0)


def try_init_vllm(base_path: str, adapter_path: str | None, gpu_gb: float):
    """Initialize offline vLLM engine on >= 12 GB server GPUs (e.g. RTX 4000 Ada 20 GB)."""
    if gpu_gb < 12.0 or os.environ.get("DISABLE_VLLM", "") == "1":
        return None
    try:
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest
    except Exception:
        return None
    try:
        n_p = count_checkpoint_params_on_disk(base_path, adapter_path)
        assert n_p <= PARAM_CAP, f"Parameter cap exceeded: {n_p:,} > {PARAM_CAP:,}"
        tok = AutoTokenizer.from_pretrained(base_path, local_files_only=True)
        llm_kw = dict(
            model=base_path,
            tokenizer=base_path,
            dtype="float16",
            max_model_len=2560,
            gpu_memory_utilization=0.85,
            trust_remote_code=False,
            enable_lora=bool(adapter_path),
            max_lora_rank=64 if adapter_path else 16,
        )
        llm = LLM(**llm_kw)
        lora_req = LoRARequest("adapter", 1, adapter_path) if adapter_path else None
        return tok, llm, SamplingParams, lora_req, n_p
    except Exception as e:
        print(f"[vLLM] Falling back to PyTorch SDPA FP16 ({e})", flush=True)
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return None


def vllm_generate_batch(llm, SamplingParams, lora_req, prompts: list[str], n_samples: int, temperature: float):
    if temperature > 1e-4:
        sp = SamplingParams(n=n_samples, temperature=temperature, top_p=0.95, top_k=20, max_tokens=MAX_NEW_TOKENS, logprobs=1)
    else:
        sp = SamplingParams(n=n_samples, temperature=0.0, max_tokens=MAX_NEW_TOKENS, logprobs=1)
    outs = llm.generate(prompts, sp, lora_request=lora_req, use_tqdm=False)
    results = []
    for req_out in outs:
        p_samples = []
        for comp in req_out.outputs:
            tids = list(comp.token_ids)[:MAX_NEW_TOKENS]
            lps = []
            if comp.logprobs:
                for tid, lp_dict in zip(tids, comp.logprobs):
                    if lp_dict and tid in lp_dict:
                        val = lp_dict[tid]
                        lps.append(float(val.logprob if hasattr(val, "logprob") else val))
            conf = conf_from_lps(lps) if lps else (float(comp.cumulative_logprob) / max(1, len(tids)) if comp.cumulative_logprob is not None else -0.2)
            txt = comp.text
            ans = extract_answer(txt)
            p_samples.append(dict(
                text=txt, answer=ans, canon=canonicalize_post_model(ans),
                n_tokens=len(tids), conf=round(conf, 4),
            ))
        results.append(p_samples)
    return results


def vllm_forced_closure(tok, llm, SamplingParams, lora_req, partial_text: str) -> dict:
    snippet = partial_text[-1200:]
    msgs = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"{snippet}\n\nBased on the reasoning above, write only the final answer line in the required format."},
    ]
    pr = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    sp = SamplingParams(n=1, temperature=0.0, max_tokens=48)
    out = llm.generate([pr], sp, lora_request=lora_req, use_tqdm=False)[0].outputs[0]
    txt = out.text
    ans = extract_answer(txt)
    return dict(text=txt, answer=ans, canon=canonicalize_post_model(ans), n_tokens=min(48, len(out.token_ids)), conf=-2.0)


def solve(
    input_path: str,
    output_dir: str,
    weights_dir: str,
    wave1: int | None = None,
    wave2: int | None = None,
    batch_seqs: int | None = None,
):
    t0 = time.time()
    rows = [json.loads(l) for l in open(input_path, encoding="utf-8-sig") if l.strip()]
    base_path, adapter_path = resolve_weight_paths(weights_dir)

    gpu_gb = torch.cuda.get_device_properties(0).total_memory / 2**30 if torch.cuda.is_available() else 0.0
    is_server_gpu = gpu_gb >= 12.0

    # Confidence-Gated Adaptive Two-Wave Schedule (hardware-scaled, zero prompt inspection):
    # Wave 1 runs 1 deterministic concise pass; Wave 2 fires ONLY if output confidence/length is uncertain.
    if wave1 is None:
        wave1 = 1
    if wave2 is None:
        wave2 = 4 if is_server_gpu else 0
    if batch_seqs is None:
        batch_seqs = 32 if is_server_gpu else 16

    think_budget = 780 if is_server_gpu else 540
    conf_gate_thr = -0.12 if is_server_gpu else -0.58
    len_gate_max = 550 if is_server_gpu else 530

    vllm_bundle = try_init_vllm(base_path, adapter_path, gpu_gb)
    backend = "vllm_fp16" if vllm_bundle is not None else ("hf_fp16" if not (gpu_gb < 10.0) else "hf_4bit_nf4")
    if vllm_bundle is not None:
        tok, llm, SamplingParams, lora_req, n_p = vllm_bundle
        model = None
    else:
        tok, model, n_p = load_hf_model(base_path, adapter_path, use_4bit=(gpu_gb < 10.0))

    print(
        f"[solve.py] backend={backend} | params={n_p:,} (cap {PARAM_CAP:,}) | puzzles={len(rows)} | "
        f"wave1={wave1}, wave2={wave2}, batch_seqs={batch_seqs}, think_budget={think_budget}",
        flush=True,
    )

    os.makedirs(output_dir, exist_ok=True)
    cache_path = os.path.join(output_dir, ".progress_cache.jsonl")
    answers: dict[str, str] = {}
    all_gens: list[dict] = []
    total_gen_tokens = 0
    prior_wall_s = 0.0
    if os.path.exists(cache_path):
        for line in open(cache_path, encoding="utf-8"):
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
                rid = rec["id"]
                if rid in answers:
                    continue
                answers[rid] = rec["answer"]
                for g in rec["gens"]:
                    total_gen_tokens += int(g["n_tokens"])
                    all_gens.append(g)
                prior_wall_s = max(prior_wall_s, float(rec.get("elapsed_s", 0.0)))
            except Exception:
                pass
        if answers:
            print(f"[solve.py] Resumed {len(answers)}/{len(rows)} puzzles from {cache_path}", flush=True)

    prompts = [build_prompt_firewall(tok, r["question"], enable_thinking=True) for r in rows]
    tok_lens = [len(tok.encode(pr, add_special_tokens=False)) for pr in prompts]
    pending_idxs = [idx for idx in range(len(rows)) if rows[idx]["id"] not in answers]
    order = sorted(pending_idxs, key=lambda idx: tok_lens[idx])

    group_size = 256 if vllm_bundle is not None else batch_seqs
    t_gen_start = time.time()
    cache_f = open(cache_path, "a", encoding="utf-8")

    try:
        for g0 in range(0, len(order), group_size):
            elapsed = prior_wall_s + (time.time() - t0)
            if elapsed > HARD_WALL_LIMIT_S:
                print(f"[WALL GUARD] Reached {elapsed/60:.1f} min -> stopping safely before 120-min limit", flush=True)
                break
            rem_frac = max(0.0, (SAFE_TARGET_S - elapsed) / SAFE_TARGET_S)
            cur_w1 = wave1 if rem_frac > 0.15 else 1
            cur_w2 = wave2 if rem_frac > 0.30 else (2 if rem_frac > 0.18 and wave2 >= 2 else 0)
            w1_temp = 0.0 if cur_w1 == 1 else 0.65
            need_lp = (cur_w1 + cur_w2) > 1

            idxs = order[g0: g0 + group_size]
            g_prompts = [prompts[i] for i in idxs]
            if vllm_bundle is not None:
                w1 = vllm_generate_batch(llm, SamplingParams, lora_req, g_prompts, cur_w1, w1_temp)
            else:
                w1 = hf_generate_batch(
                    tok, model, g_prompts, cur_w1, w1_temp, batch_seqs,
                    think_budget=think_budget, track_logprobs=need_lp,
                )

            need_w2 = []
            chosen: list[tuple[str, list[dict]] | None] = [None] * len(idxs)
            for loc_i, samples in enumerate(w1):
                if len(samples) == 1:
                    s0 = samples[0]
                    locked = (s0["canon"] != "" and s0["n_tokens"] < len_gate_max and s0["conf"] >= conf_gate_thr)
                    ans = s0["answer"]
                else:
                    ans, _, locked = vote_samples(samples)
                if cur_w2 > 0 and not locked and (prior_wall_s + (time.time() - t0)) < HARD_WALL_LIMIT_S - 120:
                    need_w2.append(loc_i)
                else:
                    chosen[loc_i] = (ans, samples)

            if need_w2:
                w2_prompts = [g_prompts[i] for i in need_w2]
                if vllm_bundle is not None:
                    w2 = vllm_generate_batch(llm, SamplingParams, lora_req, w2_prompts, cur_w2, 0.65)
                else:
                    w2 = hf_generate_batch(
                        tok, model, w2_prompts, cur_w2, 0.65, batch_seqs,
                        think_budget=think_budget, track_logprobs=True,
                    )
                for sub_i, loc_i in enumerate(need_w2):
                    pooled = w1[loc_i] + w2[sub_i]
                    ans, _, _ = vote_samples(pooled)
                    chosen[loc_i] = (ans, pooled)

            cur_elapsed = round(prior_wall_s + (time.time() - t0), 1)
            for loc_i, row_i in enumerate(idxs):
                rid = rows[row_i]["id"]
                ans, samples = chosen[loc_i]
                if not ans and samples and (prior_wall_s + (time.time() - t0)) < HARD_WALL_LIMIT_S - 30:
                    best_part = max(samples, key=lambda s: s["conf"])
                    if vllm_bundle is not None:
                        fc = vllm_forced_closure(tok, llm, SamplingParams, lora_req, best_part["text"])
                    else:
                        fc = hf_forced_closure(tok, model, best_part["text"])
                    samples.append(fc)
                    if fc["answer"]:
                        ans = fc["answer"]
                answers[rid] = ans or ""
                rec_gens = []
                for s_idx, s in enumerate(samples):
                    nt = min(MAX_NEW_TOKENS, max(0, int(s["n_tokens"])))
                    total_gen_tokens += nt
                    g_obj = dict(id=rid, sample=s_idx, n_tokens=nt, text=s["text"])
                    all_gens.append(g_obj)
                    rec_gens.append(g_obj)
                cache_f.write(json.dumps(dict(id=rid, answer=answers[rid], elapsed_s=cur_elapsed, gens=rec_gens), ensure_ascii=False) + "\n")
            cache_f.flush()

            if vllm_bundle is None and ((g0 // group_size) % 4 == 3):
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            done_total = len(answers)
            dt_gen = max(0.1, prior_wall_s + (time.time() - t_gen_start))
            print(
                f"[{done_total}/{len(rows)}] {cur_elapsed/60:.1f} min | {total_gen_tokens/dt_gen:.1f} tok/s | "
                f"w2={len(need_w2)}/{len(idxs)} | mean {total_gen_tokens/max(1, done_total):.1f} tok/puzzle",
                flush=True,
            )
    finally:
        cache_f.close()

    if len(answers) == len(rows) and os.path.exists(cache_path):
        try:
            os.remove(cache_path)
        except OSError:
            pass
    pred_csv = os.path.join(output_dir, "predictions.csv")
    with open(pred_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "answer"])
        for r in rows:
            w.writerow([r["id"], answers.get(r["id"], "")])

    gen_jsonl = os.path.join(output_dir, "generations.jsonl")
    by_id_gens = collections.defaultdict(list)
    for g in all_gens:
        by_id_gens[g["id"]].append(g)
    with open(gen_jsonl, "w", encoding="utf-8") as f:
        for r in rows:
            for g in by_id_gens.get(r["id"], []):
                f.write(json.dumps(g, ensure_ascii=False) + "\n")

    w_sha = weight_hashes(weights_dir, [base_path] + ([adapter_path] if adapter_path else []))
    info = dict(
        n_params=n_p,
        backend=backend,
        base_model=os.path.relpath(os.path.abspath(base_path), os.path.abspath(weights_dir)).replace("\\", "/"),
        adapter=(
            os.path.relpath(os.path.abspath(adapter_path), os.path.abspath(weights_dir)).replace("\\", "/")
            if adapter_path else None
        ),
        weight_sha256=w_sha,
        n_puzzles=len(rows),
        n_answered=sum(1 for a in answers.values() if a.strip()),
        total_generated_tokens=total_gen_tokens,
        mean_generated_tokens=round(total_gen_tokens / max(1, len(rows)), 2),
        gpus=[torch.cuda.get_device_name(k) for k in range(torch.cuda.device_count())] if torch.cuda.is_available() else [],
        torch=torch.__version__,
        transformers=transformers.__version__,
        python=platform.python_version(),
        wall_seconds=round(prior_wall_s + (time.time() - t0), 1),
    )
    with open(os.path.join(output_dir, "run_info.json"), "w", encoding="utf-8") as f:
        json.dump(info, f, indent=2)
    print(
        f"DONE -> {pred_csv} ({info['n_answered']}/{len(rows)} non-empty, "
        f"{info['n_params']:,} params, mean {info['mean_generated_tokens']} tok/puzzle, {info['wall_seconds']}s)",
        flush=True,
    )
    return pred_csv


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--weights-dir", required=True)
    ap.add_argument("--wave1", type=int, default=None)
    ap.add_argument("--wave2", type=int, default=None)
    ap.add_argument("--batch-seqs", type=int, default=None)
    args, _ = ap.parse_known_args()
    solve(
        args.input,
        args.output_dir,
        args.weights_dir,
        wave1=args.wave1,
        wave2=args.wave2,
        batch_seqs=args.batch_seqs,
    )

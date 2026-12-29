"""Shared helpers: config, prompt building, model loading, answer scoring."""
import importlib.util, json, os, re, sys

# Disable HF Hub kernel auto-loading (liger-kernels requires triton, unavailable on Windows).
os.environ.setdefault("USE_HUB_KERNELS", "NO")

import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CFG = yaml.safe_load(open(os.path.join(ROOT, "training", "config.yaml"), encoding="utf-8"))
SYSTEM = CFG["system_prompt"].strip()
KIT_DIR = os.path.join(ROOT, "raw", "starter", "small_brain_big_reasoning_starter_kit")

# Official normaliser from the organisers' scorer (imported, not copied, so it cannot drift).
_spec = importlib.util.spec_from_file_location("kit_evaluate", os.path.join(KIT_DIR, "evaluate.py"))
kit_evaluate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(kit_evaluate)

# Same extraction rule as solve.py / evaluate.py: text after the LAST "ANSWER:".
ANSWER_RE = re.compile(r"ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)
NESTED_RE = re.compile(r"[*_`#\s]*(?:final\s+)?ANSWER[*_`]*\s*[:：]\s*(.+)", re.IGNORECASE)


def p(*parts):
    return os.path.join(ROOT, *parts)


def extract_answer(text):
    m = ANSWER_RE.findall(text or "")
    ans = m[-1].strip().splitlines()[0].strip() if m else ""
    n = NESTED_RE.match(ans)
    while n:
        ans = n.group(1).strip()
        n = NESTED_RE.match(ans)
    return ans[:64]


def _simple_norm(s):
    s = re.sub(r"\s+", " ", str(s).strip().strip("*`\"' ").rstrip(".")).lower()
    return re.sub(r",\s+", ",", s)


def is_correct(pred, gold, answer_type):
    """Kit answer types use the official normaliser; external free-text answers use the
    external datasets' documented rule (case, extra spaces, spaces after commas ignored)."""
    if answer_type in kit_evaluate.ANSWER_TYPES:
        try:
            a = kit_evaluate.normalize_answer(pred, answer_type)
            g = kit_evaluate.normalize_answer(gold, answer_type)
        except Exception:
            return False
        return a != "" and a == g
    return pred.strip() != "" and _simple_norm(pred) == _simple_norm(gold)


def build_prompt(tok, messages):
    """messages: [system, user] -> prompt string ending with the assistant header (non-thinking)."""
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=CFG["enable_thinking"])


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def load_model(adapter=None, for_training=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    t = CFG["train"]
    base = p(CFG["paths"]["base_model"])
    tok = AutoTokenizer.from_pretrained(base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type=t["bnb_4bit_quant_type"],
                             bnb_4bit_compute_dtype=getattr(torch, t["bnb_4bit_compute_dtype"]),
                             bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(base, quantization_config=bnb, device_map={"": 0},
                                                 dtype=torch.float16, attn_implementation="sdpa")
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter, is_trainable=for_training)
    return tok, model

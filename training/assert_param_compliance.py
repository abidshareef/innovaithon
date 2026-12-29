"""Parameter-Cap & Tie-Word-Embeddings Compliance Auditor + Safe Adapter Merger.

Prevents Fatal Disqualification Trap #1 (untying Qwen3-1.7B embeddings during merge -> 2.03B > 2.0B).
Verifies:
  1. Unique parameter count (counting tied tensors once by data_ptr) <= 2,000,000,000.
  2. config.tie_word_embeddings == True and lm_head.weight shares storage with embed_tokens.weight.
  3. On-disk safetensors do NOT duplicate lm_head.weight when tie_word_embeddings is True.
  4. SHA-256 manifest written to models/final/weight_hashes.json.
"""
import argparse, glob, hashlib, json, os, sys

os.environ.setdefault("USE_HUB_KERNELS", "NO")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import CFG, p  # noqa: E402


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def unique_param_count(model):
    seen_ptrs = set()
    total = 0
    for param in model.parameters():
        ptr = param.data_ptr()
        if ptr not in seen_ptrs:
            seen_ptrs.add(ptr)
            total += param.numel()
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None, help="Optional DoRA/LoRA adapter to merge into FP16 export")
    ap.add_argument("--export-dir", default=None, help="If set, export merged FP16 tied model here")
    args = ap.parse_args()

    import torch
    from safetensors.torch import load_file, save_file
    from transformers import AutoModelForCausalLM, AutoTokenizer

    base = p(CFG["paths"]["base_model"])
    tok = AutoTokenizer.from_pretrained(base, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.float16, device_map="cpu", local_files_only=True)

    if args.adapter:
        from peft import PeftModel
        print(f"Loading adapter from {args.adapter} and merging into FP16 base on CPU...", flush=True)
        model = PeftModel.from_pretrained(model, args.adapter, is_trainable=False)
        model = model.merge_and_unload()

    # Strictly enforce tied embeddings
    model.config.tie_word_embeddings = True
    model.tie_weights()
    assert model.lm_head.weight.data_ptr() == model.model.embed_tokens.weight.data_ptr(), "Embeddings NOT tied!"
    u_params = unique_param_count(model)
    naive_sum = sum(x.numel() for x in model.parameters())
    print(f"Unique parameters (tied once): {u_params:,} (limit: 2,000,000,000) | Naive sum: {naive_sum:,}")
    assert u_params <= 2_000_000_000, f"PARAMETER CAP EXCEEDED: {u_params:,} > 2.0B!"
    assert model.config.architectures == ["Qwen3ForCausalLM"], f"Unexpected arch: {model.config.architectures}"

    target_dir = args.export_dir
    if target_dir:
        os.makedirs(target_dir, exist_ok=True)
        model.save_pretrained(target_dir, safe_serialization=True)
        tok.save_pretrained(target_dir)
        # Verify safetensors on disk do not store duplicate lm_head.weight
        disk_tensors = 0
        for sf in sorted(glob.glob(os.path.join(target_dir, "*.safetensors"))):
            sd = load_file(sf)
            if "lm_head.weight" in sd and "model.embed_tokens.weight" in sd:
                del sd["lm_head.weight"]
                save_file(sd, sf, metadata={"format": "pt"})
            disk_tensors += sum(v.numel() for v in sd.values())
        print(f"On-disk safetensors parameter count: {disk_tensors:,}")
        assert disk_tensors <= 2_000_000_000, f"On-disk params exceed 2.0B: {disk_tensors:,}"
        hashes = {
            os.path.basename(fp): sha256_file(fp)
            for fp in sorted(glob.glob(os.path.join(target_dir, "*")))
            if os.path.isfile(fp) and fp.endswith((".safetensors", ".json", ".jinja", ".txt"))
        }
        rep = dict(
            compliant=True,
            unique_parameters=u_params,
            on_disk_parameters=disk_tensors,
            tie_word_embeddings=bool(model.config.tie_word_embeddings),
            architectures=model.config.architectures,
            sha256=hashes,
        )
        json.dump(rep, open(os.path.join(target_dir, "compliance_manifest.json"), "w"), indent=2)
        print("COMPLIANCE VERIFIED & EXPORTED ->", target_dir)
    else:
        print("COMPLIANCE VERIFIED (in-memory check passed)")


if __name__ == "__main__":
    main()

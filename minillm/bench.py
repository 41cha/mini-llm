"""Inference profiling: KV-cache, precision (FP32/BF16/INT8), torch.compile, context-vs-memory, expert skipping.

    python -m minillm.bench --name dense_s --out reports/bench_dense_s.json
"""
import argparse, copy, json, os, time
import numpy as np, torch
from .evaluate import load_run
from .data import load_split
from .train import eval_loss


def rss_mb():
    try:
        import psutil; return psutil.Process().memory_info().rss / 2**20
    except ImportError:
        return float("nan")


def kv_bytes(c, ctx, bytes_per=4):
    """Analytic KV-cache size per sequence: 2 * layers * kv_heads * head_dim * min(ctx, window)."""
    L = min(ctx, c.window) if c.window > 0 else ctx
    return 2 * c.n_layer * c.n_kv_head * (c.d_model // c.n_head) * L * bytes_per


def decode_speed(model, prompt_len=32, new=96, cache=True, bf16=False, reps=2):
    x = torch.randint(1, model.c.vocab_size, (1, prompt_len))
    best = 0
    for _ in range(reps):
        t = time.time()
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bf16):
            model.generate(x, new, temperature=1.0, use_cache=cache)
        best = max(best, new / (time.time() - t))
    return best


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--out", default=None)
    ap.add_argument("--skip", default="0,0.1,0.2,0.3,0.4")
    a = ap.parse_args()
    torch.manual_seed(0)
    model, ck = load_run(a.name); c = model.c
    va = load_split(ck["data"], "val")
    T = c.block_size
    r = {"name": a.name, "params": model.n_params(), "active_params": model.n_params(True),
         "fp32_weights_MB": model.n_params() * 4 / 2**20}
    r["decode_tok_s"] = {"fp32_nocache": decode_speed(model, cache=False),
                         "fp32_kvcache": decode_speed(model, cache=True),
                         "bf16_kvcache": decode_speed(model, cache=True, bf16=True)}
    # INT8 dynamic quantisation of Linear layers (weights int8, activations quantised on the fly)
    qm = torch.ao.quantization.quantize_dynamic(copy.deepcopy(model), {torch.nn.Linear}, dtype=torch.qint8)
    r["decode_tok_s"]["int8_kvcache"] = decode_speed(qm, cache=True)
    r["val_loss"] = {"fp32": eval_loss(model, va, 16, T, 30)}
    try:
        with torch.autocast("cpu", dtype=torch.bfloat16):
            r["val_loss"]["bf16"] = eval_loss(model, va, 16, T, 30)
    except Exception as e: r["val_loss"]["bf16"] = str(e)
    try: r["val_loss"]["int8"] = eval_loss(qm, va, 16, T, 30)
    except Exception as e: r["val_loss"]["int8"] = f"n/a: {e}"
    try:
        cm = torch.compile(copy.deepcopy(model))
        x = torch.randint(1, c.vocab_size, (16, T))
        with torch.no_grad():
            cm(x); t = time.time()
            for _ in range(5): cm(x)
            tc = 5 * 16 * T / (time.time() - t)
            m0 = model; t = time.time()
            for _ in range(5): m0(x)
            te = 5 * 16 * T / (time.time() - t)
        r["prefill_tok_s"] = {"eager": te, "compiled": tc}
    except Exception as e:
        r["prefill_tok_s"] = {"compile_error": str(e)[:200]}
    r["kv_cache_KB_vs_ctx"] = {str(L): kv_bytes(c, L) / 1024 for L in (128, 256, 512, 1024, 2048)}
    r["kv_cache_KB_vs_ctx_bf16"] = {str(L): kv_bytes(c, L, 2) / 1024 for L in (128, 256, 512, 1024, 2048)}
    r["rss_MB"] = rss_mb()
    if c.moe:  # dynamic expert skipping sweep
        r["skip_sweep"] = []
        for th in [float(s) for s in a.skip.split(",")]:
            for b in model.blocks: b.ffn.c.skip_thresh = th
            vl = eval_loss(model, va, 16, T, 30)
            r["skip_sweep"].append({"thresh": th, "val_loss": vl,
                                    "avg_experts": float(np.mean([b.ffn.stats["avg_experts"] for b in model.blocks])),
                                    "avg_cost": float(np.mean([b.ffn.stats["avg_cost"] for b in model.blocks])),
                                    "tok_s": decode_speed(model)})
        for b in model.blocks: b.ffn.c.skip_thresh = 0.0
        eval_loss(model, va, 16, T, 5)
        r["expert_load"] = [b.ffn.stats["load"].tolist() for b in model.blocks]
    print(json.dumps(r, indent=1))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True); json.dump(r, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

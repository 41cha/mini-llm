"""Train any model under a FIXED TOKEN BUDGET (same data seen by every architecture).

    python -m minillm.train --name dense_s --data tinystories --tokens 20e6
    python -m minillm.train --name moe_s --data tinystories --tokens 20e6 --moe 1 --n_experts 8 --top_k 2
"""
import argparse, dataclasses, json, math, os, time
import numpy as np, torch
from .model import GPT, Config
from .baselines import Bigram, AttnLM
from .data import load_split, load_meta

RUNS = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "runs")


def get_batch(data, B, T, gen):
    ix = torch.randint(len(data) - T - 1, (B,), generator=gen)
    x = torch.stack([torch.from_numpy(data[i:i + T].astype(np.int64)) for i in ix])
    y = torch.stack([torch.from_numpy(data[i + 1:i + T + 1].astype(np.int64)) for i in ix])
    return x, y


@torch.no_grad()
def eval_loss(model, data, B, T, iters=40, seed=123):
    model.eval()
    g = torch.Generator().manual_seed(seed)  # same eval batches for every model
    ls = []
    for _ in range(iters):
        x, y = get_batch(data, B, T, g)
        ls.append(model(x, y)[1].item())
    model.train()
    return float(np.mean(ls))


def build(kind, cfg_kwargs):
    if kind == "bigram": return Bigram(**cfg_kwargs)
    if kind == "attn": return AttnLM(**cfg_kwargs)
    return GPT(Config(**cfg_kwargs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True); ap.add_argument("--data", default="tinystories")
    ap.add_argument("--kind", default="gpt", choices=["gpt", "bigram", "attn"])
    ap.add_argument("--tokens", type=float, default=10e6)
    ap.add_argument("--batch", type=int, default=32); ap.add_argument("--lr", type=float, default=3e-3)
    ap.add_argument("--warmup", type=int, default=100); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--bf16", type=int, default=0); ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--threads", type=int, default=0)
    for f in dataclasses.fields(Config):  # every Config field is a CLI flag
        if f.name in ("vocab_size",): continue
        t = f.type if f.type in (int, float) else {"int": int, "float": float, "bool": int, "str": str}[f.type]
        ap.add_argument(f"--{f.name}", type=t, default=f.default)
    a = ap.parse_args()
    if a.threads: torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    meta = load_meta(a.data)
    kw = {f.name: getattr(a, f.name) for f in dataclasses.fields(Config) if f.name != "vocab_size"}
    kw["vocab_size"] = meta["vocab_size"]
    for k in ("moe", "tie_weights", "shared_expert", "hetero_experts"): kw[k] = bool(kw[k])
    if a.kind == "gpt": model = build("gpt", kw)
    else: model = build(a.kind, {"vocab": kw["vocab_size"], "block_size": kw["block_size"], "d_model": kw["d_model"], "n_head": kw["n_head"]})
    tr, va = load_split(a.data, "train"), load_split(a.data, "val")
    T, B = kw["block_size"], a.batch
    steps = int(a.tokens // (B * T))
    decay = [p for p in model.parameters() if p.dim() >= 2]; nodecay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": nodecay, "weight_decay": 0}],
                            lr=a.lr, betas=(0.9, 0.95))
    sched = lambda s: a.lr * (s + 1) / a.warmup if s < a.warmup else \
        0.1 * a.lr + 0.9 * a.lr * 0.5 * (1 + math.cos(math.pi * (s - a.warmup) / max(1, steps - a.warmup)))
    out = os.path.join(RUNS, a.name); os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, "log.jsonl"), "w")
    print(f"{a.name}: params={model.n_params():,} active={model.n_params(True):,} steps={steps}")
    g = torch.Generator().manual_seed(a.seed)
    t0 = time.time(); hist = []
    for s in range(steps):
        for gp in opt.param_groups: gp["lr"] = sched(s)
        x, y = get_batch(tr, B, T, g)
        with torch.autocast("cpu", dtype=torch.bfloat16, enabled=bool(a.bf16)):
            _, loss = model(x, y)
            total = loss + model.aux_loss()
        opt.zero_grad(set_to_none=True); total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if s % a.eval_every == 0 or s == steps - 1:
            vl = eval_loss(model, va, B, T)
            rec = {"step": s, "tokens": (s + 1) * B * T, "train": loss.item(), "val": vl, "time": time.time() - t0}
            log.write(json.dumps(rec) + "\n"); log.flush(); hist.append(rec)
            print(f"step {s:5d}/{steps} train {loss.item():.3f} val {vl:.3f} ppl {math.exp(vl):.1f} {rec['time']:.0f}s", flush=True)
    res = {"name": a.name, "data": a.data, "params": model.n_params(), "active_params": model.n_params(True),
           "val_loss": hist[-1]["val"], "val_ppl": math.exp(hist[-1]["val"]), "train_time_s": time.time() - t0,
           "tokens": steps * B * T, "kind": a.kind, "config": kw if a.kind == "gpt" else {}}
    json.dump(res, open(os.path.join(out, "result.json"), "w"), indent=1)
    torch.save({"model": model.state_dict(), "kind": a.kind, "config": kw, "data": a.data}, os.path.join(out, "ckpt.pt"))


if __name__ == "__main__":
    main()

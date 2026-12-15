"""Test-set evaluation: loss/ppl, bits-per-char (tokenizer-independent) and 2 downstream tasks.

Task A (continuation): given the first sentences of a TEST doc, choose the true next sentence vs a
                       sentence from another test doc (lower NLL wins). Chance = 50%.
Task B (word order):   real sentence vs. the same sentence with one adjacent word pair swapped. Chance = 50%.
"""
import argparse, json, math, os, random, re
import numpy as np, torch, torch.nn.functional as F
from tokenizers import Tokenizer
from .data import ROOT, load_split
from .train import RUNS, build, eval_loss


def load_run(name):
    ck = torch.load(os.path.join(RUNS, name, "ckpt.pt"), map_location="cpu")
    kw = ck["config"]
    model = build(ck["kind"], kw if ck["kind"] == "gpt" else
                  {"vocab": kw["vocab_size"], "block_size": kw["block_size"], "d_model": kw["d_model"], "n_head": kw["n_head"]})
    model.load_state_dict(ck["model"]); model.eval()
    return model, ck


@torch.no_grad()
def nll(model, tok, prefix_ids, text, maxlen):
    ids = tok.encode(text).ids
    seq = (prefix_ids + ids)[-maxlen:]
    x = torch.tensor([seq])
    lp = F.log_softmax(model(x[:, :-1])[0].float(), -1).gather(-1, x[:, 1:, None])[0, :, 0]
    return -lp[-len(ids):].sum().item(), len(text)


def sentences(doc):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+", doc) if 20 < len(s.strip()) < 300]


def tasks(model, data, n=300, seed=0):
    tok = Tokenizer.from_file(os.path.join(ROOT, data, "tokenizer.json"))
    docs = json.load(open(os.path.join(ROOT, data, "test.txt"), encoding="utf-8"))
    rng = random.Random(seed)
    T = model.c.block_size if hasattr(model, "c") else 256
    pool = [s for d in docs for s in sentences(d)]
    a_ok = b_ok = a_n = b_n = 0
    for d in rng.sample(docs, min(len(docs), n * 2)):
        ss = sentences(d)
        if len(ss) < 4: continue
        if a_n < n:
            pre = tok.encode(" ".join(ss[:2])).ids
            good, bad = ss[2], rng.choice(pool)
            g, b = nll(model, tok, pre, " " + good, T)[0], nll(model, tok, pre, " " + bad, T)[0]
            # per-char normalise so different lengths are comparable
            a_ok += (g / len(good)) < (b / len(bad)); a_n += 1
        if b_n < n:
            w = ss[3].split()
            if len(w) >= 5:
                sh = w[:]                      # harder than full shuffle: swap ONE adjacent pair
                while sh == w:
                    i = rng.randrange(len(w) - 1); sh[i], sh[i + 1] = sh[i + 1], sh[i]
                s = " ".join(w)
                a1 = nll(model, tok, [], s, T)[0]; a2 = nll(model, tok, [], " ".join(sh), T)[0]
                b_ok += a1 < a2; b_n += 1
    return {"task_continuation_acc": a_ok / max(a_n, 1), "task_wordorder_acc": b_ok / max(b_n, 1), "n": [a_n, b_n]}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--name", required=True); ap.add_argument("--n", type=int, default=300)
    a = ap.parse_args()
    model, ck = load_run(a.name)
    data = ck["data"]; T = ck["config"]["block_size"]
    te = load_split(data, "test")
    tl = eval_loss(model, te, 16, T, iters=60)
    meta = json.load(open(os.path.join(ROOT, data, "meta.json")))
    bpc = tl * meta["test"]["tokens"] / meta["test"]["chars"] / math.log(2)   # bits per char: comparable across tokenizers
    res = {"name": a.name, "test_loss": tl, "test_ppl": math.exp(tl), "test_bpc": bpc, **tasks(model, data, a.n)}
    r = os.path.join(RUNS, a.name, "result.json")
    base = json.load(open(r)); base.update(res); json.dump(base, open(r, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

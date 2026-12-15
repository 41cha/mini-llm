"""Data prep: stream a corpus -> split BY DOCUMENT (no leakage) -> train BPE on TRAIN ONLY -> uint16 bins.

    python -m minillm.data --corpus tinystories --docs 20000 --vocab 2048
    python -m minillm.data --corpus uk_wiki     --docs 20000 --vocab 4096
    python -m minillm.data --corpus uk_wiki     --docs 20000 --vocab 4096 --tok_from tinystories   # tokenizer-transfer ablation
"""
import argparse, hashlib, json, os, random
import numpy as np
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
EOT = "<|eot|>"


def stream_docs(corpus, n):
    from datasets import load_dataset
    if corpus == "tinystories":
        ds = load_dataset("roneneldan/TinyStories", split="train", streaming=True)
        key = "text"
    elif corpus == "uk_wiki":
        ds = load_dataset("wikimedia/wikipedia", "20231101.uk", split="train", streaming=True)
        key = "text"
    else:
        raise ValueError(corpus)
    out = []
    for ex in ds:
        t = ex[key].strip()
        if len(t) > 200:
            out.append(t)
        if len(out) >= n:
            break
    return out


def split_of(doc):  # deterministic hash split: 90/5/5, a doc lives in exactly one split
    h = int(hashlib.md5(doc[:200].encode()).hexdigest(), 16) % 100
    return "train" if h < 90 else "val" if h < 95 else "test"


def train_bpe(texts, vocab, path):
    tok = Tokenizer(models.BPE(unk_token=None))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=vocab, special_tokens=[EOT],
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(texts, tr)
    tok.save(path)
    return tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--docs", type=int, default=20000)
    ap.add_argument("--vocab", type=int, default=4096)
    ap.add_argument("--tok_from", default=None, help="reuse tokenizer trained on another corpus")
    ap.add_argument("--name", default=None)
    a = ap.parse_args()
    name = a.name or (a.corpus if not a.tok_from else f"{a.corpus}__tok_{a.tok_from}")
    d = os.path.join(ROOT, name); os.makedirs(d, exist_ok=True)
    docs = stream_docs(a.corpus, a.docs)
    random.Random(0).shuffle(docs)
    parts = {"train": [], "val": [], "test": []}
    for t in docs:
        parts[split_of(t)].append(t)
    tpath = os.path.join(d, "tokenizer.json")
    if a.tok_from:
        tok = Tokenizer.from_file(os.path.join(ROOT, a.tok_from, "tokenizer.json"))
    else:
        tok = train_bpe(parts["train"], a.vocab, tpath)  # train split only
    tok.save(tpath)
    eot = tok.token_to_id(EOT)
    meta = {"vocab_size": tok.get_vocab_size(), "eot": eot}
    for s, ts in parts.items():
        ids = []
        for enc in tok.encode_batch(ts):
            ids.extend(enc.ids + [eot])
        np.array(ids, dtype=np.uint16).tofile(os.path.join(d, f"{s}.bin"))
        with open(os.path.join(d, f"{s}.txt"), "w", encoding="utf-8") as f:
            json.dump(ts, f, ensure_ascii=False)
        meta[s] = {"docs": len(ts), "tokens": len(ids), "chars": sum(map(len, ts))}
    meta["bytes_per_token_train"] = meta["train"]["chars"] / meta["train"]["tokens"]
    json.dump(meta, open(os.path.join(d, "meta.json"), "w"), indent=1)
    print(name, json.dumps(meta, indent=1))


def load_split(name, split):
    return np.fromfile(os.path.join(ROOT, name, f"{split}.bin"), dtype=np.uint16)


def load_meta(name):
    return json.load(open(os.path.join(ROOT, name, "meta.json")))


if __name__ == "__main__":
    main()

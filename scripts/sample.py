"""python scripts/sample.py --name en_dense --prompt "Once upon a time" """
import argparse, os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
from tokenizers import Tokenizer
from minillm.evaluate import load_run
from minillm.data import ROOT

ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True); ap.add_argument("--prompt", default="Once upon a time")
ap.add_argument("--n", type=int, default=120); ap.add_argument("--temp", type=float, default=0.8)
a = ap.parse_args()
m, ck = load_run(a.name)
tok = Tokenizer.from_file(os.path.join(ROOT, ck["data"], "tokenizer.json"))
ids = torch.tensor([tok.encode(a.prompt).ids])
print(tok.decode(m.generate(ids, a.n, temperature=a.temp, top_k=40)[0].tolist()))

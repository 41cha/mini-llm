"""Stage 1 and 2 of the ladder: bigram -> single-head self-attention LM (-> full Transformer in model.py)."""
import torch, torch.nn as nn, torch.nn.functional as F


class Bigram(nn.Module):
    def __init__(self, vocab, **_):
        super().__init__()
        self.t = nn.Embedding(vocab, vocab)

    def forward(self, idx, targets=None, **_):
        logits = self.t(idx)
        loss = None if targets is None else F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def aux_loss(self): return 0.0
    def n_params(self, active=False): return sum(p.numel() for p in self.parameters())


class AttnLM(nn.Module):
    """Token + learned position embeddings -> ONE causal self-attention layer (no MLP, no norm)."""
    def __init__(self, vocab, block_size=256, d_model=128, n_head=4, **_):
        super().__init__()
        self.emb, self.pos = nn.Embedding(vocab, d_model), nn.Embedding(block_size, d_model)
        self.qkv, self.o = nn.Linear(d_model, 3 * d_model), nn.Linear(d_model, d_model)
        self.head, self.nh = nn.Linear(d_model, vocab), n_head

    def forward(self, idx, targets=None, **_):
        B, T = idx.shape
        x = self.emb(idx) + self.pos(torch.arange(T))
        q, k, v = self.qkv(x).view(B, T, 3, self.nh, -1).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2).reshape(B, T, -1)
        logits = self.head(x + self.o(y))
        loss = None if targets is None else F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss

    def aux_loss(self): return 0.0
    def n_params(self, active=False): return sum(p.numel() for p in self.parameters())

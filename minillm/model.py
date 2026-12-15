"""Mini-LLM: decoder-only Transformer written from scratch (no AutoModel).

Features: RoPE, GQA/MQA, RMSNorm, SwiGLU, sliding-window attention, weight tying,
KV-cache, dense FFN or Mixture-of-Experts (top-k router, Switch aux loss, z-loss,
shared expert, cost-aware router, dynamic expert skipping).
"""
from __future__ import annotations
import math
from dataclasses import dataclass, asdict
import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int = 4096
    block_size: int = 256
    n_layer: int = 4
    n_head: int = 4
    n_kv_head: int = 2            # 1 = MQA, n_head = MHA, otherwise GQA
    d_model: int = 128
    ffn_hidden: int = 344         # SwiGLU hidden (~8/3 * d_model)
    window: int = 0               # >0: sliding-window attention
    tie_weights: bool = True
    # --- MoE ---
    moe: bool = False
    n_experts: int = 8
    top_k: int = 2
    expert_hidden: int = 0        # 0 -> chosen so ACTIVE ffn compute matches the dense model
    shared_expert: bool = False   # always-on expert (DeepSeek-style)
    router: str = "topk"          # "topk" | "cost"  (cost = latency-aware)
    cost_lambda: float = 0.5      # strength of the cost penalty on router logits
    hetero_experts: bool = False  # experts of different widths (so cost differs)
    aux_coef: float = 0.01        # Switch load-balance loss weight
    z_coef: float = 1e-3          # router z-loss weight
    skip_thresh: float = 0.0      # inference: drop experts with gate < thresh

    def __post_init__(self):
        if self.moe and self.expert_hidden == 0:
            active = self.top_k + (1 if self.shared_expert else 0)
            self.expert_hidden = max(8, self.ffn_hidden // active)

    def to_dict(self):
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.w = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + self.eps).to(x.dtype) * self.w


def rope_cache(head_dim, max_len, base=10000.0):
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    f = torch.outer(torch.arange(max_len).float(), inv)
    return f.cos(), f.sin()  # (T, hd/2)


def apply_rope(x, cos, sin):  # x: (B,H,T,hd); cos/sin: (T,hd/2)
    x1, x2 = x[..., ::2], x[..., 1::2]
    cos, sin = cos.to(x.dtype), sin.to(x.dtype)
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), -1).flatten(-2)


class Attention(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        assert c.n_head % c.n_kv_head == 0
        self.c, self.hd = c, c.d_model // c.n_head
        self.q = nn.Linear(c.d_model, c.n_head * self.hd, bias=False)
        self.kv = nn.Linear(c.d_model, 2 * c.n_kv_head * self.hd, bias=False)
        self.o = nn.Linear(c.n_head * self.hd, c.d_model, bias=False)

    def forward(self, x, cos, sin, cache=None):
        B, T, _ = x.shape
        c = self.c
        q = self.q(x).view(B, T, c.n_head, self.hd).transpose(1, 2)
        k, v = self.kv(x).view(B, T, 2, c.n_kv_head, self.hd).permute(2, 0, 3, 1, 4)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if cache is not None:  # cache stores un-expanded KV: GQA shrinks it by n_head/n_kv_head
            if "k" in cache:
                k, v = torch.cat([cache["k"], k], 2), torch.cat([cache["v"], v], 2)
            if c.window > 0:
                k, v = k[:, :, -(c.window + T - 1):], v[:, :, -(c.window + T - 1):]
            cache["k"], cache["v"] = k, v
        S = k.shape[2]
        rep = c.n_head // c.n_kv_head
        if rep > 1:
            k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
        qi = torch.arange(S - T, S, device=x.device)[:, None]
        kj = torch.arange(S, device=x.device)[None]
        mask = kj <= qi
        if c.window > 0:
            mask &= kj > qi - c.window
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.o(y.transpose(1, 2).reshape(B, T, -1))


class SwiGLU(nn.Module):
    def __init__(self, d, h):
        super().__init__()
        self.w13 = nn.Linear(d, 2 * h, bias=False)
        self.w2 = nn.Linear(h, d, bias=False)

    def forward(self, x):
        a, b = self.w13(x).chunk(2, -1)
        return self.w2(F.silu(a) * b)


class MoE(nn.Module):
    """Token-choice top-k MoE, dropless (no capacity drop; see report for capacity discussion)."""

    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        E = c.n_experts
        if c.hetero_experts:  # widths 0.5x..1.5x so expert cost differs
            widths = [max(8, int(c.expert_hidden * s)) for s in torch.linspace(0.5, 1.5, E).tolist()]
        else:
            widths = [c.expert_hidden] * E
        self.experts = nn.ModuleList(SwiGLU(c.d_model, w) for w in widths)
        self.register_buffer("cost", torch.tensor(widths, dtype=torch.float) / (sum(widths) / E))
        self.gate = nn.Linear(c.d_model, E, bias=False)
        self.shared = SwiGLU(c.d_model, c.expert_hidden) if c.shared_expert else None
        self.aux = torch.zeros(())
        self.stats = None

    def forward(self, x):
        B, T, D = x.shape
        c = self.c
        xf = x.reshape(-1, D)
        logits = self.gate(xf).float()
        sel = logits - c.cost_lambda * self.cost if c.router == "cost" else logits
        _, topi = sel.topk(c.top_k, -1)
        probs = F.softmax(logits, -1)
        gates = probs.gather(-1, topi)
        gates = gates / gates.sum(-1, keepdim=True)
        keep = torch.ones_like(gates, dtype=torch.bool)
        if not self.training and c.skip_thresh > 0:  # dynamic expert skipping; best expert always kept
            keep = gates >= c.skip_thresh
            keep[:, 0] = True
            gates = gates * keep
            gates = gates / gates.sum(-1, keepdim=True)
        out = torch.zeros_like(xf)
        for e, ex in enumerate(self.experts):
            tok, slot = ((topi == e) & keep).nonzero(as_tuple=True)
            if tok.numel():
                out.index_add_(0, tok, ex(xf[tok]) * gates[tok, slot, None].to(xf.dtype))
        if self.shared is not None:
            out = out + self.shared(xf)
        if self.training:
            E = c.n_experts
            f = F.one_hot(topi, E).float().sum(1).mean(0) / c.top_k
            aux = E * (f * probs.mean(0)).sum()            # Switch load-balance loss
            z = torch.logsumexp(logits, -1).pow(2).mean()  # router z-loss
            self.aux = c.aux_coef * aux + c.z_coef * z
        with torch.no_grad():
            used = F.one_hot(topi, c.n_experts).float() * keep[..., None]
            self.stats = {"load": used.sum((0, 1)) / max(1, xf.shape[0]),
                          "avg_experts": keep.float().sum(-1).mean().item(),
                          "avg_cost": (used.sum(1) * self.cost).sum(-1).mean().item()}
        return out.view(B, T, D)


class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.n1, self.n2 = RMSNorm(c.d_model), RMSNorm(c.d_model)
        self.attn = Attention(c)
        self.ffn = MoE(c) if c.moe else SwiGLU(c.d_model, c.ffn_hidden)

    def forward(self, x, cos, sin, cache=None):
        x = x + self.attn(self.n1(x), cos, sin, cache)
        return x + self.ffn(self.n2(x))


class GPT(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        self.c = c
        self.emb = nn.Embedding(c.vocab_size, c.d_model)
        self.blocks = nn.ModuleList(Block(c) for _ in range(c.n_layer))
        self.norm = RMSNorm(c.d_model)
        self.head = nn.Linear(c.d_model, c.vocab_size, bias=False)
        if c.tie_weights:
            self.head.weight = self.emb.weight
        cos, sin = rope_cache(c.d_model // c.n_head, c.block_size * 4)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        self.apply(self._init)
        for n, p in self.named_parameters():  # GPT-2 style scaled residual init
            if n.endswith("attn.o.weight") or n.endswith("w2.weight"):
                nn.init.normal_(p, 0, 0.02 / math.sqrt(2 * c.n_layer))

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, 0, 0.02)

    def forward(self, idx, targets=None, caches=None, pos0=0):
        T = idx.shape[1]
        x = self.emb(idx)
        cos, sin = self.cos[pos0:pos0 + T], self.sin[pos0:pos0 + T]
        for i, b in enumerate(self.blocks):
            x = b(x, cos, sin, None if caches is None else caches[i])
        logits = self.head(self.norm(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)).float(), targets.view(-1))
        return logits, loss

    def aux_loss(self):
        return sum(b.ffn.aux for b in self.blocks) if self.c.moe else 0.0

    def n_params(self, active=False):
        total = sum(p.numel() for p in self.parameters())
        if not active or not self.c.moe:
            return total
        c = self.c
        inactive = sum(sum(p.numel() for p in b.ffn.experts.parameters()) * (c.n_experts - c.top_k) / c.n_experts
                       for b in self.blocks)
        return int(total - inactive)

    @torch.no_grad()
    def generate(self, idx, max_new, temperature=1.0, top_k=None, use_cache=True):
        """With cache: O(1) new-token cost; positions limited by RoPE table (4*block_size)."""
        self.eval()
        caches = [dict() for _ in self.blocks] if use_cache else None
        pos, inp = 0, idx
        for _ in range(max_new):
            if use_cache:
                logits, _ = self(inp, caches=caches, pos0=pos)
                pos += inp.shape[1]
            else:
                logits, _ = self(idx[:, -self.c.block_size:])
            l = logits[:, -1] / max(temperature, 1e-6)
            if top_k:
                l[l < l.topk(top_k)[0][:, -1:]] = -float("inf")
            nxt = torch.multinomial(F.softmax(l, -1), 1) if temperature > 0 else l.argmax(-1, keepdim=True)
            idx = torch.cat([idx, nxt], 1)
            inp = nxt
        return idx

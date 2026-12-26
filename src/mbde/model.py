"""MB-01 tiny GPT: 4 layers, 4 heads, d_model 256, context 128, tied embeddings (CARD §3).

Plain causal attention; each sequence is one chunk of one article, so no document mask is needed.
MB-20 adds wider and deeper shapes (SIZES); GPT() with no arguments is the MB-01 model, built and
initialised exactly as before.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB = 50257
CTX = 128
D = 256
LAYERS = 4
HEADS = 4
# MB-20's model ladder, GPT-2's shapes from 124M up; parameter counts include the tied embedding
SIZES = {"16m": dict(d=256, layers=4, heads=4), "50m": dict(d=512, layers=8, heads=8),
         "124m": dict(d=768, layers=12, heads=12), "350m": dict(d=1024, layers=24, heads=16)}


class Block(nn.Module):
    def __init__(self, d=D, heads=HEADS):
        super().__init__()
        self.d, self.heads = d, heads
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        b, t, _ = x.shape
        d, h = self.d, self.heads
        q, k, v = self.qkv(self.ln1(x)).split(d, dim=-1)
        q, k, v = (z.view(b, t, h, d // h).transpose(1, 2) for z in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(b, t, d))
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, d=D, layers=LAYERS, heads=HEADS):
        super().__init__()
        self.wte = nn.Embedding(VOCAB, d)
        self.wpe = nn.Embedding(CTX, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.ln_f = nn.LayerNorm(d)
        self.apply(self._init)

    @staticmethod
    def _init(m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, idx):
        t = idx.shape[1]
        x = self.wte(idx) + self.wpe(torch.arange(t, device=idx.device))
        for blk in self.blocks:
            x = blk(x)
        return self.ln_f(x) @ self.wte.weight.T  # tied output head


def lm_loss(model, idx):
    """Mean next-token cross-entropy over the chunk: predict tokens 1..127 from 0..126."""
    logits = model(idx[:, :-1])
    return F.cross_entropy(logits.reshape(-1, VOCAB), idx[:, 1:].reshape(-1))

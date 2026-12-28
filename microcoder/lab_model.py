"""Transparent decoder-only Transformer built using MLX primitives."""
from dataclasses import dataclass
import mlx.core as mx
import mlx.nn as nn

@dataclass(frozen=True)
class Config:
    vocab: int = 8192
    dim: int = 256
    layers: int = 4
    heads: int = 4
    kv_heads: int = 4
    ffn: int = 768

    def __post_init__(self):
        if self.dim % self.heads or self.heads % self.kv_heads or (self.dim // self.heads) % 2:
            raise ValueError("incompatible attention dimensions")

class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.heads, self.kv_heads = cfg.heads, cfg.kv_heads
        self.d = cfg.dim // cfg.heads
        self.norm1, self.norm2 = nn.RMSNorm(cfg.dim), nn.RMSNorm(cfg.dim)
        self.q = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.k = nn.Linear(cfg.dim, self.kv_heads * self.d, bias=False)
        self.v = nn.Linear(cfg.dim, self.kv_heads * self.d, bias=False)
        self.o = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.rope = nn.RoPE(self.d)
        self.gate = nn.Linear(cfg.dim, cfg.ffn, bias=False)
        self.up = nn.Linear(cfg.dim, cfg.ffn, bias=False)
        self.down = nn.Linear(cfg.ffn, cfg.dim, bias=False)

    def __call__(self, x, cache=None):
        b, t, c = x.shape
        h = self.norm1(x)
        offset = 0 if cache is None else cache[0].shape[-2]
        q = self.q(h).reshape(b,t,self.heads,self.d).transpose(0,2,1,3)
        k = self.k(h).reshape(b,t,self.kv_heads,self.d).transpose(0,2,1,3)
        v = self.v(h).reshape(b,t,self.kv_heads,self.d).transpose(0,2,1,3)
        q, k = self.rope(q, offset=offset), self.rope(k, offset=offset)
        if cache is not None:
            k = mx.concatenate([cache[0], k], axis=2)
            v = mx.concatenate([cache[1], v], axis=2)
        # Position-aware causal mask for both training and incremental decoding.
        allowed = mx.arange(offset, offset+t)[:,None] >= mx.arange(offset+t)[None,:]
        mask = mx.where(allowed, 0, -float("inf")).astype(q.dtype)
        y = mx.fast.scaled_dot_product_attention(q,k,v,scale=self.d**-0.5,mask=mask)
        x = x + self.o(y.transpose(0,2,1,3).reshape(b,t,c))
        z = self.norm2(x)
        return x + self.down(nn.silu(self.gate(z))*self.up(z)), (k,v)

class MicroCoderLab(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.embed = nn.Embedding(cfg.vocab,cfg.dim)
        self.blocks = [Block(cfg) for _ in range(cfg.layers)]
        self.norm = nn.RMSNorm(cfg.dim)

    def __call__(self, ids, cache=None, return_cache=False):
        x = self.embed(ids)
        new_cache = []
        for i, block in enumerate(self.blocks):
            x, kv = block(x, None if cache is None else cache[i])
            if return_cache:
                new_cache.append(kv)
        logits = self.embed.as_linear(self.norm(x))
        return (logits, new_cache) if return_cache else logits

import mlx.core as mx
import mlx.nn as nn

class Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__(); self.heads=heads; self.d=dim//heads
        self.norm=nn.RMSNorm(dim); self.norm2=nn.RMSNorm(dim)
        self.qkv=nn.Linear(dim,3*dim,bias=False); self.proj=nn.Linear(dim,dim,bias=False)
        self.rope=nn.RoPE(self.d); self.up=nn.Linear(dim,3*dim,bias=False); self.gate=nn.Linear(dim,3*dim,bias=False); self.down=nn.Linear(3*dim,dim,bias=False)
    def __call__(self,x):
        b,t,c=x.shape; q,k,v=mx.split(self.qkv(self.norm(x)),3,axis=-1)
        q,k,v=[z.reshape(b,t,self.heads,self.d).transpose(0,2,1,3) for z in (q,k,v)]
        q,k=self.rope(q),self.rope(k)
        mask=nn.MultiHeadAttention.create_additive_causal_mask(t).astype(q.dtype)
        y=mx.fast.scaled_dot_product_attention(q,k,v,scale=self.d**-0.5,mask=mask)
        x=x+self.proj(y.transpose(0,2,1,3).reshape(b,t,c)); z=self.norm2(x)
        return x+self.down(nn.silu(self.gate(z))*self.up(z))

class MicroCoder(nn.Module):
    def __init__(self,vocab,dim=256,layers=4,heads=4):
        super().__init__(); self.embed=nn.Embedding(vocab,dim); self.blocks=[Block(dim,heads) for _ in range(layers)]; self.norm=nn.RMSNorm(dim)
    def __call__(self,x):
        x=self.embed(x)
        for block in self.blocks: x=block(x)
        return self.embed.as_linear(self.norm(x))

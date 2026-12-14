"""Small residual heads for frozen source-local pathway features."""
import math
import torch
from torch import nn


class PrivateBlock(nn.Module):
    """Two rank-four projections and a bias-free time-bin readout (80 weights for D=8)."""
    def __init__(self,dim,rank,bins,scale,additive):
        super().__init__()
        self.scale,self.additive = scale,additive
        self.p = nn.Linear(dim,rank,bias=False)
        self.r = nn.Linear(dim,rank,bias=False)
        self.head = nn.Linear(rank,bins,bias=False)
        nn.init.zeros_(self.head.weight)

    def terms(self,x,y):
        u,v = self.p(x).tanh(),self.r(y).tanh()
        a,b = u.mean(1),v.mean(1)
        if self.scale=="global":
            return (a+b)/math.sqrt(2) if self.additive else a*b
        u,v = u-a[:,None],v-b[:,None]
        if self.additive:
            return (u.square().mean(1)+v.square().mean(1))/2
        return (u*v).mean(1)

    def forward(self,x,y):
        return self.head(self.terms(x,y))


class PrivateCorrection(nn.Module):
    """Common frozen base logits are supplied separately and never permuted."""
    def __init__(self,mode,pathways=29,dim=8,rank=4,bins=4):
        super().__init__()
        variant = mode.removeprefix("add_")
        if variant not in ("global","dense","both"):
            raise ValueError(mode)
        self.mode = mode
        self.blocks = nn.ModuleDict()
        # Construct both in a fixed order to match initializations across arms.
        for name in ("global","dense"):
            block = PrivateBlock(dim,rank,bins,name,mode.startswith("add_"))
            if variant in (name,"both"):
                self.blocks[name] = block
        self.register_buffer("location",torch.zeros(2,pathways,dim))
        self.register_buffer("scale",torch.ones(2,1,dim))

    @torch.no_grad()
    def fit_normalization(self,p,r):
        x = torch.stack((p,r))
        self.location.copy_(x.mean(1))
        self.scale.copy_((x-self.location[:,None]).square().mean((1,2)).sqrt().clamp_min(.03)[:,None])

    def normalized(self,p,r):
        x = ((torch.stack((p,r))-self.location[:,None])/self.scale[:,None]).clamp(-5,5)
        return x[0],x[1]

    def forward(self,p,r):
        a,b = self.normalized(p,r)
        return sum(block(a,b) for block in self.blocks.values())

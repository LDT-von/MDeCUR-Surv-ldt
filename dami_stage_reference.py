"""Preserve the fit-fold mean seen by each stage-one router as encoders move.

The alignment is estimated from unaugmented fitting patients only. No mean
from a validation batch or inference request is ever applied. This changes
router normalization buffers only, never encoder outputs or head parameters.
"""
from dataclasses import dataclass
import hashlib
import json

import torch


def _key(ids):
    ids=list(ids)
    if len(ids)<12 or not all(isinstance(x,str) and x.strip() for x in ids) or len(ids)!=len(set(ids)):
        raise ValueError("Expected distinct fitting identities")
    return hashlib.sha256(json.dumps(ids,ensure_ascii=False).encode("utf8")).hexdigest()


@torch.no_grad()
def projection_means(net,batches):
    mode=net.training
    net.eval()
    ids=[]
    totals=[]
    try:
        for names,x,r,n in batches:
            if len(names)!=len(x) or x.shape[1]!=1 or r.shape[1]!=1:
                raise ValueError("Use identified single-view fit batches")
            ids.extend(names)
            f=net.model.encode_batch(x,r,n)
            values=[torch.stack([f[p][:,0],f[q][:,0]],1).detach().cpu().double().sum(0)
                    for p,q in (("gp","gr"),("p","r"))]
            totals=[a+b for a,b in zip(totals,values)] if totals else values
        signature=_key(ids)
        means=tuple(x/len(ids) for x in totals)
        if not all(torch.isfinite(t).all() for t in means):
            raise FloatingPointError("Invalid fitting projections")
        return signature,means
    finally:
        net.train(mode)


@dataclass(frozen=True)
class StageReference:
    """Record immediately after warmup, before initializing continuation."""
    fit_signature: str
    warm_means: tuple
    original_centers: tuple
    scheme: str

    @classmethod
    def capture(cls,net,batches):
        if net.arm!="base" or not all(q.ready.item() and q.anchor_strength==0 for q in net.partitions):
            raise ValueError("Finish stage one before capturing its reference")
        signature,means=projection_means(net,batches)
        return cls(signature,means,tuple(q.center.detach().cpu().double().clone()
                                         for q in net.partitions),net.scheme)

    @torch.no_grad()
    def update(self,net,batches):
        """Call after each training epoch. The resulting centers are checkpointed."""
        if net.scheme!=self.scheme or not all(q.ready.item() and q.anchor_strength==0 for q in net.partitions):
            raise ValueError("Incompatible continuation")
        signature,means=projection_means(net,batches)
        if signature!=self.fit_signature:
            raise ValueError("Calibration identities or patient order changed")
        stats={}
        values=[]
        for name,q,orig,ref,now in zip(("global","dense"),net.partitions,
                                        self.original_centers,self.warm_means,means,strict=True):
            if not (orig.shape==q.center.shape==ref.shape==now.shape):
                raise ValueError("Incompatible projection shape")
            shift=now-ref
            center=(orig+shift).to(q.center)
            if not torch.isfinite(center).all():
                raise FloatingPointError("Unsafe center")
            values.append(center)
            stats[name]=float((shift/q.scale.detach().cpu().double()).abs().mean())
        for q,value in zip(net.partitions,values):
            q.center.copy_(value)
        return stats

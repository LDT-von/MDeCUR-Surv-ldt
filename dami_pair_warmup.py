"""Training-only paired discrimination before thresholding the routing scores."""
import torch
from torch.nn import functional as F


def paired_loss(path,rna,path_prob,rna_prob,orientation,temperature=.25):
    """Symmetric retrieval among training patients, with no hard-mask cutoff.

    Center each token across patients so constant pathway signatures cannot
    identify a pair. Weighted cosine removes the benefit of globally increasing
    all weights. A small floor keeps weak candidates in the gradient path.
    """
    if (path.ndim!=3 or len(path)<2 or path.shape!=rna.shape
            or path.shape!=path_prob.shape or path.shape!=rna_prob.shape
            or path.shape[1:]!=orientation.shape or not (0<temperature<=1)):
        raise ValueError("Expected aligned patients, pathway coordinates and temperature")
    def embed(x,prob):
        centered=x-x.mean(0,keepdim=True)
        standardized=centered*(centered.square().mean(0,keepdim=True)+1e-4).rsqrt()
        return F.normalize((standardized*(.05+.95*prob)).flatten(1),dim=1,eps=1e-6)
    a=embed(path,path_prob)
    b=embed(rna*orientation,rna_prob)
    logits=a@b.T/temperature
    labels=torch.arange(len(path),device=path.device)
    return .5*(F.cross_entropy(logits,labels)+F.cross_entropy(logits.T,labels))


def warmup_epoch(net, optimizer, batches, *, pair_weight=.02, evidence_weight=.02):
    """Fit reference-view retrieval and existing survival/A-B objectives together.

    Use fit-only batches with at least two distinct patients. No retrieval
    normalization or batch composition enters prediction or validation.
    """
    if net.arm!="base" or not 0<=pair_weight<=1:
        raise ValueError("Use a base warmup and nonnegative bounded pairing weight")
    net.train()
    rows=0
    totals={}
    support={}
    for x,r,n,y,c in batches:
        optimizer.zero_grad(set_to_none=True)
        out=net.model(x,r,n)
        loss,stat=net.model.objective(net.head,out,y,c,evidence_weight=evidence_weight)
        scores={}
        for name,part in zip(("global","dense"),out[1]):
            orientation=getattr(net.model,name+"_partition").orientation
            a,b=part["routes"]
            scores[name+"_pairs"]=paired_loss(part["path"][:,0],part["rna"][:,0],
                                              a["prob"],b["prob"],orientation)
        total=loss+pair_weight*sum(scores.values())
        if not torch.isfinite(total):
            raise FloatingPointError("Invalid paired warmup")
        total.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),float("inf"),error_if_nonfinite=True)
        optimizer.step()
        for k,v in dict(total=total,nll=stat["nll"],global_evidence=stat["global_evidence"],
                        dense_evidence=stat["dense_evidence"],**scores,**stat["terms"]).items():
            totals[k]=totals.get(k,0.)+len(y)*float(v.detach())
        for k,v in stat["support"].items():
            support[k]=support.get(k,0)+int(v)
        rows+=len(y)
    if not rows:
        raise ValueError("Missing training patients")
    return dict(loss={k:v/rows for k,v in totals.items()},valid_cells=support,patients=rows)

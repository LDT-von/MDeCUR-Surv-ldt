"""Frozen-projection diagnostic. No survival outcomes, model updates or file I/O.

For each modality, use a fit-only linear map from the *other* modality. Ask
whether correct patient matching improves target-coordinate agreement more
for selected common features than for the private features of the same token.
Repeat on the raw decisions before any guard. Do not count tokens as patients.
"""
import torch


def _agreements(train, validation, penalty):
    source, target = train
    source_v, target_v = validation
    def normalize(x, v):
        mu = x.mean(0)
        sd = x.std(0, correction=0).clamp_min(1e-4)
        return ((x-mu)/sd).clamp(-4,4), ((v-mu)/sd).clamp(-4,4)
    x, xv = normalize(source,source_v)
    y, yv = normalize(target,target_v)
    x, y = x.transpose(0,1), y.transpose(0,1)
    xt = x.transpose(1,2)
    w = torch.linalg.solve(xt@x + penalty * x.size(1) * torch.eye(
        x.size(2),dtype=x.dtype), xt@y)
    pred = torch.einsum("ntd,tdk->ntk",xv,w)
    a, b = yv[:,None], pred[None]
    return 2*a*b/(a.square()+b.square()+.05)


def _aggregate(a, mask):
    # Average within each role and token first, then within target patient.
    k = mask.sum(-1)
    eligible = (k>0) & (k<mask.size(-1))
    n = eligible.sum(-1)
    weight = eligible/n.clamp_min(1).double()[:,None]
    def matrix(role):
        w = role.double()/role.sum(-1,keepdim=True).clamp_min(1)
        return (a*(w*weight[...,None])[:,None]).sum((-2,-1))
    return matrix(mask),matrix(~mask),int((n>0).sum()),int(eligible.sum())


@torch.no_grad()
def role_diagnostic(train, validation, masks, *, draws=3000, seed=3, penalty=.2):
    """Pairs in path,RNA order. Each input has shape (patients,tokens,features).

    Masks are target-local. For each trial use one permutation of pairs across
    both directions and all tokens. The null interval describes permutations,
    not a confidence interval for a patient cohort or retrained models.
    """
    if len(train)!=2 or len(validation)!=2 or not masks or draws<10 or not 0<penalty<=1:
        raise ValueError("Provide two modalities and nonempty masks")
    train,validation = [tuple(x.detach().cpu().double() for x in pair)
                       for pair in (train,validation)]
    if (any(a.shape!=b.shape or a.ndim!=3 or len(a)<2 for a,b in (train,validation))
            or train[0].shape[1:]!=validation[0].shape[1:]
            or not all(t.isfinite().all() for t in (*train,*validation))):
        raise ValueError("Expected finite matching per-token projections")
    n=len(validation[0])
    idx=torch.arange(n)
    rng=torch.Generator().manual_seed(seed)
    perms=torch.stack([torch.randperm(n,generator=rng) for _ in range(draws)])
    agreements=[_agreements(train[::-1],validation[::-1],penalty),
                _agreements(train,validation,penalty)]
    def stats(common,private,count):
        if not count:
            return None
        def gain(matrix):
            diag=matrix.trace()
            return (diag-(matrix.sum()-diag)/(n-1))/count
        c,p=gain(common),gain(private)
        gap=common-private
        shuffled=gap[idx,perms].sum(-1)
        null=(shuffled-(gap.sum()-shuffled)/(n-1))/count
        return dict(common_gain=float(c),private_gain=float(p),difference=float(c-p),
                    permutation_range95=torch.quantile(null,torch.tensor(
                        [.025,.975],dtype=null.dtype)).tolist())
    results={}
    for label,pair in masks.items():
        if len(pair)!=2 or any(m.dtype!=torch.bool or m.shape!=validation[0].shape for m in pair):
            raise ValueError("Expected a pair of aligned boolean masks")
        item={}
        pooled=[]
        for side,m,a in zip(("path","rna"),pair,agreements):
            c,p,count,tokens=_aggregate(a,m.cpu())
            item[side]=dict(patients=count,tokens=tokens,metrics=stats(c,p,count))
            # Transpose the RNA-target side to permute each pair only once.
            pooled.append((c,p,count) if side=="path" else (c.T,p.T,count))
        item["combined"]=stats(*[sum(v) for v in zip(*pooled)])
        results[label]=item
    return results

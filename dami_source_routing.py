"""Source-local routing on DAMI-Surv encodings, with a batched 512-patch training path."""
import math

import torch
from torch.nn import functional as F

from dense_routed_baseline import (DAMISurv, MATCH_TEMPERATURE, ROUTED_LOSS_WEIGHTS,
                                   _supported_correlation)
from dense_routed_layers import PATH_ATTENTION_WINDOW, PAIRING_PATCH_BUDGET, excess_gate


def split_side(values, weight):
    # [patients, reference/A/B, pathways, coordinates]. Reuse this side's reference mask.
    w = weight[:, None]
    return values*w, values*(1-w)


class SourceDAMI(DAMISurv):
    """Start with a legacy warmup. Calibrate on training patients only, before continuation."""
    modes = ("fixed", "paired_dense", "static", "adaptive")

    def __init__(self, mode, **kwargs):
        super().__init__(**kwargs)
        if mode not in self.modes:
            raise ValueError(mode)
        self.mode = mode
        k,d = self.pathways.count,self.local_dim
        self.register_buffer("location", torch.zeros(2,k,d))
        self.register_buffer("spread", torch.ones(2,k,d))
        self.register_buffer("coefs", torch.zeros(2,k,2*d+1,d))
        self.register_buffer("score_scale", torch.ones(2,k,1))
        self.register_buffer("calibrated",torch.tensor(False))

    def initialize(self, checkpoint):
        missing, unexpected = self.load_state_dict(checkpoint["model_state"], strict=False)
        assert set(missing)=={"location","spread","coefs","score_scale","calibrated"} and not unexpected

    @staticmethod
    def design(z):
        z = z.clamp(-4,4)
        return torch.cat((torch.ones_like(z[...,:1]),z,z.square()-1),-1)

    @torch.no_grad()
    def calibrate(self,p,r):
        """Ridge students predict paired minus mismatched agreement from one side.

        The teacher operates on centered training projections, separately per pathway.
        Eight deterministic non-self rotations estimate the negative background. The
        ridge and pathway shrinkage are fixed and use neither endpoints nor holdout data.
        """
        if len(p) <= 8 or p.shape!=r.shape or p.ndim!=3:
            raise ValueError("Expected aligned training projections")
        both = torch.stack([p,r]).double().cpu()
        loc = both.mean(1)
        scale = both.std(1,correction=0).clamp_min(1e-4)
        self.location.copy_(loc)
        self.spread.copy_(scale)
        z = (both-loc[:,None])/scale[:,None]
        def sim(a,b):
            return 2*a*b/(a.square()+b.square()).clamp_min(1e-6)
        for side in (0,1):
            a,b = z[side],z[1-side]
            target = sim(a,b)-sum(sim(a,b.roll(j,0)) for j in range(1,9))/8
            design = self.design(a).transpose(0,1)
            lhs = design.transpose(1,2) @ design
            ridge = torch.eye(lhs.size(-1),dtype=lhs.dtype)*(.5*len(p))
            ridge[0,0] = 0
            beta = torch.linalg.solve(lhs+ridge,design.transpose(1,2)@target.transpose(0,1))
            beta = .75*beta+.25*beta.mean(0,keepdim=True)
            self.coefs[side].copy_(beta)
            spread = (design@beta).std((1,2),correction=0).clamp_min(.05)
            self.score_scale[side].copy_(spread[:,None])
        self.calibrated.fill_(True)

    def local_weights(self, values, side):
        x = values[:,0]
        if self.mode=="fixed":
            return (torch.arange(self.local_dim,device=x.device)<self.local_common).expand_as(x).to(x)
        if self.mode not in ("static","adaptive"):
            raise ValueError(self.mode)
        # Use a patient-independent ranking for the matched static calibration control.
        if self.mode=="static":
            score = self.coefs[side,:,0].expand_as(x)
        else:
            z = (x-self.location[side])/self.spread[side]
            score = torch.einsum("bki,kid->bkd",self.design(z),self.coefs[side])
        score = score / self.score_scale[side]
        if self.mode=="adaptive":
            score = score+self.dense_partition.dimension_bias
        chosen = score.topk(self.local_common,dim=-1).indices
        hard = torch.zeros_like(x).scatter_(-1,chosen,1.)
        if self.mode=="static":
            return hard
        soft = (score-score.mean(-1,keepdim=True)).sigmoid()
        return hard+(soft-soft.detach())

    def encode_batch(self, patches, rna, length):
        """Collapse independent patient/view/window axes. Ignore all padded patches."""
        b,v,n,_ = patches.shape
        w = PATH_ATTENTION_WINDOW
        if n%w or rna.shape[:2]!=(b,v):
            raise ValueError("Window or view mismatch")
        h = self.hidden
        valid = torch.arange(n,device=length.device)[None,:]<length[:,None]
        padding = ~valid.reshape(b,1,-1,w).expand(-1,v,-1,-1).reshape(-1,w)
        # Avoid all-masked attention. The dummy row is excluded again before pooling.
        padding[:,0] &= ~padding.all(-1)
        embedded = self.patch_encoder(patches).reshape(-1,w,h)
        tokens = self.fusion(embedded,src_key_padding_mask=padding).reshape(b,v,n,h)
        weights = (tokens@self.pathway_queries.T)/(math.sqrt(h)*MATCH_TEMPERATURE)
        weights = weights.masked_fill(~valid[:,None,:,None],-torch.inf).softmax(2)
        path = weights.transpose(2,3) @ tokens
        molecules = self.fusion(self.pathways(rna.flatten(0,1))).reshape(b,v,-1,h)
        return dict(gp=self.global_path(path.mean(2)).unsqueeze(2),
                    gr=self.global_rna(molecules.mean(2)).unsqueeze(2),
                    p=self.dense_path(path),r=self.dense_rna(molecules),
                    probes=tokens[:,0],valid=valid,patch=self.dense_path(tokens[:,1:]))

    @torch.no_grad()
    def paired_dense_gate(self,f):
        # Same reference bank and same probes as DAMI-Surv. Inputs exclude bank patients.
        query = f["r"][:,0]
        bank = self.dense_rna(self.fusion(self.pathways(self.reference_rna)))
        candidates = torch.cat((query[:,None],bank[None].expand(len(query),-1,-1,-1)),1)
        probes = self.dense_path(f["probes"])
        all_scores = []
        for i,length in enumerate(f["valid"].sum(1).tolist()):
            m = min(length,PAIRING_PATCH_BUDGET)
            idx = torch.linspace(0,length-1,m,device=probes.device).long()
            all_scores.append(F.pad(probes[i,idx],(0,0,0,PAIRING_PATCH_BUDGET-m)))
        patch = F.normalize(torch.stack(all_scores),dim=-1)
        scores = torch.einsum("bmd,bjkd->bjmk",patch,F.normalize(candidates,dim=-1))
        valid = f["valid"][:,:PAIRING_PATCH_BUDGET]
        weight = (scores/MATCH_TEMPERATURE).masked_fill(~valid[:,None,:,None],-torch.inf).softmax(2)
        values = (weight*scores).sum(2)
        return excess_gate(values[:,0],values[:,1:],torch.ones_like(values[:,1:,0],dtype=torch.bool))

    def predict(self,f):
        gp,gr,p,r = [f[k] for k in ("gp","gr","p","r")]
        gw = (torch.arange(self.local_dim,device=p.device)<self.local_common).expand_as(gp[:,0]).to(p)
        if self.mode=="paired_dense":
            wp, _ = self.dense_partition.weights(p[:,0],r[:,0],self.paired_dense_gate(f))
            wr = wp
        else:
            wp, wr = self.local_weights(p,0), self.local_weights(r,1)
        parts, shared, private = [], [], []
        for a,b,x,y in ((gp,gr,gw,gw),(p,r,wp,wr)):
            cp,up = split_side(a,x)
            cr,ur = split_side(b,y)
            parts.append(dict(path=a,rna=b,common_path=cp,common_rna=cr,private_path=up,
                              private_rna=ur,mp=x.bool(),mr=y.bool()))
            shared.append(((cp[:,0]+cr[:,0])/2).mean(1))
            private.extend((up[:,0].mean(1),ur[:,0].mean(1)))
        logits = self.common_head(torch.cat(shared,-1))+self.private_head(torch.cat(private,-1))
        return logits,parts

    def forward(self, patches, rna, length):
        if self.mode in ("adaptive","static") and not bool(self.calibrated):
            raise ValueError("Fit a training-only calibration first")
        f = self.encode_batch(patches,rna,length)
        logits,parts = self.predict(f)
        return logits,parts,f


def auxiliary(parts,f):
    """Same eight weighted BT terms. Require both masks to support cross-modal cells."""
    terms, support = {},{}
    for idx,scale in enumerate(("global","dense")):
        d = parts[idx]
        def group(x):
            return x if idx else x.transpose(0,1)
        for side in ("path","rna"):
            a,b = group(d[side][:,1]),group(d[side][:,2])
            mask = torch.ones_like(a,dtype=torch.bool)
            if idx and side=="path":
                a,b = f["patch"].unbind(1)
                mask = f["valid"][...,None].expand_as(a)
            key = scale+"_"+side+"_within"
            terms[key],log = _supported_correlation(a,b,mask,1,within=True)
            support[key] = log[3]
        for field,suffix,target in (("common","common",1),("private","unique",0)):
            mask = (d["mp"] & d["mr"]) if target else (~d["mp"] & ~d["mr"])
            values,logs = zip(*[_supported_correlation(group(d[field+"_path"][:,a]),
                group(d[field+"_rna"][:,b]),group(mask),target) for a in (1,2) for b in (1,2)])
            key = scale+"_"+suffix
            active = torch.stack([s[4]>0 for s in logs])
            terms[key] = (torch.stack(values)*active).sum()/active.sum().clamp_min(1)
            support[key] = sum(s[3] for s in logs)
    return sum(ROUTED_LOSS_WEIGHTS[k]*v for k,v in terms.items()),terms,support

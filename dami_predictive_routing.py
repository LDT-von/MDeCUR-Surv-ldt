"""Opt-in source-local global and pathway partition for DAMI-Surv.

Training pairs provide targets. Prediction never uses the other modality to
choose this modality's support. Anchor coordinates are explicitly marked as a
constraint, not as evidence of shared or private semantics.
"""
import torch
from torch import nn
from torch.nn import functional as F

from dense_routed_baseline import DAMISurv
from dami_source_routing import SourceDAMI, auxiliary, split_side
from dami_joint_private import JointPrivate
from cancer_parity import discrete_nll


def _agreement(x, y):
    return 2*x*y/(x.square()+y.square()).clamp_min(1e-6)


def _moments(pair):
    loc = pair.mean(1)
    scale = pair.std(1, correction=0).clamp_min(1e-4)
    z = ((pair-loc[:, None])/scale[:, None]).clamp(-4, 4)
    sign = torch.where((z[0]*z[1]).sum(0) < 0, -1., 1.).to(pair)
    return loc, scale, sign, z


def _design(z):
    return torch.cat([z, (z.square()-1)*.5], -1)


def _out_of_fold_targets(pair):
    """Hold out patients, not pathways. No patient appears in its negative bank."""
    n = pair.shape[1]
    order = torch.randperm(n, generator=torch.Generator().manual_seed(137))
    target = torch.empty_like(pair[0])
    for hold in order.chunk(4):
        keep = order[~torch.isin(order, hold)]
        loc, scale, sign, ref = _moments(pair[:, keep])
        p, r = ((pair[:, hold]-loc[:, None])/scale[:, None]).clamp(-4, 4)
        # Different deterministic nonself negatives in both directions.
        neg = torch.zeros_like(p)
        count = min(8, len(keep))
        for offset in range(count):
            j = (torch.arange(len(hold))+offset) % len(keep)
            neg += _agreement(p, ref[1,j]) + _agreement(ref[0,j], r)
        target[hold] = sign*(_agreement(p,r)-neg/(2*count))
    return target


class PredictivePartition(nn.Module):
    """One source-local conditional score per coordinate and patient/token.

    The two anchors are selected once on fit patients by the most and least
    supported coordinate of each token. Both sides share anchors, so intersections
    for the cross-view losses exist even when their other masks differ.
    """
    def __init__(self, tokens: int, dim: int):
        super().__init__()
        if type(tokens) is not int or tokens < 1 or type(dim) is not int or dim < 3:
            raise ValueError("Expected positive tokens and at least three coordinates")
        self.tokens, self.dim = tokens, dim
        self.register_buffer("center", torch.zeros(2,tokens,dim))
        self.register_buffer("scale", torch.ones(2,tokens,dim))
        self.register_buffer("orientation", torch.ones(tokens,dim))
        self.register_buffer("evidence", torch.zeros(tokens,dim))
        self.register_buffer("coefficients", torch.zeros(2,tokens,2*dim,dim))
        self.register_buffer("design_center", torch.zeros(2,tokens,2*dim))
        self.register_buffer("anchors", torch.zeros(tokens,dim,dtype=torch.int8))
        self.register_buffer("ready", torch.tensor(False))
        # Tied across pathways, separate between scales and sources. The fixed
        # per-pathway ridge initialization remains inspectable after training.
        self.adjust = nn.Parameter(torch.zeros(2,2*dim,dim))
        self.bias = nn.Parameter(torch.zeros(2,dim))
        self.register_load_state_dict_post_hook(self._validate_loaded)

    def _validate_loaded(self, module, incompatible):
        if not all(torch.isfinite(x).all() for x in (*self.parameters(), *self.buffers())):
            raise ValueError("Nonfinite partition state")
        if (self.scale<=0).any() or not (self.orientation.abs()==1).all():
            raise ValueError("Invalid partition normalization")
        if self.ready.item() and (not ((self.anchors==1).sum(-1)==1).all()
                                  or not ((self.anchors==-1).sum(-1)==1).all()
                                  or not ((self.anchors>=-1)&(self.anchors<=1)).all()):
            raise ValueError("Invalid common/private anchors")

    def _check(self,x):
        if (x.ndim!=3 or not len(x) or x.shape[1:]!=(self.tokens,self.dim)
                or not x.is_floating_point() or not torch.isfinite(x).all()):
            raise ValueError("Expected finite [patients,tokens,dim] projections")

    @torch.no_grad()
    def calibrate(self,p,r):
        if self.ready.item():
            raise RuntimeError("Calibration is immutable; start a new training fold")
        self._check(p)
        self._check(r)
        if p.shape!=r.shape or len(p)<12:
            raise ValueError("Use at least twelve aligned fit patients")
        pair = torch.stack([p.detach().cpu().double(),r.detach().cpu().double()])
        target = _out_of_fold_targets(pair)
        loc, scale, sign, z = _moments(pair)
        mean = target.mean(0)
        # Stable order also handles equal evidence without colliding anchors.
        order = mean.argsort(dim=-1, descending=True, stable=True)
        anchors = torch.zeros_like(self.anchors,device="cpu")
        anchors.scatter_(-1,order[:,:1],1)
        anchors.scatter_(-1,order[:,-1:],-1)
        design = _design(z)
        center = design.mean(1)
        a = (design-center[:,None]).transpose(1,2)
        penalty = .5*len(p)*torch.eye(2*self.dim, dtype=a.dtype)
        gram = a.transpose(-1,-2)@a + penalty
        rhs = a.transpose(-1,-2)@(target-mean).transpose(0,1)
        coefs = torch.linalg.solve(gram,rhs)
        values = dict(center=loc,scale=scale,orientation=sign,evidence=mean,
                      anchors=anchors,coefficients=coefs,design_center=center)
        for k,v in values.items():
            if not torch.isfinite(v.to(getattr(self,k))).all():
                raise ValueError("Unsafe calibration statistic")
        for k,v in values.items():
            getattr(self,k).copy_(v)
        self.ready.fill_(True)

    def standardize(self,x,side):
        return ((x-self.center[side])/self.scale[side]).clamp(-4,4)

    def route(self,x,side):
        if not self.ready.item():
            raise RuntimeError("Calibrate on fit patients first")
        if type(side) is not int or side not in (0,1):
            raise ValueError("Use side 0 or 1")
        self._check(x)
        z = self.standardize(x,side)
        feat = _design(z)-self.design_center[side]
        beta = self.coefficients[side]+self.adjust[side]
        score = self.evidence+self.bias[side]+torch.einsum("bki,kid->bkd",feat,beta.to(feat))
        if not torch.isfinite(score).all():
            raise FloatingPointError("Nonfinite routing score")
        prob = torch.sigmoid((score-.30)/.15)
        natural = score>.30
        mask = (natural | (self.anchors==1)) & (self.anchors!=-1)
        # No straight-through gradient for decisions that are actually fixed.
        free = self.anchors==0
        weight = mask.to(x)+(prob-prob.detach()).to(x)*free
        return dict(weight=weight,mask=mask,prob=prob,score=score,
                    forced=mask!=natural,natural=natural)

    def split(self,p,r):
        if p.ndim!=4 or p.shape!=r.shape or p.size(1) not in (1,3):
            raise ValueError("Use aligned reference or reference/A/B encodings")
        if not torch.isfinite(p).all() or not torch.isfinite(r).all():
            raise ValueError("All feature views must be finite")
        a,b = self.route(p[:,0],0),self.route(r[:,0],1)
        cp,up = split_side(p,a["weight"])
        cr,ur = split_side(r,b["weight"])
        return dict(path=p,rna=r,common_path=cp,common_rna=cr,private_path=up,
                    private_rna=ur,mp=a["mask"],mr=b["mask"],routes=(a,b))

    def evidence_loss(self,part):
        """Fit conditional scores to stopped, paired-minus-shuffled A/B evidence."""
        p,r = part["path"],part["rna"]
        if p.shape[1]!=3 or len(p)<2:
            raise ValueError("Two augmented views and nonself negatives required")
        with torch.no_grad():
            x = self.standardize(p[:,1:],0)
            y = self.standardize(r[:,1:],1).flip(1)
            matched = _agreement(x,y)
            n = min(4,len(p)-1)
            neg = sum(_agreement(x,y.roll(i,0))+_agreement(x.roll(i,0),y)
                      for i in range(1,n+1))/(2*n)
            target = self.orientation*(matched-neg).mean(1)
        return sum(F.smooth_l1_loss(side["score"],target) for side in part["routes"])/2


class PredictiveDAMI(DAMISurv):
    """DAMI encoders and survival heads with independently calibrated partitions."""
    encode_batch = SourceDAMI.encode_batch

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.global_partition = PredictivePartition(1,self.local_dim)
        self.dense_partition = PredictivePartition(self.pathways.count,self.local_dim)

    def initialize(self,checkpoint):
        """Import a legacy warmup only. New router state is never imported here."""
        if self.global_partition.ready or self.dense_partition.ready:
            raise RuntimeError("Cannot reset calibrated weights")
        state = checkpoint["model_state"]
        prefix = ("global_partition.","dense_partition.")
        old = {key for key in state if key.startswith(prefix)}
        if old!={p+"dimension_bias" for p in prefix}:
            raise ValueError("Expected original DAMI partition keys")
        expected = {k for k in self.state_dict() if k.startswith(prefix)}
        missing,extra = self.load_state_dict({k:v for k,v in state.items() if k not in old},strict=False)
        if set(missing)!=expected or extra:
            raise ValueError("Incompatible warmup")

    @torch.no_grad()
    def calibrate_fit(self,batches):
        """Batches contain reference views from the fitting partition only."""
        was_training = self.training
        self.eval()
        rows = []
        try:
            for x,r,length in batches:
                if x.size(1)!=1 or r.size(1)!=1:
                    raise ValueError("Calibration uses reference views only")
                f = self.encode_batch(x,r,length)
                rows.append([f[k][:,0].cpu() for k in ("gp","gr","p","r")])
            if not rows:
                raise ValueError("Empty calibration")
            gp,gr,p,r = [torch.cat(v) for v in zip(*rows)]
            self.global_partition.calibrate(gp,gr)
            self.dense_partition.calibrate(p,r)
        finally:
            self.train(was_training)

    def predict(self,f):
        parts = [self.global_partition.split(f["gp"],f["gr"]),
                 self.dense_partition.split(f["p"],f["r"])]
        common, private = [], []
        for part,router in zip(parts,(self.global_partition,self.dense_partition)):
            # Orientation is fit-only. Store the original side for exact reconstruction.
            shared = part["common_path"][:,0]+part["common_rna"][:,0]*router.orientation
            common.append(shared.mean(1)/2)
            private.extend(part[k][:,0].mean(1) for k in ("private_path","private_rna"))
        logits = self.common_head(torch.cat(common,-1))+self.private_head(torch.cat(private,-1))
        return logits,parts

    def forward(self,patches,rna,length):
        if (patches.ndim!=4 or rna.ndim!=3 or length.shape!=(len(patches),)
                or length.dtype not in (torch.int32,torch.int64) or (length<=0).any()
                or (length>patches.size(2)).any() or patches.shape[:2]!=rna.shape[:2]):
            raise ValueError("Invalid input views or patch lengths")
        f = self.encode_batch(patches,rna,length)
        baseline,parts = self.predict(f)
        return baseline,parts,f

    def objective(self,head,output,y,c,*,alpha=.5,evidence_weight=.02):
        """Original 8 weighted terms plus global and dense prediction objectives."""
        baseline,parts,f = output
        if not isinstance(head,JointPrivate):
            raise TypeError("Use a JointPrivate head, including arm='base' for warmup")
        if not 0<=evidence_weight<=1:
            raise ValueError("Invalid evidence weight")
        logits,delta = head.from_dense(baseline,parts[1])
        nll = discrete_nll(logits,y,c,alpha=alpha)
        routers = (self.global_partition,self.dense_partition)
        aligned = [dict(d,common_rna=d["common_rna"]*q.orientation) for d,q in zip(parts,routers)]
        aux,terms,support = auxiliary(aligned,f)
        ev = [q.evidence_loss(d) for d,q in zip(parts,routers)]
        total = nll + aux + evidence_weight*sum(ev)
        if not torch.isfinite(total):
            raise FloatingPointError("Invalid training loss")
        return total,dict(nll=nll,aux=aux,terms=terms,support=support,
                          global_evidence=ev[0],dense_evidence=ev[1],logits=logits,delta=delta)

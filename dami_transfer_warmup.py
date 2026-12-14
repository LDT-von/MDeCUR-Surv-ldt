"""Fit-only cross-prediction and private-residual training for DAMI stage one.

All paired regressions operate on projected reference tokens of fit patients.
A patient's teacher never sees that patient's inputs in the regression fit.
Teachers are temporary and are not carried into inference or stage two.
"""
from dataclasses import dataclass
import math
import torch
from torch.nn import functional as F

from dami_predictive_routing import PredictivePartition, _design
from dami_predictive_training import PredictiveSurvival
from dami_pair_warmup import paired_loss


def _ridge(x, y, penalty):
    # [patients, tokens, coordinates], all regressions have centered inputs.
    a,b=x.transpose(0,1),y.transpose(0,1)
    gram=a.transpose(1,2)@a
    eye=torch.eye(x.size(-1),dtype=a.dtype,device=a.device)
    return torch.linalg.solve(gram+penalty*len(x)*eye,a.transpose(1,2)@b)


@dataclass(frozen=True)
class Teachers:
    """CPU statistics indexed by fold. Eligible rows are local fit positions."""
    fold: torch.Tensor
    center: torch.Tensor
    scale: torch.Tensor
    maps: torch.Tensor

    def select(self, rows, like):
        ix=torch.as_tensor(rows,device="cpu")
        if (ix.ndim!=1 or ix.dtype!=torch.long or ix.numel()!=len(like)
                or int(ix.min())<0 or int(ix.max())>=len(self.fold)
                or len(ix.unique())!=len(ix)):
            raise ValueError("Invalid or duplicate local fit positions")
        fold=self.fold[ix]
        return tuple(t[fold].to(like) for t in (self.center,self.scale,self.maps))


@torch.no_grad()
def fit_teachers(path,rna):
    """Four patient folds, both directions, one D-to-D map per token."""
    if (path.ndim!=3 or path.shape!=rna.shape or len(path)<12
            or not path.is_floating_point() or not rna.is_floating_point()
            or not torch.isfinite(path).all() or not torch.isfinite(rna).all()):
        raise ValueError("Expected at least 12 finite aligned training projections")
    pair=torch.stack([x.detach().cpu().double() for x in (path,rna)],dim=1)
    order=torch.randperm(len(pair),generator=torch.Generator().manual_seed(137))
    fold=torch.empty(len(pair),dtype=torch.long)
    centers,scales,maps=[],[],[]
    for f,hold in enumerate(torch.tensor_split(order,4)):
        keep=order[~torch.isin(order,hold)]
        fold[hold]=f
        train=pair[keep]
        center=train.mean(0)
        scale=train.std(0,correction=0).clamp_min(1e-4)
        x,y=((train-center)/scale).clamp(-4,4).unbind(1)
        centers.append(center)
        scales.append(scale)
        maps.append(torch.stack([_ridge(x,y,.2),_ridge(y,x,.2)]))
    result=Teachers(fold,torch.stack(centers),torch.stack(scales),torch.stack(maps))
    if not all(torch.isfinite(t).all() for t in (result.center,result.scale,result.maps)):
        raise FloatingPointError("Invalid cross-fit statistics")
    return result


def _predict(x,w):
    return torch.einsum("bkf,bkfd->bkd",x,w)


@torch.no_grad()
def transfer_targets(p,r,bank):
    """Signed agreement of the observed feature with its held-out prediction.

    A ridge map can change sign and mix coordinates. Predicting zero provides
    zero evidence. Evidence can be negative for a wrong prediction.
    """
    pair=torch.stack([x.detach().cpu().double() for x in (p,r)],1)
    center,scale,maps=bank.select(torch.arange(len(pair)),pair)
    z=((pair-center)/scale).clamp(-4,4)
    targets=[]
    for i in (0,1):
        pred=_predict(z[:,1-i],maps[:,1-i])
        truth=z[:,i]
        targets.append(2*truth*pred/(truth.square()+pred.square()+.05))
    return torch.stack(targets)


class TransferPartition(PredictivePartition):
    """Separate side-specific evidence. Fixed anchors expire during warmup."""
    def __init__(self,tokens,dim,*,scheme="transfer"):
        super().__init__(tokens,dim)
        if scheme not in ("agreement","transfer"):
            raise ValueError("Unknown calibration")
        self.scheme=scheme
        self.register_buffer("side_evidence",torch.zeros(2,tokens,dim))
        self.register_buffer("transfer_calibration",torch.tensor(scheme=="transfer"))
        # Transient, never a checkpointed or inference-time dependency.
        self.anchor_strength=0.

    def _validate_loaded(self,module,incompatible):
        super()._validate_loaded(module,incompatible)
        if bool(self.transfer_calibration)!=(self.scheme=="transfer"):
            raise ValueError("Calibration scheme differs from saved weights")

    @torch.no_grad()
    def calibrate(self,p,r):
        super().calibrate(p,r)
        if self.scheme=="agreement":
            self.side_evidence.copy_(self.evidence.expand_as(self.side_evidence))
            return
        pair=torch.stack([p.detach().cpu().double(),r.detach().cpu().double()])
        target=transfer_targets(p,r,fit_teachers(p,r))
        mean=target.mean(1)
        center=pair.mean(1)
        scale=pair.std(1,correction=0).clamp_min(1e-4)
        features=_design(((pair-center[:,None])/scale[:,None]).clamp(-4,4))
        features=features-features.mean(1,keepdim=True)
        weights=torch.stack([_ridge(features[i],target[i]-mean[i],.25) for i in (0,1)])
        if not (torch.isfinite(weights).all() and torch.isfinite(mean).all()):
            raise FloatingPointError("Invalid transfer calibration")
        self.side_evidence.copy_(mean)
        self.evidence.copy_(mean.mean(0))
        self.coefficients.copy_(weights)
        order=mean.mean(0).argsort(dim=-1,descending=True,stable=True)
        self.anchors.zero_()
        self.anchors.scatter_(-1,order[:,:1].to(self.anchors.device),1)
        self.anchors.scatter_(-1,order[:,-1:].to(self.anchors.device),-1)

    def route(self,x,side):
        if not self.ready.item():
            raise RuntimeError("Calibrate using training patients first")
        if type(side) is not int or side not in (0,1):
            raise ValueError("Expected side 0 or 1")
        self._check(x)
        feat=_design(self.standardize(x,side))-self.design_center[side]
        beta=self.coefficients[side]+self.adjust[side]
        score=self.side_evidence[side]+self.bias[side]+torch.einsum("bki,kid->bkd",feat,beta.to(feat))
        if not torch.isfinite(score).all():
            raise FloatingPointError("Invalid transfer score")
        prob=torch.sigmoid((score-.30)/.15)
        natural=score>.30
        strength=self.anchor_strength if self.training else 0.
        if not 0<=strength<=1:
            raise ValueError("Invalid warmup strength")
        # Training only. At the first update the inherited anchor identities
        # win. No identity or minimum-mass target is used once strength is 0.
        margin=score-.30
        if strength:
            margin=torch.where(self.anchors==0,margin,
                               (1-strength)*margin+strength*.30*self.anchors.to(x))
        chosen=margin>0
        # Protect each side separately. No fixed quota or forced intersection.
        top=F.one_hot(margin.argmax(-1),self.dim).bool()
        low=F.one_hot(margin.argmin(-1),self.dim).bool()
        empty=~chosen.any(-1,keepdim=True)
        full=chosen.all(-1,keepdim=True)
        mask=(chosen|(empty&top))&~(full&low)
        weight=mask.to(x)+(prob-prob.detach()).to(x)
        return dict(weight=weight,mask=mask,prob=prob,score=score,natural=natural,
                    forced=mask!=natural,emergency=mask!=chosen)


class TransferSurvival(PredictiveSurvival):
    """Unchanged DAMI backbone, eight A/B terms and JointPrivate readout."""
    def __init__(self,kwargs,arm="base",head_seed=3,*,scheme="transfer"):
        super().__init__(kwargs,arm,head_seed)
        self.scheme=scheme
        self.model.global_partition=TransferPartition(1,self.model.local_dim,scheme=scheme)
        self.model.dense_partition=TransferPartition(self.model.pathways.count,self.model.local_dim,scheme=scheme)

    @property
    def partitions(self):
        return self.model.global_partition,self.model.dense_partition

    @torch.no_grad()
    def calibrate(self,fit_batches,*,warmup=None):
        if warmup is not None:
            if (warmup.get("format")!="transfer_v1" or warmup.get("scheme")!=self.scheme
                    or warmup.get("arm")!="base"):
                raise ValueError("Use an identically calibrated transfer warmup")
            # The inherited loader loads the concrete subclass state strictly.
            warmup=dict(warmup,format="predictive_v1")
        super().calibrate(fit_batches,warmup=warmup)

    def checkpoint(self):
        if any(q.anchor_strength for q in self.partitions):
            raise RuntimeError("Finish the warmup schedule before exporting")
        return dict(super().checkpoint(),format="transfer_v1",scheme=self.scheme)

    @classmethod
    def restore(cls,state,device="cpu"):
        if state.get("format")!="transfer_v1":
            raise ValueError("Expected a transfer checkpoint")
        obj=cls(state["model_kwargs"],state["arm"],scheme=state["scheme"])
        obj.model.load_state_dict(state["model_state"],strict=True)
        obj.head.load_state_dict(state["head_state"],strict=True)
        if not all(q.ready.item() for q in obj.partitions) or not obj.head.ready.item():
            raise ValueError("Missing calibration")
        return obj.to(device).eval()


@torch.no_grad()
def snapshot_teachers(net,fit_batches):
    """Rows must be in the same fit order as local indices in transfer_epoch."""
    if net.arm!="base" or not all(q.ready.item() for q in net.partitions):
        raise ValueError("A calibrated first-stage network is required")
    training=net.training
    net.eval()
    rows=[]
    try:
        for x,r,n in fit_batches():
            if x.shape[1]!=1 or r.shape[1]!=1:
                raise ValueError("Fit reference views only")
            f=net.model.encode_batch(x,r,n)
            rows.append([f[k][:,0].cpu() for k in ("gp","gr","p","r")])
        if not rows:
            raise ValueError("Missing fit references")
        gp,gr,p,r=[torch.cat(items) for items in zip(*rows)]
        return fit_teachers(gp,gr),fit_teachers(p,r)
    finally:
        net.train(training)


def learning_terms(part,bank,rows):
    """Paired transfer, own residual recovery, and weak nonempty score margins.

    A/B targets and regressions are detached. Source A predicts opposite B
    and its own B residual, then reverse the two views. No target uses y or c.
    """
    path,rna=part["path"],part["rna"]
    if path.shape!=rna.shape or path.ndim!=4 or path.size(1)!=3:
        raise ValueError("Expected reference/A/B projected tokens")
    center,scale,maps=bank.select(rows,path)
    pair=torch.stack([path[:,1:],rna[:,1:]],1)
    z=((pair-center[:,:,None])/scale[:,:,None]).clamp(-4,4)
    losses=[]
    for i,route in enumerate(part["routes"]):
        w=route["prob"]
        s=route["score"]
        guard=F.relu(.35-s.amax(-1)).square().mean()+F.relu(s.amin(-1)-.25).square().mean()
        for a,b in ((0,1),(1,0)):
            source=z[:,i,a]
            target=z[:,1-i,b].detach()
            residual=z[:,i,b].detach()-_predict(target,maps[:,1-i])
            shared_prediction=_predict(source*w,maps[:,i])
            private_prediction=source*(1-w)
            losses.append(torch.stack([F.smooth_l1_loss(shared_prediction,target),
                                       F.smooth_l1_loss(private_prediction,residual),guard]))
    return dict(zip(("transfer","residual","margin"),torch.stack(losses).mean(0).unbind()))


def transfer_epoch(net,optimizer,batches,teachers,*,epoch,epochs,steps,
                   transfer_weight=.05,pair_weight=.02,evidence_weight=.02):
    """Training batches are (local_fit_positions, x, r, lengths, bin, censored).

    Zero-based epoch, one pass over every fit patient. Rebuild teachers at each
    epoch boundary. Stage two reuses the inherited train_epoch without teachers.
    """
    if (net.arm!="base" or not 0<=epoch<epochs or steps<1 or epochs*steps<2
            or len(teachers)!=2 or not all(math.isfinite(v) and 0<=v<=1
                for v in (transfer_weight,pair_weight,evidence_weight))):
        raise ValueError("Invalid stage-one settings")
    n=len(teachers[0].fold)
    if len(teachers[1].fold)!=n:
        raise ValueError("Both scales must use the same training patients")
    def check_rows(rows,count,seen):
        index=torch.as_tensor(rows,device="cpu")
        if (index.ndim!=1 or index.dtype!=torch.long or len(index)!=count or count<2
                or (index<0).any() or (index>=n).any() or len(index.unique())!=count
                or seen[index].any()):
            raise ValueError("Visit each fit row exactly once")
        seen[index]=True
    # Preflight materialized batches. Generated patch batches are streamed so
    # holding the whole fit fold in GPU memory is never necessary.
    if isinstance(batches,(list,tuple)):
        seen=torch.zeros(n,dtype=torch.bool)
        for b in batches:
            check_rows(b[0],len(b[1]),seen)
        if len(batches)!=steps or not seen.all():
            raise ValueError("Visit each fit row exactly once")
    seen=torch.zeros(n,dtype=torch.bool)
    net.train()
    sums,counts,history={},{},[]
    for j,(rows,x,r,length,y,c) in enumerate(batches):
        check_rows(rows,len(x),seen)
        if j>=steps or (j==steps-1)!=bool(seen.all()):
            raise ValueError("Incorrect step budget")
        strength=1-(epoch*steps+j)/(epochs*steps-1)
        for q in net.partitions:
            q.anchor_strength=strength
        optimizer.zero_grad(set_to_none=True)
        out=net.model(x,r,length)
        total,stat=net.model.objective(net.head,out,y,c,evidence_weight=evidence_weight)
        log=dict(nll=stat["nll"],global_evidence=stat["global_evidence"],
                 dense_evidence=stat["dense_evidence"],**stat["terms"])
        for name,q,part,bank in zip(("global","dense"),net.partitions,out[1],teachers):
            a,b=part["routes"]
            pairs=paired_loss(part["path"][:,0],part["rna"][:,0],
                              a["prob"],b["prob"],q.orientation)
            terms=learning_terms(part,bank,rows)
            total=total+pair_weight*pairs+transfer_weight*sum(terms.values())
            log[name+"_pairs"]=pairs
            log.update({name+"_"+k:v for k,v in terms.items()})
        if not torch.isfinite(total):
            raise FloatingPointError("Nonfinite stage-one loss")
        total.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),float("inf"),error_if_nonfinite=True)
        history.append(dict(strength=strength,
                        gradient=[float(q.adjust.grad.norm()) for q in net.partitions]))
        optimizer.step()
        for k,v in dict(total=total,**log).items():
            sums[k]=sums.get(k,0.)+len(rows)*float(v.detach())/n
        for k,v in stat["support"].items():
            counts[k]=counts.get(k,0)+int(v)
    if len(history)!=steps or not seen.all():
        raise ValueError("Incomplete fit epoch")
    return dict(patients=n,loss=sums,valid_cells=counts,steps=history)

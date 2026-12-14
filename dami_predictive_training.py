"""Two-stage training helpers for the isolated predictive routing experiment.

The caller supplies only fitting rows to calibrate() and train_epoch(). Batches
are (patches, RNA, lengths) with one reference view during calibration and
prediction, three views during optimization. No dataset paths are embedded.
"""
from copy import deepcopy
import torch
from torch import nn

from dami_predictive_routing import PredictiveDAMI, JointPrivate
from dami_joint_private import branch_gradient
from cancer_parity import discrete_nll


class PredictiveSurvival(nn.Module):
    """Use arm='base' during warmup. A joint head starts with zero correction."""
    def __init__(self, kwargs, arm="base", head_seed=3):
        super().__init__()
        self.config = deepcopy(kwargs)
        self.model = PredictiveDAMI(**kwargs)
        self.arm = arm
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(head_seed)
            self.head = JointPrivate(arm, pathways=self.model.pathways.count,
                                     dim=self.model.local_dim, bins=self.model.bins)

    @torch.no_grad()
    def calibrate(self, fit_batches, *, warmup=None):
        """fit_batches must be a fresh iterator factory for training references."""
        if not callable(fit_batches):
            raise TypeError("Supply a factory for fit-only reference batches")
        if self.model.global_partition.ready or self.model.dense_partition.ready:
            raise RuntimeError("Do not refit calibration")
        if warmup is not None:
            if warmup.get("model_kwargs")!=self.config:
                raise ValueError("Warmup model configuration differs")
            if warmup.get("format")=="predictive_v1":
                if warmup["arm"]!="base":
                    raise ValueError("Only a base warmup may start a new continuation")
                self.model.load_state_dict(warmup["model_state"],strict=True)
                if not self.model.global_partition.ready or not self.model.dense_partition.ready:
                    raise ValueError("Missing training reference statistics")
            else:
                self.model.initialize(warmup)
        if not self.model.global_partition.ready:
            self.model.calibrate_fit(fit_batches())
        if self.arm!="base":
            was_training = self.training
            self.eval()
            try:
                features = []
                for x,r,n in fit_batches():
                    if x.size(1)!=1 or r.size(1)!=1:
                        raise ValueError("Reference views only")
                    d = self.model(x,r,n)[1][1]
                    features.append((d["private_path"][:,0],d["private_rna"][:,0]))
                if not features:
                    raise ValueError("Empty training references")
                self.head.fit_train_reference(*(torch.cat(col) for col in zip(*features)))
            finally:
                self.train(was_training)

    def forward(self, x, r, n):
        baseline,parts,_ = self.model(x,r,n)
        logits,delta = self.head.from_dense(baseline,parts[1])
        return dict(logits=logits,baseline=baseline,delta=delta,parts=parts)

    def optimizer(self, lr=.0005, head_lr=.003, decay=.0005):
        groups = [dict(params=self.model.parameters(),lr=lr)]
        if self.arm!="base":
            groups.append(dict(params=self.head.parameters(),lr=head_lr))
        return torch.optim.AdamW(groups,weight_decay=decay)

    def train_epoch(self, optimizer, batches, *, evidence_weight=.02, alpha=.5):
        """Each batch contains (x, r, lengths, event_time_bin, censorship)."""
        self.train()
        totals,counts,gradients = {},{},[]
        observed = 0
        watch = dict(global_router=self.model.global_partition.adjust,
                     dense_router=self.model.dense_partition.adjust,
                     path=self.model.patch_encoder[0].weight,
                     rna=self.model.pathways.encoders[0][0].weight)
        for x,r,n,y,c in batches:
            if x.shape[1]!=3 or r.shape[1]!=3 or len(y)!=len(x) or len(c)!=len(x):
                raise ValueError("Training requires aligned patients and three views")
            optimizer.zero_grad(set_to_none=True)
            output = self.model(x,r,n)
            loss,info = self.model.objective(self.head,output,y,c,
                                           alpha=alpha,evidence_weight=evidence_weight)
            direct = branch_gradient(output[0],info["delta"],watch,
                                     lambda z:discrete_nll(z,y,c,alpha=alpha))
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(),float("inf"),error_if_nonfinite=True)
            norms = {k:float(v.grad.norm()) if v.grad is not None else 0. for k,v in watch.items()}
            gradients.append(dict(full=norms,from_head_only=direct))
            optimizer.step()
            for k in ("nll","aux","global_evidence","dense_evidence"):
                totals[k]=totals.get(k,0.)+len(y)*float(info[k].detach())
            for k,v in info["terms"].items():
                totals[k]=totals.get(k,0.)+len(y)*float(v.detach())
                counts[k]=counts.get(k,0)+int(info["support"][k])
            observed+=len(y)
        if not observed:
            raise ValueError("Empty epoch")
        return dict(patients=observed,loss={k:v/observed for k,v in totals.items()},
                    valid_cells=counts,gradients=gradients)

    def checkpoint(self):
        if not (self.model.global_partition.ready and self.model.dense_partition.ready and self.head.ready):
            raise RuntimeError("Model has not been calibrated")
        return deepcopy(dict(format="predictive_v1",arm=self.arm,model_kwargs=self.config,
                             model_state=self.model.state_dict(),head_state=self.head.state_dict()))

    @classmethod
    def restore(cls, state, device="cpu"):
        if state.get("format")!="predictive_v1":
            raise ValueError("Not a predictive routing checkpoint")
        obj = cls(state["model_kwargs"],state["arm"])
        obj.model.load_state_dict(state["model_state"],strict=True)
        obj.head.load_state_dict(state["head_state"],strict=True)
        if not (obj.model.global_partition.ready and obj.model.dense_partition.ready and obj.head.ready):
            raise ValueError("Uncalibrated checkpoint")
        return obj.to(device).eval()

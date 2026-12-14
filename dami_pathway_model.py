"""Two-by-two pathway query experiment on the transfer backbone.

A/B use the ordinary stage-one objective. C/D may add pathway supervision.
A/C read pathology with the original queries. B/D condition the same queries
on valid pathology patches alone. Neither side's encoder reads the other.
"""
from copy import deepcopy
import math

import torch
from torch import nn

from dami_joint_private import JointPrivate
from dami_predictive_routing import PredictiveDAMI
from dami_transfer_warmup import TransferPartition, TransferSurvival
from dense_routed_baseline import MATCH_TEMPERATURE
from dense_routed_layers import PATH_ATTENTION_WINDOW


VARIANTS = ("A", "B", "C", "D")
QUERY_SCALE = .02


class _PathwayBackbone(PredictiveDAMI):
    def __init__(self, kwargs, variant):
        super().__init__(**kwargs)
        self.global_partition = TransferPartition(1, self.local_dim)
        self.dense_partition = TransferPartition(self.pathways.count, self.local_dim)
        self.variant = variant
        # Construct the extensions last and in the same order for all four arms.
        # Inactive modules remain outside the loss graph and receive no updates.
        self.query_residual = nn.Linear(self.hidden, self.pathways.count*self.hidden, bias=False)
        self.pathway_readout = nn.Linear(self.local_dim, 1)

    def get_extra_state(self):
        # The four arms have identical parameter shapes.
        return ("pathway_v1", self.variant, QUERY_SCALE)

    def set_extra_state(self, state):
        if state != self.get_extra_state():
            raise ValueError("Pathway variant or query scale differs from saved weights")

    def encode_batch(self, patches, rna, length):
        """Follow SourceDAMI.encode_batch and retain the actual patch attention."""
        batch, views, n, _ = patches.shape
        window = PATH_ATTENTION_WINDOW
        if (n % window or rna.shape[:2] != (batch, views) or length.shape != (batch,)
                or length.dtype not in (torch.int32, torch.int64)
                or (length <= 0).any() or (length > n).any()):
            raise ValueError("Invalid patch lengths or modality views")

        h = self.hidden
        valid = torch.arange(n, device=length.device)[None, :] < length[:, None]
        padding = ~valid.reshape(batch, 1, -1, window).expand(-1, views, -1, -1).reshape(-1, window)
        # One temporary unmasked key prevents NaNs in completely empty windows.
        # Exclude it from both the image summary and the attention readout.
        padding[:, 0] &= ~padding.all(-1)
        masked = ~valid[:, None, :, None]
        embedded = self.patch_encoder(patches.masked_fill(masked, 0)).reshape(-1, window, h)
        tokens = self.fusion(embedded, src_key_padding_mask=padding).reshape(batch, views, n, h)
        queries = self.pathway_queries.expand(batch, views, -1, -1)
        if self.variant in ("B", "D"):
            slide = tokens.masked_fill(masked, 0).sum(2) / length[:, None, None].to(tokens)
            residual = self.query_residual(slide).reshape_as(queries)
            queries = queries + QUERY_SCALE * residual.tanh()
            scores = tokens @ queries.transpose(-1, -2)
        else:
            # Preserve the original shared matrix product for exact parity.
            scores = tokens @ self.pathway_queries.T
        scores = scores / (math.sqrt(h) * MATCH_TEMPERATURE)
        attention = scores.masked_fill(masked, -torch.inf).softmax(2).transpose(2, 3)
        path = attention @ tokens
        molecules = self.fusion(self.pathways(rna.flatten(0, 1))).reshape(batch, views, -1, h)
        return dict(gp=self.global_path(path.mean(2)).unsqueeze(2),
                    gr=self.global_rna(molecules.mean(2)).unsqueeze(2),
                    p=self.dense_path(path), r=self.dense_rna(molecules),
                    probes=tokens[:, 0], valid=valid, patch=self.dense_path(tokens[:, 1:]),
                    queries=queries, attention=attention)


class PathwaySurvival(TransferSurvival):
    """Base-arm transfer survival with a shared training-only scalar readout."""
    def __init__(self, kwargs, variant):
        if variant not in VARIANTS:
            raise ValueError("Expected one of pathway variants A, B, C, D")
        # Construct the specialized encoder once. The parent constructor would
        # first create a separate PredictiveDAMI and consume a second RNG draw.
        nn.Module.__init__(self)
        self.config = deepcopy(kwargs)
        self.arm, self.scheme = "base", "transfer"
        self.model = _PathwayBackbone(self.config, variant)
        self.head = JointPrivate(self.arm, pathways=self.model.pathways.count,
                                 dim=self.model.local_dim, bins=self.model.bins)

    @property
    def variant(self):
        return self.model.variant

    @property
    def dynamic(self):
        return self.variant in ("B", "D")

    @property
    def supervised(self):
        return self.variant in ("C", "D")

    def pathway_scores(self, dense):
        """Score the unmasked pathology projection [batch, pathways, local_dim]."""
        if dense.ndim != 3 or dense.shape[1:] != self.head.shape:
            raise ValueError("Expected [batch, pathways, local_dim] pathology projections")
        return self.model.pathway_readout(dense).squeeze(-1)

    def checkpoint(self):
        return dict(super().checkpoint(), format="pathway_v1", variant=self.variant)

    @classmethod
    def restore(cls, state, device="cpu"):
        if (state.get("format") != "pathway_v1" or state.get("arm") != "base"
                or state.get("scheme") != "transfer" or state.get("variant") not in VARIANTS):
            raise ValueError("Incompatible pathway checkpoint")
        net = cls(state["model_kwargs"], state["variant"])
        net.model.load_state_dict(state["model_state"], strict=True)
        net.head.load_state_dict(state["head_state"], strict=True)
        if not all(q.ready.item() for q in net.partitions) or not net.head.ready.item():
            raise ValueError("Missing calibration")
        return net.to(device).eval()

"""DAMI-Surv, the adaptive two-scale WSI–RNA survival model."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from cancer_pathway import GenePathwayTokenizer
from dense_routed_layers import (PAIRING_PATCH_BUDGET, AdaptiveDimensionPartition, TokenTransformer,
                                 encode_patch_windows, even_rows, excess_gate, patient_key,
                                 pathway_pairing_scores, rna_view)


DAMI_SURV_NAME = 'DAMI-Surv'
ROUTED_LOSS_WEIGHTS = {
    'global_path_within': .0005,
    'global_rna_within': .0005,
    'global_common': .001,
    'global_unique': .001,
    'dense_path_within': .0005,
    'dense_rna_within': .0005,
    'dense_common': .001,
    'dense_unique': .001,
}
MATCH_TEMPERATURE = .2
RNA_NOISE = .05
FEATURE_NOISE = .05


class DAMISurv(nn.Module):
    """One shared transformer, called separately on each modality before routing."""

    def __init__(self, path_dim, rna_dim, pathway_indices, *, bins=4, hidden=16, local_dim=8,
                 local_common=4, adaptive_partition=True, pairing_reference_size=8, path_views='image_d4'):
        super().__init__()
        if (any(type(v) is not int or v < 1 for v in (path_dim, rna_dim, bins, hidden, local_dim))
                or hidden % 2 or type(local_common) is not int or not 0 < local_common < local_dim
                or type(pairing_reference_size) is not int or pairing_reference_size < 0):
            raise ValueError('Invalid routed encoder, partition, reference or time-bin dimensions')
        self.path_dim, self.hidden, self.local_dim, self.bins = path_dim, hidden, local_dim, bins
        self.local_common, self.adaptive_partition = local_common, adaptive_partition
        if path_views not in ('image_d4', 'feature_noise'):
            raise ValueError('Unknown routed pathology view policy')
        self.path_views = path_views
        self.patch_encoder = nn.Sequential(nn.Linear(path_dim, hidden), nn.LayerNorm(hidden), nn.GELU())
        self.pathways = GenePathwayTokenizer(rna_dim, pathway_indices, hidden)
        self.pathway_queries = nn.Parameter(torch.randn(self.pathways.count, hidden) * .02)
        self.fusion = TokenTransformer(hidden)
        self.global_path = nn.Linear(hidden, local_dim)
        self.global_rna = nn.Linear(hidden, local_dim)
        self.dense_path = nn.Linear(hidden, local_dim)
        self.dense_rna = nn.Linear(hidden, local_dim)
        self.global_partition = AdaptiveDimensionPartition(local_dim)
        self.dense_partition = AdaptiveDimensionPartition(local_dim)
        self.common_head = nn.Linear(2 * local_dim, bins)
        self.private_head = nn.Linear(4 * local_dim, bins, bias=False)
        self.register_buffer('rna_noise_mask', torch.ones(rna_dim, dtype=torch.bool))
        self.register_buffer('reference_rna', torch.zeros(pairing_reference_size, rna_dim))
        self.register_buffer('reference_keys', torch.full((pairing_reference_size,), -1, dtype=torch.long))

    @torch.no_grad()
    def set_reference(self, rna, ids):
        """Persist a train-only normalized RNA bank. The key excludes a patient's own row."""
        if (rna.ndim != 2 or rna.shape[1] != self.pathways.rna_dim or len(rna) != len(ids)
                or len(ids) > len(self.reference_keys) or not torch.isfinite(rna).all()
                or any(not isinstance(key, str) or not key.strip() for key in ids)):
            raise ValueError('Expected bounded, finite and identified reference RNA rows')
        keys = self.reference_keys.new_tensor([patient_key(key) for key in ids])
        if keys.unique().numel() != len(keys):
            raise ValueError('Reference patients must be distinct')
        self.reference_rna.zero_()
        self.reference_keys.fill_(-1)
        self.reference_rna[:len(ids)].copy_(rna)
        self.reference_keys[:len(ids)].copy_(keys)

    @torch.no_grad()
    def _gates(self, bags, probes, path_global, rna_global, rna_dense):
        dense_gate = rna_dense.new_zeros(rna_dense.shape[:-1])
        global_gate = path_global.new_zeros(len(bags), 1)
        counts = self.reference_keys.new_zeros(len(bags))
        filled = self.reference_keys >= 0
        if not self.adaptive_partition or not filled.any():
            return global_gate, dense_gate, counts
        keys = self.reference_keys[filled]
        donor_tokens = self.fusion(self.pathways(self.reference_rna[filled]))
        donor_global = self.global_rna(donor_tokens.mean(1))
        donor_dense = self.dense_rna(donor_tokens)
        observed = F.cosine_similarity(path_global, rna_global)
        donor_scores = F.normalize(path_global, dim=-1) @ F.normalize(donor_global, dim=-1).T
        for i, bag in enumerate(bags):
            eligible = keys != patient_key(bag.patient_id)
            counts[i] = eligible.sum()
            if eligible.any():
                global_gate[i] = excess_gate(observed[i:i+1], donor_scores[i, :, None], eligible)
                scores = pathway_pairing_scores(probes[i], probes[i], rna_dense[i], donor_dense[eligible],
                                                MATCH_TEMPERATURE)
                valid = torch.ones(len(scores) - 1, device=scores.device, dtype=torch.bool)
                dense_gate[i] = excess_gate(scores[0], scores[1:], valid)
        return global_gate, dense_gate, counts

    def _route(self, path, rna, gate, partition):
        # Shape [patients, views, tokens, D]; a singleton token denotes the global scale.
        if self.adaptive_partition:
            weight, mask = partition.weights(path[:, 0], rna[:, 0], gate)
        else:
            mask = (torch.arange(self.local_dim, device=path.device) < self.local_common).expand_as(path[:, 0])
            weight = mask.to(path)
        weight = weight[:, None]
        return {'path': path, 'rna': rna, 'mask': mask,
                'common_path': weight * path, 'common_rna': weight * rna,
                'private_path': (1 - weight) * path, 'private_rna': (1 - weight) * rna}

    def forward(self, bags, rna, chunk_size, *, view_seed=None, include_patch_views=False):
        if not bags or rna.shape != (len(bags), self.pathways.rna_dim) or chunk_size < 1:
            raise ValueError('Expected a positive I/O chunk and one ordered RNA row per patient')
        rna = rna.to(self.pathway_queries)
        inputs = [rna]
        if view_seed is not None:
            inputs.extend(rna_view(rna, bags, view_seed, view, RNA_NOISE, self.rna_noise_mask)
                          for view in ('A', 'B'))
        # Keeping the reference call separate also fixes the inference batch shape when A/B are present.
        rna = torch.stack([self.fusion(self.pathways(rows)) for rows in inputs], dim=1)
        pathways, probes, patch_views = [], [], []
        for bag in bags:
            tokens = encode_patch_windows(bag, chunk_size, view_seed is not None, self.path_dim,
                                          self.pathway_queries, self.patch_encoder, self.fusion,
                                          feature_noise_seed=view_seed if self.path_views == 'feature_noise' else None,
                                          feature_noise=FEATURE_NOISE)
            scores = (tokens @ self.pathway_queries.T) / (math.sqrt(self.hidden) * MATCH_TEMPERATURE)
            pathways.append(scores.softmax(1).transpose(1, 2) @ tokens)
            if self.adaptive_partition:
                with torch.no_grad():
                    probes.append(self.dense_path(even_rows(tokens[0], PAIRING_PATCH_BUDGET)))
            if include_patch_views:
                patch_views.append(self.dense_path(tokens[1:]))
        path = torch.stack(pathways)
        gp, gr = self.global_path(path.mean(2)), self.global_rna(rna.mean(2))
        dp, dr = self.dense_path(path), self.dense_rna(rna)
        gg, dg, donors = self._gates(bags, probes, gp[:, 0], gr[:, 0], dr[:, 0])
        global_parts = self._route(gp.unsqueeze(2), gr.unsqueeze(2), gg, self.global_partition)
        dense_parts = self._route(dp, dr, dg, self.dense_partition)
        common, private = [], []
        for scale in (global_parts, dense_parts):
            common.append(((scale['common_path'][:, 0] + scale['common_rna'][:, 0]) / 2).mean(1))
            private.extend(scale[name][:, 0].mean(1) for name in ('private_path', 'private_rna'))
        logits = self.common_head(torch.cat(common, dim=-1)) + self.private_head(torch.cat(private, dim=-1))
        return {'baseline': logits, 'path': path, 'rna': rna, 'global': global_parts, 'dense': dense_parts,
                'global_common_mask': global_parts['mask'][:, 0], 'dense_common_mask': dense_parts['mask'],
                'global_gate': gg, 'dense_gate': dg, 'reference_count': donors, 'patch_views': patch_views}


# Keep the historical Python import available to existing tools and scripts.
ExplicitAdaptiveDenseDecoupling = DAMISurv


def _supported_correlation(left, right, support, target, *, within=False, eps=1e-4):
    """BT sum per group using the row intersection for each (left i, right j) cell.

    Groups without any eligible cell carry zero weight in the group average.
    Within-modality BT retains low-variance dimensions in its anti-collapse objective.
    """
    m = support.to(left)
    transpose = m.transpose(-1, -2)
    counts = transpose @ m
    den = counts.clamp_min(1)
    # First remove a coordinate-wise constant to avoid catastrophic cancellation.
    # Pair-specific means are then computed over rows where both coordinates are active.
    coord_count = m.sum(-2, keepdim=True).clamp_min(1)
    a = (left - (left * m).sum(-2, keepdim=True) / coord_count) * m
    b = (right - (right * m).sum(-2, keepdim=True) / coord_count) * m
    at = a.transpose(-1, -2)
    ma, mb = (at @ m) / den, (transpose @ b) / den
    va = ((at.square() @ m) / den - ma.square()).clamp_min(0)
    vb = ((transpose @ b.square()) / den - mb.square()).clamp_min(0)
    corr = ((at @ b) / den - ma * mb) / ((va + eps) * (vb + eps)).sqrt()
    enough = counts >= 2
    low = (va < eps) | (vb < eps)
    valid = enough if within else enough & ~low
    diag = torch.eye(left.size(-1), device=left.device, dtype=torch.bool)
    cells = (corr - diag.to(corr) * target).square() * torch.where(diag, 1., .005)
    eligible = valid.any(dim=(-2, -1))
    loss = (cells * valid).sum(dim=(-2, -1)).sum() / eligible.sum().clamp_min(1)
    # Stay on device until all four cross-view estimates are reduced.
    support_log = torch.stack((counts.sum(), (~enough).sum(), (enough & low).sum(),
                               valid.sum(), eligible.sum(), counts.new_tensor(len(counts))))
    return loss, support_log


def _scale_terms(scale, *, global_scale, patch_views):
    """Global samples are patients; dense samples are corresponding rows within each patient."""
    def group(x):
        return x[:, 0].unsqueeze(0) if global_scale else x

    terms, logs = {}, {}
    for modality in ('path', 'rna'):
        if modality == 'path' and not global_scale:
            # Every real patch keeps its own row identity, including across attention windows.
            pairs = [(v[0:1], v[1:2]) for v in patch_views]
        else:
            a, b = group(scale[modality][:, 1]), group(scale[modality][:, 2])
            pairs = [(a, b)]
        results = [_supported_correlation(a, b, torch.ones_like(a, dtype=torch.bool), 1, within=True)
                   for a, b in pairs]
        losses, info = zip(*results)
        weights = torch.stack([s[4] for s in info])
        key = modality + '_within'
        terms[key] = (torch.stack(losses) * weights).sum() / weights.sum().clamp_min(1)
        logs[key] = torch.stack(info).sum(0)
    for source, name, target in (('common', 'common', 1), ('private', 'unique', 0)):
        support = group(scale['mask'] if target else ~scale['mask'])
        results = [_supported_correlation(group(scale[source + '_path'][:, i]),
                                          group(scale[source + '_rna'][:, j]), support, target)
                   for i in (1, 2) for j in (1, 2)]
        losses, info = zip(*results)
        # Directions are equally weighted whenever they have some estimable cells.
        active = torch.stack([s[4] > 0 for s in info])
        terms[name] = (torch.stack(losses) * active).sum() / active.sum().clamp_min(1)
        logs[name] = torch.stack(info).sum(0)
    return terms, logs


def baseline_objective(model, batch, chunk_size, view_seed, survival_loss):
    if view_seed is None:
        raise ValueError('Stage one requires a seed for paired pathology and RNA A/B views')
    out = model(batch['bags'], batch['rna'], chunk_size, view_seed=view_seed, include_patch_views=True)
    nll = survival_loss(out['baseline'], batch)
    loss, terms, support = nll, {'nll': float(nll.detach())}, {}
    fields = ('paired_row_contributions', 'insufficient_cells', 'low_variance_cells', 'used_cells',
              'eligible_groups', 'groups')
    for name in ('global', 'dense'):
        values, counts = _scale_terms(out[name], global_scale=name == 'global', patch_views=out['patch_views'])
        for term, value in values.items():
            key = name + '_' + term
            loss = loss + ROUTED_LOSS_WEIGHTS[key] * value
            terms[key] = float(value.detach())
            support[key] = dict(zip(fields, map(int, counts[term].tolist())))
    return loss, {'terms': terms, 'support': support, 'total_loss': float(loss.detach()),
                  'global_common_fraction': float(out['global_common_mask'].float().mean()),
                  'dense_common_fraction': float(out['dense_common_mask'].float().mean())}

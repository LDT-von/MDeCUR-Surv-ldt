"""Token encoding, pairing evidence and coordinate allocation for R/U."""

import hashlib
import json
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F


PATH_ATTENTION_WINDOW = 64
PAIRING_PATCH_BUDGET = 128
PAIRING_SCORE_BLOCK_ELEMENTS = 1 << 20


class TokenTransformer(nn.TransformerEncoderLayer):
    def __init__(self, hidden):
        super().__init__(hidden, nhead=2, dim_feedforward=2 * hidden, dropout=0.,
                         activation='gelu', batch_first=True, norm_first=True)


class AdaptiveDimensionPartition(nn.Module):
    """Give each paired coordinate common or private membership with a hard mask."""

    def __init__(self, local_dim):
        super().__init__()
        if type(local_dim) is not int or local_dim < 2:
            raise ValueError('Adaptive partitioning requires at least two coordinates')
        self.dimension_bias = nn.Parameter(torch.zeros(local_dim))

    def weights(self, path, rna, gate):
        if (path.ndim != 3 or path.shape != rna.shape or path.shape[-1] != len(self.dimension_bias)
                or gate.shape != path.shape[:2]):
            raise ValueError('Expected aligned patient-by-pathway-by-coordinate tensors and pairing gates')
        work_dtype = torch.promote_types(path.dtype, torch.float32)
        p, r = path.to(work_dtype), rna.to(work_dtype)
        agreement = 2 * p * r / (p.square() + r.square()).clamp_min(1e-6)
        score = torch.logit(gate.to(work_dtype), eps=1e-5)[..., None] + 2 * agreement + self.dimension_bias
        weakest = score.detach().argmin(dim=-1, keepdim=True)
        eligible = torch.ones_like(score, dtype=torch.bool).scatter_(-1, weakest, False) & (gate > 0)[..., None]
        common = (score > 0) & eligible
        probability = torch.where(eligible, score.sigmoid(), 0.)
        # Use the hard partition in the forward pass and the soft gradient during training.
        common_weight = (common.to(probability) + (probability - probability.detach())).to(path)
        return common_weight, common


def patient_key(identity):
    digest = hashlib.sha256(identity.encode('utf-8')).digest()
    return int.from_bytes(digest[:8], 'big') >> 1


def even_rows(tokens, maximum):
    if len(tokens) <= maximum:
        return tokens
    indices = torch.linspace(0, len(tokens) - 1, maximum, device=tokens.device)
    return tokens.index_select(0, indices.long())


def excess_gate(observed, reference, valid):
    """Gate on strict excess over the strongest eligible reference query."""
    if reference.shape[-2] == 0:
        return torch.zeros_like(observed)
    background = reference.masked_fill(~valid[..., None], -torch.inf).amax(dim=-2)
    background = torch.where(valid.any(-1)[..., None], background, observed)
    margin = (observed - background - 1e-6).clamp_min(0)
    return margin / (margin + .05)


def _cross_view_search(left, right, queries, temperature):
    """Pool each view's cosines using the other view's soft patch selection."""
    queries = F.normalize(queries, dim=-1).transpose(-1, -2)
    similarities_a = F.normalize(left, dim=-1) @ queries
    similarities_b = F.normalize(right, dim=-1) @ queries
    from_a = ((similarities_a / temperature).softmax(-2) * similarities_b).sum(-2)
    from_b = ((similarities_b / temperature).softmax(-2) * similarities_a).sum(-2)
    return (from_a + from_b) / 2


def pathway_pairing_scores(left, right, observed, donors, temperature):
    """Search the same probe rows for each candidate and each pathway."""
    candidates = torch.cat((observed[None], donors))
    queries = candidates.transpose(0, 1)
    pathways_per_block = max(1, PAIRING_SCORE_BLOCK_ELEMENTS // (len(left) * len(candidates)))
    blocks = [_cross_view_search(left, right, block, temperature) for block in queries.split(pathways_per_block)]
    return torch.cat(blocks).transpose(0, 1)


def rna_view(rna, bags, seed, name, strength, mask):
    perturbations = []
    for row, bag in zip(rna, bags):
        key = json.dumps([seed, 'rna', str(bag.patient_id), name], ensure_ascii=False).encode('utf-8')
        stream_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], 'big') % (2**63 - 1)
        generator = torch.Generator(device=row.device).manual_seed(stream_seed)
        perturbations.append(torch.randn(row.shape, device=row.device, dtype=row.dtype, generator=generator))
    return rna + strength * (torch.stack(perturbations) * mask)


def _feature_noise_pair(reference, patient_id, block, seed, sigma):
    """Perturb each patch by its feature RMS using a deterministic per-block RNG."""
    if reference.ndim != 2 or not reference.is_floating_point():
        raise ValueError('Feature-noise generation requires floating encoded [N,D] patch features')
    if not math.isfinite(sigma) or sigma < 0:
        raise ValueError('Feature-noise standard deviation must be finite and nonnegative')
    rms = reference.detach().float().square().mean(1, keepdim=True).sqrt().clamp_min(1e-6)
    views = []
    for view in ('A', 'B'):
        key = json.dumps([int(seed), str(patient_id), Path(block[0]).name,
                          int(block[1]), int(block[2]), view], ensure_ascii=False).encode('utf-8')
        noise_seed = int.from_bytes(hashlib.sha256(key).digest()[:8], 'big') % (2**63 - 1)
        generator = torch.Generator(device=reference.device).manual_seed(noise_seed)
        noise = torch.randn(reference.shape, device=reference.device, dtype=torch.float32, generator=generator)
        views.append(reference + sigma * rms.to(reference.dtype) * noise.to(reference.dtype))
    return tuple(views)


def encode_patch_windows(bag, chunk_size, augmented, path_dim, anchor, patch_encoder, transformer, *,
                         feature_noise_seed=None, feature_noise=.05):
    cached_views = augmented and feature_noise_seed is None
    names = ('features_reference', 'features_a', 'features_b') if cached_views else ('features_reference',)
    if cached_views and (getattr(bag, 'view_source', None) != 'cached_uni'
                         or not getattr(bag, 'distinct_d4_views', False)):
        raise ValueError('Cached R/U views require same-row UNI image caches extracted with --distinct-views')
    real_rows = bag.n_patches - getattr(bag, 'padding', 0)
    if real_rows < 1:
        raise ValueError('R/U requires at least one real patch per patient')
    chunks = []
    seen = 0
    for block in bag.blocks(chunk_size):
        length = block[2] - block[1]
        take = min(length, max(0, real_rows - seen))
        if take:
            rows = bag.read_block(block, names)
            if len(rows) != len(names) or any(x.shape != (length, path_dim) for x in rows):
                raise ValueError('Patch block does not match the declared views and feature dimension')
            rows = tuple(x[:take] for x in rows)
            if feature_noise_seed is not None:
                rows += _feature_noise_pair(rows[0], bag.patient_id, block, feature_noise_seed, feature_noise)
            chunks.append(torch.stack(rows, dim=0).to(anchor))
        seen += length
    if seen != bag.n_patches or sum(x.shape[1] for x in chunks) != real_rows:
        raise ValueError('Patch chunks do not cover the declared patient bag')
    # Attention windows span real rows and are independent of the feature I/O chunks.
    embedded = patch_encoder(torch.cat(chunks, dim=1))
    return torch.cat([transformer(window)
                      for window in embedded.split(PATH_ATTENTION_WINDOW, dim=1)], dim=1)

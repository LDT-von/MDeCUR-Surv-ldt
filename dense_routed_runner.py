"""Reference selection and checkpoint replay for the R/U model."""

import hashlib
import json

import torch

from cancer_parity import dct_risk, discrete_survival
from dense_routed_baseline import ExplicitAdaptiveDenseDecoupling


def reserve_routed_reference(train, count, minimum, seed):
    if len(train['ids']) - count < minimum:
        raise ValueError('Insufficient model-fit patients after reserving the requested training RNA donors')
    order = torch.randperm(len(train['ids']), generator=torch.Generator().manual_seed(seed)).tolist()
    donor, fit = sorted(order[:count]), sorted(order[count:])
    subset = {key: values[fit] if torch.is_tensor(values) else [values[i] for i in fit]
              for key, values in train.items()}
    return subset, (train['rna'][donor], [train['ids'][i] for i in donor])


def _state_digest(model):
    digest = hashlib.sha256()
    for key, value in sorted(model.state_dict().items()):
        digest.update(key.encode())
        if torch.is_tensor(value):
            cpu = value.detach().cpu().contiguous()
            digest.update(str((cpu.dtype, tuple(cpu.shape))).encode())
            digest.update(cpu.numpy().tobytes())
        else:
            digest.update(json.dumps(value, ensure_ascii=False, sort_keys=True).encode())
    return digest.hexdigest()


@torch.no_grad()
def _encode(baseline, bags, rna, chunk, batch_size):
    device = next(baseline.parameters()).device
    pieces = {key: [] for key in ('baseline', 'global_common_mask', 'dense_common_mask')}
    for start in range(0, len(bags), batch_size):
        stop = start + batch_size
        views = baseline(bags[start:stop], rna[start:stop].to(device), chunk)
        for key, rows in pieces.items():
            rows.append(views[key].detach().cpu())
    return {key: torch.cat(rows) for key, rows in pieces.items()}


def _prediction(views):
    logits = views['baseline']
    survival = discrete_survival(logits)
    return dict(logits=logits, hazards=logits.sigmoid(), survival=survival, risk=dct_risk(survival.numpy()),
                global_common_mask=views['global_common_mask'], dense_common_mask=views['dense_common_mask'])


def replay_routed(checkpoint, bags, normalized, device):
    """Replay a stage-0 or continued R/U checkpoint using its saved batch shape."""
    if checkpoint.get('arm') != 'ru':
        raise ValueError('Expected an R/U checkpoint')
    baseline = ExplicitAdaptiveDenseDecoupling(**checkpoint['model_kwargs']).to(device).eval()
    baseline.load_state_dict(checkpoint['model_state'], strict=True)
    views = _encode(baseline, bags, normalized, checkpoint['patch_chunk_size'], checkpoint['encoding_batch_size'])
    return _prediction(views)

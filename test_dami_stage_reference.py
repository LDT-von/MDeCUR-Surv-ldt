"""The stage reference compensates for translations only. No patient inputs."""
import pytest
import torch

from dami_transfer_warmup import TransferSurvival
from dami_stage_reference import StageReference


def test_reference_translation_and_identity_checks():
    with torch.random.fork_rng(devices=[]),torch.no_grad():
        torch.manual_seed(88)
        kwargs=dict(path_dim=12,rna_dim=40,pathway_indices=[list(range(i,i+7)) for i in range(29)])
        net=TransferSurvival(kwargs)
        x,r,n=torch.randn(24,1,64,12),torch.randn(24,1,40),torch.full((24,),64)
        ids=[str(i) for i in range(16)]
        fit=(x[:16],r[:16],n[:16])
        net.calibrate(lambda:[fit])
        ref=StageReference.capture(net,[(ids,*fit)])
        assert net.training
        net.eval()
        before=net(x[16:],r[16:],n[16:])["parts"]
        for layer in (net.model.global_path,net.model.dense_rna):
            layer.bias.add_(3.)
        saved=[q.center.clone() for q in net.partitions]
        with pytest.raises(ValueError):
            ref.update(net,[(ids[::-1],*fit)])
        for q,orig in zip(net.partitions,saved):
            assert torch.equal(q.center,orig)
        ref.update(net,[(ids,*fit)])
        centers=[q.center.clone() for q in net.partitions]
        ref.update(net,[(ids,*fit)])
        after=net(x[16:],r[16:],n[16:])["parts"]
        for a,b,q,center in zip(before,after,net.partitions,centers):
            assert torch.equal(q.center,center)
            for left,right in zip(a["routes"],b["routes"]):
                torch.testing.assert_close(left["score"],right["score"],atol=2e-5,rtol=2e-5)
        replay=TransferSurvival.restore(net.checkpoint())
        assert torch.equal(replay(x[16:],r[16:],n[16:])["logits"],net(x[16:],r[16:],n[16:])["logits"])

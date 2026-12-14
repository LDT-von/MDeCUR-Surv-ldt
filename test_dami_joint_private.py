"""Generated tensors only. The negative controls are as important as nonzero gradients."""
import pytest
import torch

from cancer_parity import discrete_nll
from dami_joint_private import JointDAMI, JointPrivate, branch_gradient
from dami_source_routing import SourceDAMI, auxiliary
from dense_routed_baseline import DAMISurv, baseline_objective, ROUTED_LOSS_WEIGHTS


@pytest.fixture(autouse=True)
def reproducible():
    threads = torch.get_num_threads()
    with torch.random.fork_rng(devices=[]):
        torch.set_num_threads(1)
        torch.manual_seed(77)
        yield
    torch.set_num_threads(threads)


def test_train_only_reference_and_views():
    h = JointPrivate("joint")
    p, r = torch.randn(2, 20, 3, 29, 8)
    base = torch.randn(20, 4)
    with pytest.raises(RuntimeError):
        h(base, p[:, 0], r[:, 0])
    h.fit_train_reference(p[:, 0], r[:, 0])
    with pytest.raises(RuntimeError):
        h.fit_train_reference(p[:, 0], r[:, 0])
    with pytest.raises(ValueError):
        h(base[:, :1], p[:, 0], r[:, 0])
    for block in h.correction.blocks.values():
        torch.nn.init.normal_(block.head.weight)
    batch = dict(baseline=base, dense=dict(private_path=p, private_rna=r))
    logits, delta = h.from_native(batch)
    assert delta.abs().max() > .001
    p[:, 1:].normal_()
    r[:, 1:].fill_(100)
    torch.testing.assert_close(logits, h.from_native(batch)[0], atol=0, rtol=0)
    clone = JointPrivate("joint")
    clone.load_state_dict(h.state_dict())
    torch.testing.assert_close(logits[:1], clone(base[:1], p[:1, 0], r[:1, 0])[0])
    with pytest.raises(ValueError):
        h.from_dense(base, dict(private_path=p[:, 1:], private_rna=r[:, 1:]))


def test_stopped_and_joint_differ_only_in_gradient():
    p, r = [z.requires_grad_(True) for z in torch.randn(2, 20, 29, 8)]
    h = JointPrivate("joint")
    h.fit_train_reference(p, r)
    for block in h.correction.blocks.values():
        torch.nn.init.normal_(block.head.weight)
    stop = JointPrivate("stop")
    # Deliberately share only the tensor weights, not the training policy.
    stop.fit_train_reference(p,r)
    stop.correction.load_state_dict(h.correction.state_dict())
    base = torch.randn(20, 4, requires_grad=True)
    a, b = h(base, p, r)[0], stop(base, p, r)[0]
    torch.testing.assert_close(a, b, atol=0, rtol=0)
    grads = [torch.autograd.grad(z.square().mean(), (base, *m.parameters(), p, r), allow_unused=True)
             for z, m in [(a, h), (b, stop)]]
    for g, t in zip(grads[0][:-2], grads[1][:-2]):
        torch.testing.assert_close(g, t, atol=0, rtol=0)
    assert all(g.norm() > 0 for g in grads[0][-2:])
    assert grads[1][-2:] == (None, None)


def test_joint_end_to_end():
    x, r = torch.randn(20, 3, 64, 12), torch.randn(20, 3, 40)
    n = torch.tensor([32, 61] + [64]*18)
    m = SourceDAMI('adaptive', path_dim=12, rna_dim=40,
                   pathway_indices=[list(range(i, i + 7)) for i in range(15)])
    f = m.encode_batch(x, r, n)
    m.calibrate(f['p'][:, 0], f['r'][:, 0])
    h = JointPrivate('joint', pathways=15)
    y, c = torch.arange(20) % 4, (torch.arange(20) % 3 == 1).float()
    def nll(v):
        return discrete_nll(v, y, c, alpha=.5)
    opt = torch.optim.AdamW([*h.parameters(), *m.parameters()], lr=.003)
    watch = dict(path=m.patch_encoder[0].weight, rna=m.pathways.encoders[0][0].weight,
                 gate=m.dense_partition.dimension_bias, projection=m.dense_path.weight)
    for step in range(2):
        opt.zero_grad(set_to_none=True)
        base, parts, f = m(x, r, n)
        if step == 0:
            h.fit_train_reference(parts[1]['private_path'][:, 0], parts[1]['private_rna'][:, 0])
        z, delta = h.from_dense(base, parts[1])
        vjp = branch_gradient(base, delta, watch, nll)
        assert all(p.grad is None for p in m.parameters())
        if step == 0:
            assert torch.equal(z, base) and max(vjp.values()) == 0.
        else:
            assert min(vjp.values()) > 0, vjp
        aux, terms, _ = auxiliary(parts, f)
        assert len(terms) == 8 and torch.isfinite(aux)
        (nll(z)+aux).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in h.parameters())
        opt.step()
    assert all(p.grad.norm() > 0 for p in h.parameters())


def test_additive_control_and_capacity():
    p,r = torch.randn(2, 20, 29, 8)
    z = torch.zeros(20, 4)
    for arm in JointPrivate.ARMS:
        h = JointPrivate(arm)
        if arm == 'base':
            assert torch.equal(h(z, p, r)[0], z)
            continue
        h.fit_train_reference(p, r)
        assert sum(x.numel() for x in h.parameters()) == 160
        for b in h.correction.blocks.values():
            torch.nn.init.normal_(b.head.weight)
        u,v = p.roll(1,0),r.roll(1,0)
        diff = h(z,p,r)[0] + h(z,u,v)[0] - h(z,p,v)[0] - h(z,u,r)[0]
        assert (float(diff.detach().abs().max()) < 1e-5) == (arm == 'add')


def test_native_objective_and_inference():
    class Sample:
        def __init__(self, i):
            self.patient_id = f"synthetic-{i}"
            self.n_patches = 17
            self.x = torch.randn(17,12)

        def blocks(self, n):
            yield ("generated",0,self.n_patches)

        def read_block(self, block, names):
            return (self.x,)

    kw = dict(path_dim=12,rna_dim=40,path_views="feature_noise",
              pathway_indices=[list(range(i,i+7)) for i in range(11)])
    net = DAMISurv(**kw)
    net.set_reference(torch.randn(8,40),[f"ref-{i}" for i in range(8)])
    model = JointDAMI(net)
    batch = dict(bags=[Sample(i) for i in range(12)],rna=torch.randn(12,40))
    y,c = torch.arange(12)%4,(torch.arange(12)%3==2).float()
    opt = torch.optim.AdamW(model.parameters(),lr=.003)
    model.fit_train_reference([batch],64)
    assert model.training and net.training
    for j in range(2):
        opt.zero_grad(set_to_none=True)
        loss,stats = baseline_objective(model,batch,64,30+j,lambda z,b:discrete_nll(z,y,c))
        assert set(stats["terms"])=={"nll", *ROUTED_LOSS_WEIGHTS}
        loss.backward()
        for block in model.readout.correction.blocks.values():
            assert block.head.weight.grad.norm()>0
            if j>0:
                assert block.p.weight.grad.norm()>0 and block.r.weight.grad.norm()>0
        opt.step()
    model.eval()
    with torch.no_grad():
        inference = model(**batch,chunk_size=64)
        training_views = model(**batch,chunk_size=64,view_seed=999)
        assert inference["correction"].abs().max()>0
        torch.testing.assert_close(inference["baseline"], inference["raw_baseline"]+inference["correction"])
        torch.testing.assert_close(inference["baseline"], training_views["baseline"],atol=1e-5,rtol=1e-5)
        reloaded = JointDAMI(DAMISurv(**kw)).eval()
        reloaded.load_state_dict(model.state_dict(),strict=True)
        torch.testing.assert_close(inference["baseline"], reloaded(**batch,chunk_size=64)["baseline"])


@pytest.mark.parametrize("wrong_arm", ["add", "stop"])
def test_checkpoint_does_not_silently_switch_training_policy(wrong_arm):
    src = JointPrivate("joint")
    src.fit_train_reference(*torch.randn(2,8,29,8))
    dst = JointPrivate(wrong_arm)
    for strict in (True,False):
        with pytest.raises(RuntimeError,match="configuration"):
            dst.load_state_dict(src.state_dict(),strict=strict)
    assert not dst.ready.item()


def test_finite_statistics_and_invalid_data():
    a,b = torch.randn(2,12,29,8)
    h = JointPrivate("joint")
    with pytest.raises(ValueError):
        h.fit_train_reference(a*float("inf"),b)
    with pytest.raises(FloatingPointError):
        h.fit_train_reference(a.double()*1e60,b.double())
    assert not h.ready.item()
    assert h.correction.location.count_nonzero()==0
    h.fit_train_reference(a*1e25,b)
    assert torch.isfinite(h.correction.scale).all() and h.correction.scale[0].min()>1e24
    assert torch.isfinite(h(torch.zeros(12,4),a*1e25,b)[0]).all()
    for invalid in [float("nan"),float("inf"),float("-inf")]:
        with pytest.raises(ValueError):
            h(torch.full((12,4),invalid),a,b)
        with pytest.raises(ValueError):
            h(torch.zeros(12,4),a,b*invalid)
    state = h.state_dict()
    state["correction.scale"] = torch.zeros_like(state["correction.scale"])
    with pytest.raises(RuntimeError,match="scale"):
        JointPrivate("joint").load_state_dict(state)


@pytest.mark.parametrize("device",["cpu",pytest.param("cuda",marks=pytest.mark.skipif(
                          not torch.cuda.is_available(),reason="CUDA unavailable"))])
def test_optimizer_keeps_head_after_validation(device):
    from copy import deepcopy
    head = JointPrivate("joint").to(device)
    p,r = torch.randn(2,20,29,8)
    head.fit_train_reference(p,r)
    inputs = [x.to(device) for x in (torch.zeros(20,4),p,r)]
    opt = torch.optim.AdamW(head.parameters(),lr=.003)
    for i in range(3):
        step = [w.detach().clone() for w in head.parameters()]
        opt.zero_grad(set_to_none=True)
        loss = (head(*inputs)[0]-1).square().mean()
        loss.backward()
        opt.step()
        assert any(not torch.equal(old,new) for old,new in zip(step,head.parameters()))
        with torch.no_grad():
            val = deepcopy(head).cpu().eval()
            torch.testing.assert_close(val(inputs[0].cpu(),p,r)[0],head(*inputs)[0].cpu(),
                                       atol=2e-6,rtol=2e-5)
            restored = JointPrivate("joint").to(device)
            restored.load_state_dict(val.state_dict())
            torch.testing.assert_close(restored(*inputs)[0],head(*inputs)[0],rtol=0,atol=0)

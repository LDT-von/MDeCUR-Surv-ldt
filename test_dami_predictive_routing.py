"""Deterministic CPU-only tests of the predictive partition and both training stages."""
from copy import deepcopy
import io
import unittest

import torch

from dami_predictive_routing import PredictiveDAMI, PredictivePartition
from dami_joint_private import JointPrivate
from dense_routed_baseline import DAMISurv, ROUTED_LOSS_WEIGHTS


class SyntheticCPU(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.addClassCleanup(torch.set_num_threads, torch.get_num_threads())
        torch.set_num_threads(1)

    def setUp(self):
        self.addCleanup(torch.random.set_rng_state, torch.random.get_rng_state())
        torch.random.default_generator.manual_seed(3167)

    def exact(self, a, b):
        torch.testing.assert_close(a, b, rtol=0, atol=0)

    def gradient(self, g):
        self.assertIsNotNone(g)
        self.assertTrue(torch.isfinite(g).all())
        self.assertGreater(g.abs().sum().item(), 0)


class TestPredictivePartition(SyntheticCPU):
    def test_extreme_scores_and_tied_evidence(self):
        for tokens, dim in ((1, 3), (1, 8), (29, 8)):
            x = torch.zeros(16, tokens, dim)
            q = PredictivePartition(tokens, dim)
            q.calibrate(x, x)
            for sign_p, sign_r in ((-1, -1), (1, 1), (-1, 1), (1, -1)):
                with self.subTest(tokens=tokens, dim=dim, signs=(sign_p, sign_r)):
                    with torch.no_grad():
                        q.bias[0].fill_(100 * sign_p)
                        q.bias[1].fill_(100 * sign_r)
                    d = q.split(x[:, None], x[:, None])
                    self.assertTrue((d["mp"] & d["mr"]).any(-1).all())
                    self.assertTrue((~d["mp"] & ~d["mr"]).any(-1).all())
                    for route, s in zip(d["routes"], (sign_p, sign_r)):
                        m = route["mask"]
                        self.assertTrue((m.sum(-1) == (1 if s < 0 else dim - 1)).all())
                        self.assertTrue((route["forced"].sum(-1) == 1).all())
                        self.exact(route["forced"], route["natural"] ^ m)
                        self.exact(route["weight"], m.float())

    def test_reference_masks_are_reused_and_reconstruct_all_views(self):
        p, r = torch.randn(2, 20, 3, 5, 8)
        q = PredictivePartition(5, 8)
        q.calibrate(p[:, 0], r[:, 0])
        out = q.split(p, r)
        for side, val, key in (("path", p, "mp"), ("rna", r, "mr")):
            m = out[key][:, None]
            common, private = out["common_" + side], out["private_" + side]
            self.exact(common, val * m)
            self.exact(private, val * ~m)
            self.exact(common + private, val)
            self.exact(common * private, torch.zeros_like(val))
        # The straight-through estimator may update only the unanchored weights.
        prob = out["routes"][0]["prob"]
        g, = torch.autograd.grad(out["routes"][0]["weight"].sum(), prob)
        self.exact(g, (q.anchors == 0).float().expand_as(g))

    def test_sign_change_preserves_evidence_and_mask(self):
        p = torch.randn(64, 4, 8)
        r = p + .1 * torch.randn_like(p)
        r[..., 4:] = torch.randn_like(r[..., 4:])
        flip = torch.tensor([1., -1.] * 4)
        a, b = PredictivePartition(4, 8), PredictivePartition(4, 8)
        a.calibrate(p, r)
        b.calibrate(p, r * flip)
        self.exact(a.evidence, b.evidence)
        self.exact(a.orientation * flip, b.orientation)
        self.assertGreater(a.evidence[:, :4].mean().item(), a.evidence[:, 4:].mean().item())
        test = torch.randn(12, 4, 8)
        self.exact(a.route(test, 0)["mask"], b.route(test, 0)["mask"])
        self.exact(a.route(test, 1)["mask"], b.route(test * flip, 1)["mask"])

    def test_calibration_is_required_and_immutable(self):
        fit = torch.randn(18, 3, 8)
        held = torch.randn(5, 3, 8) + 70
        q = PredictivePartition(3, 8)
        with self.assertRaises(RuntimeError):
            q.route(held, 0)
        q.calibrate(fit, -fit)
        original = deepcopy(q.state_dict())
        self.exact(q.center[0], fit.double().mean(0).float())
        self.exact(q.center[1], -q.center[0])
        first = q.route(held[:1], 0)
        all_rows = q.route(held, 0)
        self.exact(first["mask"], all_rows["mask"][:1])
        with self.assertRaises(RuntimeError):
            q.calibrate(fit + 1., -fit)
        for key, tensor in q.state_dict().items():
            self.exact(tensor, original[key])

    def test_invalid_calibration_or_view(self):
        for t, d in ((0, 8), (1, 2), (True, 8)):
            with self.assertRaises(ValueError):
                PredictivePartition(t, d)
        q = PredictivePartition(3, 8)
        x = torch.randn(16, 3, 8)
        for invalid in (x[:11], x[:, :2], x.long(), x * float("inf"), x[:15]):
            with self.assertRaises(ValueError):
                q.calibrate(invalid, x)
            self.assertFalse(q.ready.item())
        q.calibrate(x, x)
        for bad_side in (-1, 2, True):
            with self.assertRaises(ValueError):
                q.route(x, bad_side)
        views = x[:, None].repeat(1, 3, 1, 1)
        with self.assertRaises(ValueError):
            q.split(views[:, :2], views[:, :2])
        for j in range(3):
            bad = views.clone()
            bad[0, j, 0, 0] = float("nan")
            with self.assertRaises(ValueError):
                q.split(views, bad)

    def test_corrupt_calibration_rejected(self):
        x = torch.randn(16, 3, 8)
        q = PredictivePartition(3, 8)
        q.calibrate(x, -x)
        for name, value in (("bias", float("nan")), ("scale", 0.), ("orientation", 0.),
                            ("anchors", 0), ("anchors", -128)):
            with self.subTest(name=name, value=value):
                state = deepcopy(q.state_dict())
                if value == -128:
                    state[name][state[name] == 0] = value
                else:
                    state[name].fill_(value)
                with self.assertRaises((RuntimeError, ValueError)):
                    PredictivePartition(3, 8).load_state_dict(state)


class TestPredictiveDAMI(SyntheticCPU):
    config = dict(path_dim=12, rna_dim=40, hidden=16,
                  pathway_indices=[list(range(i, i + 7)) for i in range(29)])

    @staticmethod
    def sample(n, views):
        return (torch.randn(n, views, 64, 12), torch.randn(n, views, 40),
                torch.arange(n) % 32 + 33)

    def make_model(self):
        model = PredictiveDAMI(**self.config)
        legacy = DAMISurv(**self.config)
        model.initialize({"model_state": legacy.state_dict()})
        self.exact(model.dense_rna.weight, legacy.dense_rna.weight)
        model.train()
        model.calibrate_fit([self.sample(12, 1), self.sample(12, 1)])
        self.assertTrue(model.training)
        return model

    def test_input_swap_and_ab_changes(self):
        m = self.make_model().eval()
        x, r, n = self.sample(8, 3)
        with torch.no_grad():
            pred, original, _ = m(x, r, n)
            for side, mask, args in (("path", "mp", (x, r.roll(1, 0), n)),
                                     ("rna", "mr", (x.roll(1, 0), r, n.roll(1, 0)))):
                _, other, _ = m(*args)
                for a, b in zip(original, other):
                    for k in (mask, "common_" + side, "private_" + side):
                        self.exact(a[k], b[k])
            x[:, 1:] *= -5
            r[:, 1:] *= -2
            self.exact(pred, m(x, r, n)[0])
            with self.assertRaises(ValueError):
                m(x, r, torch.zeros_like(n))
            with self.assertRaises(ValueError):
                m(x, r, torch.full_like(n, 65))

    def test_two_stages_joint_gradients_and_reload(self):
        model = self.make_model()
        x, r, n = self.sample(20, 3)
        y, c = torch.arange(20) % 4, (torch.arange(20) % 3 == 0).float()
        output = model(x, r, n)
        loss, stats = model.objective(JointPrivate("base"), output, y, c)
        self.assertEqual(set(stats["terms"]), set(ROUTED_LOSS_WEIGHTS))
        self.assertEqual(len(stats["support"]), 8)
        self.exact(stats["logits"], output[0])
        for name, part in zip(("global", "dense"), (model.global_partition, model.dense_partition)):
            self.gradient(torch.autograd.grad(stats[name + "_evidence"], part.adjust, retain_graph=True)[0])
        opt = torch.optim.AdamW(model.parameters(), lr=.0005)
        loss.backward()
        for part in (model.global_partition, model.dense_partition):
            self.gradient(part.adjust.grad)
            self.gradient(part.bias.grad)
        opt.step()
        opt.zero_grad(set_to_none=True)

        head = JointPrivate("joint")
        output = model(x, r, n)
        dense = output[1][1]
        head.fit_train_reference(dense["private_path"][:, 0], dense["private_rna"][:, 0])
        opt.add_param_group(dict(params=head.parameters(), lr=.003))
        loss, stats = model.objective(head, output, y, c)
        self.exact(stats["logits"], output[0])
        loss.backward()
        opt.step()
        output = model(x, r, n)
        loss, stats = model.objective(head, output, y, c)
        self.assertTrue(torch.isfinite(loss))
        self.assertGreater(stats["delta"].detach().abs().sum().item(), 0)
        # The bare interaction has no direct path to the global gate.
        g, unused = torch.autograd.grad(
            stats["delta"].square().mean(),
            (model.dense_partition.adjust, model.global_partition.adjust), allow_unused=True)
        self.gradient(g)
        self.assertIsNone(unused)

        saved = io.BytesIO()
        torch.save((model.state_dict(), head.state_dict()), saved)
        saved.seek(0)
        weights, readout = torch.load(saved, map_location="cpu", weights_only=True)
        other, restored = PredictiveDAMI(**self.config), JointPrivate("joint")
        other.load_state_dict(weights)
        restored.load_state_dict(readout)
        with torch.no_grad():
            def predict(net, h):
                logits, parts, _ = net.eval()(x[:, :1], r[:, :1], n)
                return h.eval().from_dense(logits, parts[1])[0]
            self.exact(predict(model, head), predict(other, restored))

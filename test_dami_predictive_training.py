"""Synthetic two-stage smoke tests. No file access to any patient dataset."""
import io
import unittest
import torch

from dami_predictive_training import PredictiveSurvival
from dami_pair_warmup import paired_loss, warmup_epoch
from dense_routed_baseline import DAMISurv


class TwoStageTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(71)
        self.kw = dict(path_dim=12,rna_dim=40,hidden=16,local_dim=8,path_views="feature_noise",
                       pathway_indices=[list(range(i,i+7)) for i in range(29)])
        self.x = torch.randn(24,3,64,12)
        self.r = torch.randn(24,3,40)
        self.n = torch.arange(41,65)
        self.y = torch.arange(24)%4
        self.c = (torch.arange(24)%3==1).float()

    def refs(self):
        yield self.x[:16,:1],self.r[:16,:1],self.n[:16]

    def batches(self):
        for i in [slice(8),slice(8,16)]:
            yield self.x[i],self.r[i],self.n[i],self.y[i],self.c[i]

    def test_two_phases(self):
        warm = PredictiveSurvival(self.kw)
        warm.calibrate(self.refs)
        hist = warm.train_epoch(warm.optimizer(),self.batches())
        self.assertEqual(len(hist["valid_cells"]),8)
        self.assertEqual(hist["patients"],16)
        before = warm.checkpoint()
        inp = (self.x[16:,:1],self.r[16:,:1],self.n[16:])
        model = PredictiveSurvival(self.kw,"joint")
        model.calibrate(self.refs,warmup=before)
        with torch.no_grad():
            self.assertTrue(torch.equal(model.eval()(*inp)["logits"],warm.eval()(*inp)["logits"]))
        results = model.train_epoch(model.optimizer(),self.batches())
        g = results["gradients"][1]
        for scale in ("dense_router","global_router"):
            self.assertGreater(g["full"][scale],0)
        self.assertGreater(g["from_head_only"]["dense_router"],0)
        self.assertEqual(g["from_head_only"]["global_router"],0)
        with io.BytesIO() as buf:
            torch.save(model.checkpoint(),buf)
            buf.seek(0)
            state = torch.load(buf,weights_only=True)
        replay = PredictiveSurvival.restore(state)
        with torch.no_grad():
            self.assertTrue(torch.equal(model.eval()(*inp)["logits"],replay(*inp)["logits"]))
        state["arm"]="stop"
        with self.assertRaises(RuntimeError):
            PredictiveSurvival.restore(state)

    def test_legacy_import(self):
        net = DAMISurv(**self.kw)
        legacy = dict(model_kwargs=self.kw,model_state=net.state_dict())
        obj = PredictiveSurvival(self.kw,"stop")
        obj.calibrate(self.refs,warmup=legacy)
        self.assertTrue(torch.equal(net.dense_path.weight,obj.model.dense_path.weight))
        hist=obj.train_epoch(obj.optimizer(),self.batches())
        self.assertEqual(max(hist["gradients"][1]["from_head_only"].values()),0)
        with self.assertRaises(RuntimeError):
            obj.calibrate(self.refs)

    def test_pairing_known_answer_and_invariances(self):
        x=torch.randn(16,5,8)
        sign=torch.where(torch.arange(8)%2==0,1.,-1.).expand(5,8)
        y=x*sign
        p=torch.full_like(x,.4)
        good=paired_loss(x,y,p,p,sign)
        wrong=paired_loss(x,y.roll(1,0),p,p,sign)
        self.assertLess(float(good),float(wrong))
        torch.testing.assert_close(good,paired_loss(x,x,p,p,torch.ones_like(sign)))
        order=torch.randperm(len(x))
        torch.testing.assert_close(good,paired_loss(x[order],y[order],p,p,sign))
        # A constant signature across patients carries no identifying information.
        constant=torch.ones_like(x)
        torch.testing.assert_close(paired_loss(constant,constant,p,p,sign),
                                   torch.tensor(16.).log())
        with self.assertRaises(ValueError):
            paired_loss(x[:1],y[:1],p[:1],p[:1],sign)

    def test_pairing_only_gradient_reaches_both_scales(self):
        obj=PredictiveSurvival(self.kw)
        obj.calibrate(self.refs)
        x,r,n,_,_=next(self.batches())
        _,parts,_=obj.model(x,r,n)
        for name,d in zip(("global","dense"),parts):
            q=getattr(obj.model,name+"_partition")
            a,b=d["routes"]
            loss=paired_loss(d["path"][:,0],d["rna"][:,0],a["prob"],b["prob"],q.orientation)
            grads=torch.autograd.grad(loss,(q.adjust,obj.model.patch_encoder[0].weight,
                                            obj.model.pathways.encoders[0][0].weight),retain_graph=True)
            for g in grads:
                self.assertTrue(torch.isfinite(g).all())
                self.assertGreater(float(g.norm()),0)
            self.assertGreater(float(grads[0][0].norm()),0)
            self.assertGreater(float(grads[0][1].norm()),0)

    def test_zero_weight_warmup_control_and_stage_transfer(self):
        net=PredictiveSurvival(self.kw)
        net.calibrate(self.refs)
        control=PredictiveSurvival.restore(net.checkpoint())
        paired=PredictiveSurvival.restore(net.checkpoint())
        net.train_epoch(net.optimizer(),self.batches())
        warmup_epoch(control,control.optimizer(),self.batches(),pair_weight=0.)
        for left,right in zip(net.parameters(),control.parameters()):
            torch.testing.assert_close(left,right,atol=0,rtol=0)
        h=warmup_epoch(paired,paired.optimizer(),self.batches(),pair_weight=.02)
        self.assertEqual(h["patients"],16)
        self.assertEqual(len(h["valid_cells"]),8)
        self.assertFalse(torch.equal(control.model.global_path.weight,paired.model.global_path.weight))
        joint=PredictiveSurvival(self.kw,"joint")
        joint.calibrate(self.refs,warmup=paired.checkpoint())
        x,r,n=next(self.refs())
        with torch.no_grad():
            torch.testing.assert_close(joint.eval()(x,r,n)["logits"],paired.eval()(x,r,n)["logits"],
                                       atol=0,rtol=0)
        with self.assertRaises(ValueError):
            warmup_epoch(joint,joint.optimizer(),self.batches())


if __name__=="__main__":
    torch.set_num_threads(1)
    unittest.main()

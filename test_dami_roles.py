import pytest
import torch
from evaluate_dami_roles import role_diagnostic


def problem():
    g=torch.Generator().manual_seed(19)
    a,b=torch.randn(2,160,2,8,generator=g)
    b[...,-4:]=-a[...,:4].flip(-1)
    m=torch.zeros_like(a[100:],dtype=torch.bool)
    m[...,:4]=True
    return (a[:100],b[:100]),(a[100:],b[100:]),(m,~m)


def test_non_diagonal_roles_identifiable_and_invertible():
    train,val,m=problem()
    res=role_diagnostic(train,val,{"correct":m,"inverted":m[::-1]},draws=200)
    pos=res["correct"]["combined"]
    neg=res["inverted"]["combined"]
    assert pos["difference"]>.6 and abs(pos["private_gain"])<.12
    assert pos["difference"]>pos["permutation_range95"][1]
    assert neg["difference"]==pytest.approx(-pos["difference"])
    assert neg["permutation_range95"]==pytest.approx([-v for v in pos["permutation_range95"][::-1]])


def test_absent_role_and_constant_partner():
    train,val,m=problem()
    z=torch.zeros_like(m[0])
    res=role_diagnostic(train,tuple(x*0 for x in val),{"one":(m[0],z),"none":(z,~z)},draws=30)
    assert res["none"]["combined"] is None and res["one"]["rna"]["metrics"] is None
    assert res["one"]["combined"]["difference"]==pytest.approx(0,abs=1e-12)
    assert res["one"]["path"]["patients"]==60 and res["one"]["path"]["tokens"]==120


def test_permutation_pairing_and_same_patient_cluster():
    train,val,m=problem()
    def run(t,v,mask):
        return role_diagnostic(t,v,{"m":mask},draws=100)["m"]["combined"]
    ref=run(train,val,m)
    twin=lambda xs:tuple(x.repeat(1,2,1) for x in xs)
    more=run(twin(train),twin(val),twin(m))
    assert more["difference"]==pytest.approx(ref["difference"])
    assert more["permutation_range95"]==pytest.approx(ref["permutation_range95"])
    wrong=run(train,(val[0],val[1].roll(1,0)),m)
    assert abs(wrong["difference"])<.1
    with pytest.raises(ValueError):
        run(train,val,(m[0].float(),m[1]))

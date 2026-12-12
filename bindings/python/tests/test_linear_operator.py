"""The operator type through the binding (nxr_neuro.LinearOperator, nxr_neuro.Space): `@` composes and applies, `.H` is the adjoint in the spaces' metrics, `.T` the
transpose, `+` and scalars combine, `fuse()` fuses exactly, the constructors make each form, and a stored Operator's `linear()` gives it back. Synthetic data only."""

import numpy as np
import pytest
import scipy.sparse as sp

import nxr_neuro as nn
from nxr_neuro import LinearOperator as L, Space


def test_compose_apply_adjoint_and_combinators():
    rng = np.random.default_rng(1)
    a, b, c = Space("a", 5, metric=rng.random(5) + 0.5), Space("b", 4), Space("c", 3, metric=sp.diags(rng.random(3) + 1.0))
    A = L.dense(rng.standard_normal((4, 5)), a, b)
    B = L.sparse(sp.random(3, 4, density=0.6, random_state=2), b, c)
    x = rng.standard_normal(5)
    np.testing.assert_allclose((B @ A) @ x, B @ (A @ x))
    for op in (A, B @ A, A.H, A.T, A + A, 2.5 * A, -A, L.kronecker(A, B), L.vertical_stack([A, A]), L.block_diagonal([A, B])):
        assert op.dot_test()["passed"], op.form
    assert (B @ A).fuse()[0].form == "dense"
    with pytest.raises(ValueError):
        A @ B


def test_forms():
    rng = np.random.default_rng(3)
    t = Space("time", 32)
    F = L.fourier(t, "frequency")
    assert F.codomain.size == 17 and "orthogonal" in F.structure and F.inverse_kind == "left"
    x = rng.standard_normal(32)
    np.testing.assert_allclose(F.inverse() @ (F @ x), x, atol=1e-12)
    fused, record = (F.inverse() @ F).fuse()
    assert fused.form == "identity" and record
    W = L.filterbank_analysis({"family": "meyer", "sides": "analytic", "gain": 1.0}, 100.0, 32, F.codomain, "meyer")
    assert W.dot_test()["passed"] and W.inverse_check()["passed"]
    R = L.restriction(Space("p", 6), [1, 4], "two")
    assert R.inverse_kind == "right" and R.inverse_check()["passed"]
    Q = np.linalg.qr(rng.standard_normal((10, 4)))[0]
    analysis, synthesis = L.modes(Q, np.ones(10), [0] * 4, Space("surface", 10, metric=np.ones(10)), "eigenvalue")
    assert (analysis @ synthesis).fuse()[0].form == "identity"
    P = L.prolongation(sp.csr_matrix(np.kron(np.eye(2), np.ones((3, 1)))), Space("coarse", 2, metric=np.full(2, 3.0)), Space("fine", 6, metric=np.ones(6)))
    assert P.inverse_check()["passed"] and P.dot_test()["passed"]


def test_stored_operator_linear(tmp_path):
    ds = tmp_path / "demo"
    nn.create.dataset(dataset=ds)
    nn.create.subject(dataset=ds, name="S1")
    nn.add.points(dataset=ds, subject="S1", name="sensors", positions=np.eye(4, 3))
    M = np.arange(16.0).reshape(4, 4)
    nn.add.operator(dataset=ds, subject="S1", name="mix", from_manifold="sensors", to_manifold="sensors", values=M)
    op = nn.open_dataset(ds).subject("S1").operator("mix").linear()
    assert op.form == "dense" and op.domain.manifold == "sensors"
    np.testing.assert_allclose(op @ np.eye(4), M)

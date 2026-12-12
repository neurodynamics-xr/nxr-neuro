"""THE SERIALISED LINEAR OPERATOR through the binding (nxr/session/describe.h): tutorial 25's joint wavelet as one expression (a filter localized at a centre,
read on a run of the time line), described for another executor: its form tree, its arrays by id (a matrix column-major), its uniforms. Synthetic only."""

import numpy as np

import nxr_neuro as nn

Op, Space = nn.LinearOperator, nn.Space


def test_the_joint_wavelet_described():
    V, K, N, rate = 12, 6, 32, 64.0
    syn = np.linalg.qr(np.sin(0.7 * np.outer(np.arange(1, V + 1), np.arange(1, K + 1))))[0]
    lam = 100.0 * np.arange(K) ** 2
    freq = np.fft.rfftfreq(N, 1 / rate)
    vertices, modes, time = Space("sensors", V), Space("eigenvalue", K), Space("time", N)
    fourier = Op.fourier(time, "frequency")
    spatial = Op.compose([Op.dense(syn, modes, vertices), Op.filter(modes, lam, "meyer", 900.0, 2.0), Op.dense(syn.T.copy(), vertices, modes)])
    temporal = Op.compose([fourier.inverse(), Op.filter(fourier.codomain, freq, "meyer", 8.0, 1.0), fourier])
    wavelet = Op.compose([Op.kronecker(spatial, Op.compose([Op.restriction(time, list(range(8, 16)), "time cell"), temporal])),
                          Op.kronecker(Op.embedding(vertices, [3], "centre vertex"), Op.embedding(time, [10], "centre sample"))])
    document, arrays = wavelet.describe(result_name="joint wavelet")
    assert document["operator"]["form"] == "composition" and document["result"]["size"] == V * 8 and set(arrays) == set(document["arrays"])
    assert document["uniforms"]["eigenvalue.centre"]["value"] == 900.0 and document["uniforms"]["time cell.start"] == {"kind": "run", "value": 8, "count": 8, "full": N}
    dense = [a for k, a in arrays.items() if document["arrays"][k]["shape"] == [V, K]]
    assert len(dense) == 1 and np.array_equal(dense[0], syn)          # column-major bytes read back as the matrix
    u = np.asarray(wavelet.apply(np.ones(1)))                          # the core's result, the reference an executor is compared with
    assert u.shape == (V * 8,) and np.abs(u).max() > 0

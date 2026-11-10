"""050 addendum: cross-sectional DMD predicts a noiseless linear system exactly; direction comes from b*Psi."""
import numpy as np

from research.koopman_dmd.xsdmd import dmd_predict


def test_exact_on_linear_system():
    rng = np.random.default_rng(0)
    A = np.array([[0.99, 0.02, 0.0], [-0.02, 0.99, 0.01], [0.0, 0.0, 1.001]])
    x = [rng.normal(size=3)]
    for _ in range(30):
        x.append(A @ x[-1])
    W = np.array(x).T                                  # (3, 31)
    for l in (1, 5):
        d, _ = dmd_predict(W, l)
        truth = np.linalg.matrix_power(A, l) @ W[:, -1] - W[:, -1]
        assert np.allclose(d, truth, atol=1e-8)


def test_growing_mode_with_negative_loading_predicts_down():
    # one growing mode (mu = 1.01) whose loading on asset 0 is negative: |mu| > 1 alone says nothing about direction
    A = np.diag([1.01, 0.9])
    Q = np.array([[-1.0, 0.3], [0.5, 1.0]])
    M = Q @ A @ np.linalg.inv(Q)
    x = [Q @ np.array([1.0, 1.0])]
    for _ in range(20):
        x.append(M @ x[-1])
    d, _ = dmd_predict(np.array(x).T, 3)
    assert d[0] < 0

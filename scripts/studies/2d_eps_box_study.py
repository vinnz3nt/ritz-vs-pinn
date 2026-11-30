import numpy as np

import jax.numpy as jnp
import jax

from ritz_vs_pinn.config import MMS_FUNCTIONS
from ritz_vs_pinn.model_saving import history_store, model_store
from ritz_vs_pinn.training import optimize
from ritz_vs_pinn.finite_difference_solver import laplacian_hypercube

import scipy.sparse.linalg as spspl
from scipy.fft import dstn

pi = jnp.pi

STUDY = "2d_eps_box"
PROBLEM_NAME = "epsilon_box_2d"

EPS = 1e-1
C = jnp.array([0.5, 0.5])
M = 200

def box_source(x, eps=EPS, c=C):
    """f(x) = 1/eps^2 on the eps-box around c, 0 elsewhere. x has shape (2,)."""
    inside = jnp.all(jnp.abs(x - c) < eps / 2)
    return jnp.where(inside, 1.0 / eps**2, 0.0)

def interior_nodes(n, dim=2):
    h = 1.0 / (n + 1)
    axis = h * np.arange(1, n + 1)
    grids = np.meshgrid(*([axis] * dim), indexing="ij")   # matches the Kronecker ordering
    return np.stack([g.ravel() for g in grids], axis=-1), h  # (n^dim, dim)

def box_rhs(n, eps, c=(0.5, 0.5)):
    """Cell-averaged f = 1/eps^2 · 1_box on the interior nodes."""
    pts, h = interior_nodes(n, 2)
    lo, hi = np.asarray(c) - eps / 2, np.asarray(c) + eps / 2
    # overlap of each node's cell [x-h/2, x+h/2] with the box, per axis
    overlap = np.clip(np.minimum(pts + h/2, hi) - np.maximum(pts - h/2, lo), 0.0, None)
    return np.prod(overlap, axis=-1) / (h**2 * eps**2), pts, h


def fd_to_sine_series(U, n, M=64):
    a = dstn(np.asarray(U), type=1) / (n + 1) ** 2   # a[m-1, k-1] multiplies sin(mπx) sin(kπy)
    A = jnp.asarray(a[:M, :M])                        # keep the low modes; high ones are FD noise
    K = jnp.arange(1, M + 1)
    def u(x):
        return jnp.sin(K * jnp.pi * x[0]) @ A @ jnp.sin(K * jnp.pi * x[1])
    return u

n = 512
b, pts, h = box_rhs(n, eps=EPS)
A = laplacian_hypercube(n, 2)
u = spspl.spsolve(A.tocsc(), b)          # shape (n*n,), same ordering as pts
U = u.reshape(n, n)  

u_func = fd_to_sine_series(U, n, M)


DISCONT_NAME = "epsilon_box"
DISCONT_FN = {
    "f" : box_source,
    "g" : lambda x: 0,
    "u" : u_func
    }

PROBLEMS = {
    "discont": DISCONT_NAME,
}

MMS_FUNCTIONS[DISCONT_NAME] = DISCONT_FN

lr = 1e-3
epochs = 15000
weight = 100
N_interior = 3000
N_boundary = 2000
DIM = 2
hyper_params = {
    "in_size": DIM,
    "out_size": 'scalar',
    "width": 64,
    "depth": 3,
    "dimension" : DIM,
    "activation": "sigmoid",
    "keyword": "key_2",
    "optimizer": "adam",
    "opt_args": (lr,),
    "n_epochs": epochs,
    "weight": weight,
    "n_interior": N_interior,
    "n_boundary": N_boundary,
    "mms_functions": DISCONT_NAME
}

METHODS = ('ritz','pinn')

mesh = jnp.linspace(0,1,100)

def main():
    for loss_fn in METHODS:
        hyper_params['loss'] = loss_fn
        print(f"{STUDY}: {loss_fn}, {PROBLEM_NAME}, D={DIM}")
        trained, history = optimize(hyper_params)
        run_path = model_store(f"{STUDY}_{loss_fn}_{PROBLEM_NAME}_D{DIM}", trained, hyper_params)
        history_store(
            loss=history["loss"],
            H1_error=history["H1_error"],
            L2_error=history["L2_error"],
            run=run_path
        )


if __name__ == "__main__":
    main()
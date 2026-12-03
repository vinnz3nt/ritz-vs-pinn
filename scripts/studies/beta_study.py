"""
A study that studies how beta affects performance for different dims for ritz vs pinn
"""

import jax.numpy as jnp
import jax
import numpy as np
import matplotlib.pyplot as plt
from ritz_vs_pinn.config import MMS_FUNCTIONS, study_dir
from ritz_vs_pinn.model_saving import history_store, model_store, latest_study
from ritz_vs_pinn.training import optimize

STUDY = "varying_beta_study"

DIMS = [2, 10, 50, 100]
BETA = [1, 10, 100, 1000, 10_000]   
METHODS = ('ritz','pinn')
N_runs = 5
N = 1024

lr = 1e-3
epochs = 5000

hyper_params = {
    "in_size": None,
    "out_size": 'scalar',
    "width": 64,
    "depth": 3,
    "dimension" : None,
    "activation": "tanh",
    "keyword": "small_d_study",
    "optimizer": "adam",
    "opt_args": (lr,),
    "n_epochs": epochs,
    "weight": None,
    "n_interior": N,
    "n_boundary": N,
    "mms_functions": "general_sinus_sum"
}


def main():
    # One folder per invocation: checkpoints/varying_beta_study_<timestamp>/<method>_D<dim>/
    study = latest_study(STUDY)
    for dim in DIMS:
        hyper_params['dimension'] = dim
        hyper_params['in_size'] = dim
        for beta in BETA:
            hyper_params["weight"] = beta
            for loss_fn in METHODS:
                if (study / f"{loss_fn}_{beta}_D{dim}").exists():
                    print(f"Skipping {loss_fn}_{beta}_D{dim} (already done)")
                    continue
                hyper_params['loss'] = loss_fn
                print(f"Sinus sum: {loss_fn}, D={dim}")
                histories = {"loss": [], "H1_error": [], "L2_error": []}
                for i in range(N_runs):
                    hyper_params["keyword"] = f"varying_beta_study_{i}"
                    print(f"Run [{i+1}/{N_runs}]\t type: {loss_fn}\t dim: {dim}")
                    trained_model, history = optimize(hyper_params)
                    for k in histories:
                        histories[k].append(np.asarray(history[k]))
                history_averaged = {k: np.mean(v, axis=0) for k, v in histories.items()}

                    
                run_path = model_store(f"{loss_fn}_{beta}_D{dim}", trained_model, hyper_params, parent=study, save_model=False)
                history_store(
                    loss=history_averaged["loss"],
                    H1_error=history_averaged["H1_error"],
                    L2_error=history_averaged["L2_error"],
                    run=run_path
                )

if __name__ == "__main__":
    main()
import jax.numpy as jnp
import jax
import matplotlib.pyplot as plt
from ritz_vs_pinn.config import MMS_FUNCTIONS, study_dir
from ritz_vs_pinn.model_saving import history_store, model_store
from ritz_vs_pinn.training import optimize, optimize_sobol
from time import perf_counter as pc


STUDY = "iteration_vs_time"

DIMS = [1,20,50,100]
METHODS = ('ritz','pinn',)

lr = 1e-3
epochs = 10000
weight = 500
N_interior = 1024
N_boundary = 1024

hyper_params = {
    "in_size": None,
    "out_size": 'scalar',
    "width": 100,
    "depth": 3,
    "dimension" : None,
    "activation": "sigmoid",
    "keyword": "itr_time",
    "optimizer": "adam",
    "opt_args": (lr,),
    "n_epochs": epochs,
    "weight": weight,
    "n_interior": N_interior,
    "n_boundary": N_boundary,
    "mms_functions": "general_sinus_sum",
    'loss': None
}


def main():
    study = study_dir(STUDY)
    for dim in DIMS:
        hyper_params['dimension'] = dim
        hyper_params['in_size'] = dim
        for loss_fn in METHODS:
            hyper_params['loss'] = loss_fn
            print(f"Sinus sum: {loss_fn}, D={dim}")
            start = pc()
            trained_model, history, time_arr = optimize(hyper_params,TIME=True)
            end = pc()
            hyper_params['time'] = end - start
            print('Time:',end-start)
            run_path = model_store(f"{loss_fn}_D{dim}", trained_model, hyper_params, parent=study)
            history_store(
                loss=history["loss"],
                H1_error=history["H1_error"],
                L2_error=history["L2_error"],
                run=run_path,
                time = time_arr,
            )

if __name__ == "__main__":
    main()
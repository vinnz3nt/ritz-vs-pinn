"""
Plot the results of scripts/studies/iteration_vs_error.py.

Reads every run in the newest checkpoints/iteration_vs_time_<timestamp>/ study
folder (the study script saves under STUDY = "iteration_vs_time") and makes two
figures in figures/iteration_vs_error/:

L2_vs_time.pdf  relative L2 error against elapsed training time
H1_vs_time.pdf  relative H1 error against elapsed training time

Each figure is a 2x2 grid with one panel per dimension D, Deep Ritz and PINN
in the same panel.

Elapsed time comes from itr_time.npy: the cumulative wall-clock time of the
optimizer steps only (the error evaluation each epoch is not counted). The
first step includes JIT compilation, so curves start a little to the right
of t = 0.
"""

import matplotlib.pyplot as plt
import numpy as np

from ritz_vs_pinn.config import PATHS
from ritz_vs_pinn.model_saving import history_unpack, latest_study, study_runs
from ritz_vs_pinn.plotting import plots, style

STUDY = "iteration_vs_time"   # name the study script saves under
FIGURE_DIR = "iteration_vs_error"
DIMS = (1, 20, 50, 100)
METHODS = ("ritz", "pinn")
METHOD_LABELS = {"ritz": "Deep Ritz", "pinn": "PINN"}
METRICS = {"L2": r"relative $L^2$ error", "H1": r"relative $H^1$ error"}


def load_runs(study):
    """{method: {D: {"time": array, "L2": array, "H1": array}}} for every run in the study."""
    runs = {m: {} for m in METHODS}
    for run, hp in study_runs(study):
        method, D = hp["loss"], hp["dimension"]
        _, H1, L2, time = history_unpack(run, with_time=True)
        if time is None or L2 is None or H1 is None:
            print(f"Skipping {run.name}: no time or error history saved")
            continue
        if len(time) != len(L2):
            raise ValueError(f"{run.name}: {len(time)} times but {len(L2)} errors")
        if D in runs[method]:
            raise ValueError(f"Two {method} runs with D={D} in {study}")
        runs[method][D] = {"time": time, "L2": L2, "H1": H1}

    for m in METHODS:
        missing = [D for D in DIMS if D not in runs[m]]
        if missing:
            print(f"Warning: no {METHOD_LABELS[m]} runs for D = {missing}")
    return runs


def plot_error_vs_time(runs, key):
    fig, axes = plt.subplots(2, 2, figsize=style.figsize(1.0, aspect=0.8))
    for ax, D in zip(axes.flat, DIMS):
        curves = [
            plots.Curve(x=runs[m][D]["time"], y=runs[m][D][key],
                        method=m, label=METHOD_LABELS[m])
            for m in METHODS if D in runs[m]
        ]
        plots.plot_curves(ax, curves, xlabel="elapsed time [s]",
                          ylabel=METRICS[key], logy=True)
        if ax.get_legend() is not None:
            ax.get_legend().remove()  # one shared legend below
        ax.set_title(f"$D={D}$")

    # Labels only on the outer edges of the grid
    for ax in axes[0, :]:
        ax.set_xlabel("")
    for ax in axes[:, 1]:
        ax.set_ylabel("")

    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=len(METHODS))
    return fig


def main():
    style.apply_style()
    study = latest_study(STUDY)
    print(f"Study: {study.name}")
    runs = load_runs(study)

    out = PATHS.figures / FIGURE_DIR
    out.mkdir(parents=True, exist_ok=True)
    for key in METRICS:
        fig = plot_error_vs_time(runs, key)
        path = style.save(fig, f"{FIGURE_DIR}/{key}_vs_time", final=False)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()

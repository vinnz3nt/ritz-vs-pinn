import importlib.util

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from ritz_vs_pinn.config import PATHS
from ritz_vs_pinn.model_saving import history_unpack, latest_run, model_unpack
from ritz_vs_pinn.plotting import plots, style
from ritz_vs_pinn.plotting.plots import Curve

STUDY = "2d_eps_box"
STUDY_FILE = "2d_eps_box_study"
METHODS = ("ritz", "pinn")
METHOD_LABELS = {"ritz": "Deep Ritz", "pinn": "PINN"}
METRICS = {"L2": r"relative $L^2$ error", "H1": r"relative $H^1$ error"}

TAIL = 1000     # epochs for the "typical final error" median
SMOOTH = 100    # rolling-median window for the error histories
N_GRID = 201    # points per axis for the heatmaps
N_SLICE = 2001  # points along the slice (fine, so the box is resolved)
ZOOM = 5        # zoomed slice spans c ± ZOOM * eps


def load_study_module():
    """Import the study script without training (registers the problem, builds u_func)."""
    path = PATHS.scripts / "studies" / f"{STUDY_FILE}.py"
    spec = importlib.util.spec_from_file_location(f"{STUDY}_study", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def load_runs(study):
    """{method: {"run", "net", "L2", "H1"}} from the newest run of each method."""
    D = study.DIM
    runs = {}
    for m in METHODS:
        run = latest_run(f"{STUDY}_{m}_{study.PROBLEM_NAME}_D{D}")
        _, H1, L2 = history_unpack(run)
        if L2 is None or H1 is None:
            raise FileNotFoundError(f"{run.name}: no error history saved")
        runs[m] = {"run": run, "net": model_unpack(run), "L2": L2, "H1": H1}
        print(f"{m}: {run.name}")
    return runs


def print_final_errors(runs):
    print(f"\nFinal errors: last epoch (saved model) | median of last {TAIL} epochs")
    print(f"{'method':8s}{'L2 last':>11s}{'L2 median':>11s}{'H1 last':>11s}{'H1 median':>11s}")
    for m in METHODS:
        r = runs[m]
        print(f"{m:8s}"
            f"{r['L2'][-1]:11.3e}{np.median(r['L2'][-TAIL:]):11.3e}"
            f"{r['H1'][-1]:11.3e}{np.median(r['H1'][-TAIL:]):11.3e}")
    print()


def rolling_median(y, window):
    windows = np.lib.stride_tricks.sliding_window_view(y, window)
    epochs = np.arange(len(windows)) + window // 2 + 1
    return epochs, np.median(windows, axis=1)


def plot_error_histories(runs):
    fig, axes = plt.subplots(1, 2, figsize=style.figsize(1.0, aspect=0.42), sharex=True)
    for ax, (key, ylabel) in zip(axes, METRICS.items()):
        curves = []
        for m in METHODS:
            raw = runs[m][key]
            ax.plot(np.arange(1, len(raw) + 1), raw, linewidth=0.4, alpha=0.25,
                    zorder=1, **style.method_style(m, markers=False))
            curves.append(Curve(*rolling_median(raw, SMOOTH), m, METHOD_LABELS[m]))
        plots.plot_training_curves(ax, curves, ylabel=ylabel)
    axes[1].get_legend().remove()
    return fig


def _eval(fn, pts):
    return np.asarray(jax.vmap(fn)(jnp.asarray(pts))).reshape(-1)


def _draw_box(ax, study):
    """Outline the support of f."""
    c, eps = np.asarray(study.C), study.EPS
    ax.add_patch(Rectangle(c - eps / 2, eps, eps, fill=False,
                            edgecolor=style.INK, linewidth=0.6, linestyle="--"))


def plot_solutions(runs, study):
    """One figure per method: prediction | reference | |error|."""
    axis = np.linspace(0.0, 1.0, N_GRID)
    X, Y = np.meshgrid(axis, axis, indexing="ij")
    pts = np.stack([X.ravel(), Y.ravel()], axis=-1)
    U_exact = _eval(study.u_func, pts).reshape(X.shape)

    figs = {}
    for m in METHODS:
        U_pred = _eval(runs[m]["net"], pts).reshape(X.shape)
        fig, axes = plt.subplots(1, 3, figsize=style.panel_figsize(3, panel_aspect=0.85))
        plots.plot_solution_comparison(axes, X, Y, U_pred, U_exact)
        for ax in axes:
            _draw_box(ax, study)
        figs[m] = fig
    return figs


def plot_slice(runs, study):
    """u along y = c_1: whole domain (left) and zoomed on the box (right)."""
    c, eps = np.asarray(study.C), study.EPS
    fig, axes = plt.subplots(1, 2, figsize=style.figsize(1.0, aspect=0.42))
    ranges = [(0.0, 1.0),
            (max(0.0, c[0] - ZOOM * eps), min(1.0, c[0] + ZOOM * eps))]
    for ax, (lo, hi), label in zip(axes, ranges, ("(a)", "(b)")):
        s = np.linspace(lo, hi, N_SLICE)
        pts = np.stack([s, np.full_like(s, c[1])], axis=-1)
        exact = _eval(study.u_func, pts)
        preds = [Curve(s, _eval(runs[m]["net"], pts), m, METHOD_LABELS[m]) for m in METHODS]
        plots.plot_slice(ax, s, preds, exact, ylabel=rf"$u(x, {c[1]:g})$")
        for line in ax.get_lines():
            line.set_markevery(len(s) // 10)
        ax.axvspan(c[0] - eps / 2, c[0] + eps / 2, color=style.GRID,
                    alpha=0.6, linewidth=0, zorder=0)
        plots.add_panel_label(ax, label)
    axes[1].set_ylabel("")
    axes[1].get_legend().remove()
    return fig


def main():
    style.apply_style()
    study = load_study_module()
    print(f"eps = {study.EPS}, centre = {np.asarray(study.C)}")
    runs = load_runs(study)
    print_final_errors(runs)

    (PATHS.figures / STUDY).mkdir(parents=True, exist_ok=True)
    figures = {"error_histories": plot_error_histories(runs), "slice": plot_slice(runs, study)}
    figures |= {f"solution_{m}": fig for m, fig in plot_solutions(runs, study).items()}
    for name, fig in figures.items():
        path = style.save(fig, f"{STUDY}/{name}", final=False)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
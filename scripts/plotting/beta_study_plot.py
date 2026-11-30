"""
Plot the results of scripts/studies/beta_study.py.

Reads every run in the newest checkpoints/varying_beta_study_<timestamp>/
study folder and makes three figures in figures/varying_beta_study/:

error_vs_beta.pdf       final relative L2 (top) and H1 (bottom) error against
                        the boundary weight beta, one panel per D, Ritz vs PINN
error_vs_dimension.pdf  final relative L2 (top) and H1 (bottom) error against
                        D, Ritz (left) and PINN (right), one curve per beta
error_histories.pdf     relative L2 error against epoch, one curve per beta,
                        one column per D, Ritz (top) and PINN (bottom)
"""

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import NullLocator

from ritz_vs_pinn.config import PATHS
from ritz_vs_pinn.model_saving import history_unpack, latest_study, study_runs
from ritz_vs_pinn.plotting import plots, style

STUDY = "varying_beta_study"
METHODS = ("ritz", "pinn")
METHOD_LABELS = {"ritz": "Deep Ritz", "pinn": "PINN"}
METRICS = {"L2": r"relative $L^2$ error", "H1": r"relative $H^1$ error"}

# The per-epoch errors are Monte Carlo estimates on freshly sampled points and
# jump around from epoch to epoch, so "final error" is the mean of the last
# TAIL epochs. 5% of the 5000 epochs, the same fraction as the other studies.
TAIL = 250


def load_runs(study):
    """{method: {D: {beta: {"L2": array, "H1": array}}}} for every run in the study."""
    runs = {m: {} for m in METHODS}
    for run, hp in study_runs(study):
        method, D, beta = hp["loss"], hp["dimension"], hp["weight"]
        _, H1, L2 = history_unpack(run)
        if L2 is None or H1 is None:
            print(f"Skipping {run.name}: no error history saved")
            continue
        by_beta = runs[method].setdefault(D, {})
        if beta in by_beta:
            raise ValueError(f"Two {method} runs with D={D}, beta={beta} in {study}")
        by_beta[beta] = {"L2": L2, "H1": H1}

    for m in METHODS:
        if not runs[m]:
            raise FileNotFoundError(f"No '{m}' runs found in {study}")
    return runs


def all_dims(runs):
    return sorted(set().union(*(runs[m] for m in METHODS)))                     


def all_betas(runs):
    return sorted({b for m in METHODS for by_beta in runs[m].values() for b in by_beta})


def beta_colors(betas):
    """Sequential ramp: light = small beta, dark = large beta. Skip the palest end."""
    return dict(zip(betas, style.CMAP_FIELD(np.linspace(0.25, 1.0, len(betas)))))


def beta_label(beta):
    """1 -> '$10^{0}$', 1000 -> '$10^{3}$'; falls back to the plain number."""
    exp = np.log10(beta)
    return rf"$10^{{{int(exp)}}}$" if np.isclose(exp, round(exp)) else f"{beta:g}"


def final_error(err):
    return err[-TAIL:].mean()


def plot_error_vs_beta(runs):
    dims, betas = all_dims(runs), all_betas(runs)
    fig, axes = plt.subplots(                                                   
        2, len(dims), figsize=style.figsize(1.0, aspect=0.6),
        sharex=True, sharey="row", squeeze=False,
    )
    for col, D in enumerate(dims):
        for row, (key, ylabel) in enumerate(METRICS.items()):
            ax = axes[row, col]
            curves = []                                                         
            for m in METHODS:
                if D not in runs[m]:
                    continue
                bs = np.array(sorted(runs[m][D]))
                final = np.array([final_error(runs[m][D][b][key]) for b in bs])
                curves.append(plots.Curve(x=bs, y=final, method=m, label=METHOD_LABELS[m]))
            plots.plot_sweep(
                ax, curves,
                xlabel=r"boundary weight $\beta$" if row == 1 else "",
                ylabel=ylabel if col == 0 else "",
                logx=True,
            )
            if ax.get_legend() is not None:
                ax.get_legend().remove()
            ax.set_xticks(betas, labels=[beta_label(b) for b in betas])
            ax.xaxis.set_minor_locator(NullLocator())
        plots.add_panel_label(axes[0, col], f"$D={D}$")

    # One shared legend instead of one per panel
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside upper center", ncols=len(METHODS))
    return fig


def plot_error_vs_dimension(runs):
    dims, betas = all_dims(runs), all_betas(runs)
    colors = beta_colors(betas)
    marker = {m: style.method_style(m)["marker"] for m in METHODS}

    fig, axes = plt.subplots(
        2, len(METHODS), figsize=style.figsize(1.0, aspect=0.75),
        sharex=True, sharey="row", squeeze=False,
    )
    for col, m in enumerate(METHODS):
        for row, (key, ylabel) in enumerate(METRICS.items()):
            ax = axes[row, col]
            for beta in betas:
                Ds = np.array([D for D in sorted(runs[m]) if beta in runs[m][D]])
                if len(Ds) == 0:
                    continue
                final = np.array([final_error(runs[m][D][beta][key]) for D in Ds])
                ax.plot(Ds, final, color=colors[beta], marker=marker[m],
                        linewidth=1.0, label=rf"$\beta=${beta_label(beta)}")
            ax.set_xscale("log")
            ax.set_yscale("log")
            # Label exactly the dimensions that were run, as plain numbers
            ax.set_xticks(dims, labels=[str(D) for D in dims])
            ax.xaxis.set_minor_locator(NullLocator())
            if col == 0:
                ax.set_ylabel(ylabel)
            if row == 1:
                ax.set_xlabel("dimension $D$")
        plots.add_panel_label(axes[0, col], METHOD_LABELS[m])

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside right center")
    return fig


def plot_error_histories(runs, key="L2"):
    dims, betas = all_dims(runs), all_betas(runs)                               
    colors = beta_colors(betas)

    fig, axes = plt.subplots(
        len(METHODS), len(dims), figsize=style.figsize(1.0, aspect=0.6),
        sharex=True, sharey=True, squeeze=False,
    )
    for row, m in enumerate(METHODS):
        for col, D in enumerate(dims):
            ax = axes[row, col]
            for beta in sorted(runs[m].get(D, {})):
                err = runs[m][D][beta][key]
                ax.plot(np.arange(1, len(err) + 1), err, color=colors[beta],
                        linewidth=0.8, label=rf"$\beta=${beta_label(beta)}")
            ax.set_yscale("log")
            if row == 0:
                plots.add_panel_label(ax, f"$D={D}$")
            if row == len(METHODS) - 1:
                ax.set_xlabel("epoch")
            if col == 0:
                ax.set_ylabel(f"{METHOD_LABELS[m]}\n{METRICS[key]}")

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside right center")
    return fig


def main():
    style.apply_style()                                                         
    study = latest_study(STUDY)
    print(f"Study: {study.name}")
    runs = load_runs(study)
    for m in METHODS:
        for D in sorted(runs[m]):
            print(f"{METHOD_LABELS[m]}, D={D}: beta = {sorted(runs[m][D])}")

    out = PATHS.figures / STUDY
    out.mkdir(parents=True, exist_ok=True)
    for name, fig in (
        ("error_vs_beta", plot_error_vs_beta(runs)),
        ("error_vs_dimension", plot_error_vs_dimension(runs)),
        ("error_histories", plot_error_histories(runs, key="L2")),
    ):
        path = style.save(fig, f"{STUDY}/{name}", final=False)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()
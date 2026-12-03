"""
Plot the results of the eureka study (scripts/studies/eureka_study.ipynb and
eureka_study_part2.ipynb, merged into checkpoints/eureka_unified_<timestamp>/).

Reads every run in the newest checkpoints/eureka_unified_<timestamp>/ folder
(<method>_D<dim>_seed<k>/ with hyperparams.json, final_eval.json, L2_error.npy,
H1_error.npy) and makes four figures in figures/eureka_unified/:

Errors (same format as the other studies)
    final_error.pdf      final relative L2 and H1 error against D, Ritz vs PINN
                         (mean over seeds, band = min-max over seeds)
    histories.pdf        seed-averaged L2 and H1 error against epoch, one curve per D

Time
    training_time.pdf    training time against D, Ritz vs PINN
    error_vs_time.pdf    final L2 and H1 error against training time, one point per D

Final errors are the notebook's final_eval.json values: each model evaluated on a
fixed set of 2^16 interior + 2^16 boundary points per D, shared by every run at that D.
The histories were logged every `log_every` epochs on a fixed 2048 + 2048 point set.

Training time is final_eval.json's train_seconds (wall clock of the training loop on
the Colab GPU). The training step is compiled once per (method, D) during the first
seed's run, so seed 0 includes JIT compilation and is a few seconds slower. Wall clock
also counts any time the Colab session stalled (pinn_D65_seed1 took ~24 000 s against
~340 s for the other seeds). The time figures therefore show the median over seeds and
no min-max band, and main() prints every run slower than SLOW_FACTOR x its median.
"""

import json

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize

from ritz_vs_pinn.config import PATHS
from ritz_vs_pinn.model_saving import history_unpack, latest_study, study_runs
from ritz_vs_pinn.plotting import plots, style

STUDY = "eureka_unified"
METHODS = ("ritz", "pinn")
METHOD_LABELS = {"ritz": "Deep Ritz", "pinn": "PINN"}
METRICS = {"L2": r"relative $L^2$ error", "H1": r"relative $H^1$ error"}
FINAL_EVAL_FILE = "final_eval.json"
BAND_ALPHA = 0.2
SLOW_FACTOR = 3   # report runs whose training time exceeds this multiple of their (method, D) median


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def load_runs(study):
    """{(method, D): [run dict per seed, sorted by seed]}.

    Each run dict has seed, L2, H1, train_seconds (from final_eval.json) and the
    histories L2_hist, H1_hist with their epochs.
    """
    runs, seeds_seen = {}, set()
    for run, hp in study_runs(study):
        final_file = run / FINAL_EVAL_FILE
        if not final_file.exists():
            raise FileNotFoundError(f"{run.name}: no {FINAL_EVAL_FILE} (run not finished?)")
        final = json.loads(final_file.read_text())
        _, H1_hist, L2_hist = history_unpack(run)
        if L2_hist is None or H1_hist is None:
            raise ValueError(f"{run.name}: no error history saved")
        if final["epochs_completed"] != hp["n_epochs"]:
            raise ValueError(f"{run.name}: stopped early after {final['epochs_completed']} epochs")

        log_every = hp["log_every"]
        runs.setdefault((hp["loss"], hp["dimension"]), []).append({
            "seed": hp["seed"],
            "L2": final["L2"],
            "H1": final["H1"],
            "train_seconds": final["train_seconds"],
            "epochs": log_every * np.arange(1, len(L2_hist) + 1),
            "L2_hist": L2_hist,
            "H1_hist": H1_hist,
        })
        seeds_seen.add(hp["seed"])

    dims = sorted({D for _, D in runs})
    missing = [(m, D, s) for m in METHODS for D in dims for s in sorted(seeds_seen)
               if s not in {r["seed"] for r in runs.get((m, D), [])}]
    if missing:
        raise FileNotFoundError(f"Missing runs (method, D, seed): {missing}")

    for key in runs:
        runs[key].sort(key=lambda r: r["seed"])
    return runs, dims


def per_seed(runs, m, dims, field):
    """(len(dims), n_seeds) array of one final_eval field."""
    return np.array([[r[field] for r in runs[(m, D)]] for D in dims])


# ---------------------------------------------------------------------------
# Plot helpers
# ---------------------------------------------------------------------------

def _band(ax, x, values, method):
    """Min-max over seeds (values: (len(x), n_seeds)) as a shaded band."""
    ax.fill_between(x, values.min(axis=1), values.max(axis=1),
                    color=style.method_style(method)["color"], alpha=BAND_ALPHA,
                    linewidth=0)


def _dimension_colors(dims):
    # Sequential ramp: light = low D, dark = high D. Skip the palest end, which is hard to see on white.
    norm = Normalize(vmin=min(dims), vmax=max(dims))
    cmap = style.CMAP_FIELD

    def color(D):
        return cmap(0.25 + 0.75 * norm(D))

    # Colorbar showing the same 0.25-1.0 part of the ramp, labelled in D
    sub = cmap.from_list("dims", cmap(np.linspace(0.25, 1.0, 256)))
    return color, ScalarMappable(norm=norm, cmap=sub)


# ---------------------------------------------------------------------------
# Error figures (standard format)
# ---------------------------------------------------------------------------

def plot_final_error(runs, dims):
    x = np.array(dims)
    fig, axes = plt.subplots(1, 2, figsize=style.figsize(1.0, aspect=0.42))
    for ax, (key, ylabel) in zip(axes, METRICS.items()):
        curves = []
        for m in METHODS:
            values = per_seed(runs, m, dims, key)
            _band(ax, x, values, m)
            curves.append(plots.Curve(x=x, y=values.mean(axis=1), method=m, label=METHOD_LABELS[m]))
        plots.plot_sweep(ax, curves, xlabel="dimension $D$", ylabel=ylabel)
    axes[1].get_legend().remove()  # one legend is enough
    return fig


def plot_histories(runs, dims):
    color, mappable = _dimension_colors(dims)

    fig, axes = plt.subplots(
        2, 2, figsize=style.figsize(1.0, aspect=0.75), sharex=True, sharey="row"
    )
    for col, m in enumerate(METHODS):
        for row, (key, ylabel) in enumerate(METRICS.items()):
            ax = axes[row, col]
            for D in dims:
                seed_runs = runs[(m, D)]
                mean_err = np.mean([r[f"{key}_hist"] for r in seed_runs], axis=0)
                ax.plot(seed_runs[0]["epochs"], mean_err, color=color(D), linewidth=0.8)
            ax.set_yscale("log")
            if col == 0:
                ax.set_ylabel(ylabel)
            if row == 1:
                ax.set_xlabel("epoch")
        plots.add_panel_label(axes[0, col], METHOD_LABELS[m])

    # 31 dimensions: a colorbar instead of a legend
    fig.colorbar(mappable, ax=axes, location="right", label="dimension $D$", shrink=0.8)
    return fig


# ---------------------------------------------------------------------------
# Time figures
# ---------------------------------------------------------------------------

def plot_training_time(runs, dims):
    x = np.array(dims)
    fig, ax = plt.subplots(figsize=style.figsize(0.6))
    curves = []
    for m in METHODS:
        values = per_seed(runs, m, dims, "train_seconds")
        curves.append(plots.Curve(x=x, y=np.median(values, axis=1), method=m, label=METHOD_LABELS[m]))
    plots.plot_sweep(ax, curves, xlabel="dimension $D$", ylabel="training time [s]")
    return fig


def report_slow_runs(runs, dims):
    """Print runs much slower than the median of their (method, D): stalls, not training."""
    for m in METHODS:
        for D in dims:
            t = np.array([r["train_seconds"] for r in runs[(m, D)]])
            for r in runs[(m, D)]:
                if r["train_seconds"] > SLOW_FACTOR * np.median(t):
                    print(f"WARNING {m}_D{D}_seed{r['seed']}: {r['train_seconds']:.0f} s "
                          f"vs median {np.median(t):.0f} s (left out by using the median)")


def plot_error_vs_time(runs, dims):
    """One point per D: final error (mean over seeds) against training time (median over seeds).

    Points of one method are joined in order of D. The lowest and highest D are labelled
    in the L2 panel only (Ritz to the left, PINN to the right), since Ritz times are
    nearly the same for every D and its labels would collide.
    """
    fig, axes = plt.subplots(1, 2, figsize=style.figsize(1.0, aspect=0.42))
    for ax, (key, ylabel) in zip(axes, METRICS.items()):
        curves = []
        for m in METHODS:
            t = np.median(per_seed(runs, m, dims, "train_seconds"), axis=1)
            err = per_seed(runs, m, dims, key).mean(axis=1)
            curves.append(plots.Curve(x=t, y=err, method=m, label=METHOD_LABELS[m]))
            if key != "L2":
                continue
            left = m == "ritz"
            for i in (0, len(dims) - 1):
                ax.annotate(f"$D={dims[i]}$", (t[i], err[i]), textcoords="offset points",
                            xytext=(-5, 0) if left else (5, 0), ha="right" if left else "left",
                            va="center", fontsize=7, color=style.INK_SECONDARY)
        plots.plot_sweep(ax, curves, xlabel="training time [s]", ylabel=ylabel, logx=True)
        # Room left of the Ritz cluster for its labels
        ax.set_xlim(left=min(c.x.min() for c in curves) / 3)
    axes[1].get_legend().remove()  # one legend is enough
    return fig


# ---------------------------------------------------------------------------

def main():
    style.apply_style()
    plt.rcParams["lines.markersize"] = 3.5
    study = latest_study(STUDY)
    print(f"Study: {study.name}")
    runs, dims = load_runs(study)
    n_seeds = len(runs[(METHODS[0], dims[0])])
    print(f"D = {dims} ({len(dims)} dimensions x {len(METHODS)} methods x {n_seeds} seeds)")

    for m in METHODS:
        for D in (dims[0], dims[len(dims) // 2], dims[-1]):
            L2 = np.array([r["L2"] for r in runs[(m, D)]])
            t = np.array([r["train_seconds"] for r in runs[(m, D)]])
            print(f"{METHOD_LABELS[m]:>9}  D={D:<4} L2 {L2.mean():.3e}   time (median) {np.median(t):7.1f} s")
    report_slow_runs(runs, dims)

    out = PATHS.figures / STUDY
    out.mkdir(parents=True, exist_ok=True)
    for name, fig in (
        ("final_error", plot_final_error(runs, dims)),
        ("histories", plot_histories(runs, dims)),
        ("training_time", plot_training_time(runs, dims)),
        ("error_vs_time", plot_error_vs_time(runs, dims)),
    ):
        path = style.save(fig, f"{STUDY}/{name}", final=False)
        print(f"Saved {path}")


if __name__ == "__main__":
    main()

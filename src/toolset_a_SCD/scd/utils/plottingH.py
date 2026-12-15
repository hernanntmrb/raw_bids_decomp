"""Matplotlib functions for plotting decomposition outputs"""

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.lines import Line2D

from scd.config.structures import set_random_seed

plt.rcParams["pdf.fonttype"] = 42
set_random_seed(seed=42)


def plot_sources(
    sources: torch.Tensor,
    timestamps: list[torch.Tensor] | None = None,
    exponents: torch.Tensor | None = None,
    fitness: torch.Tensor | None = None,
) -> None:
    """Sources of shape [time, sources]"""

    # Check sources dimensions
    if len(sources.shape) == 1:
        sources = sources.unsqueeze(1)
    elif len(sources.shape) > 2:
        raise ValueError(
            "sources must be shape [time, source] or [time] for a single source"
        )
    assert sources.shape[0] > sources.shape[1], (
        "time must be longer than source in sources input, is it transposed?"
    )

    # Convert inputs to something plt can understand
    source_values = sources.detach().cpu().numpy()
    timestamp_values = (
        [timestamp.detach().cpu().numpy() for timestamp in timestamps]
        if timestamps is not None
        else None
    )
    exponent_values = (
        exponents.detach().cpu().numpy() if exponents is not None else None
    )
    fitness_values = fitness.detach().cpu().numpy() if fitness is not None else None

    # Build out the plt axis objects
    num_rows = (source_values.shape[1] // 2) + (
        1 if source_values.shape[1] % 2 != 0 else 0
    )
    _, ax_mat = plt.subplots(
        num_rows, 1 if (source_values.shape[1] == 1) else 2, figsize=(40, 20)
    )
    ax_mat = ax_mat.flatten() if source_values.shape[1] != 1 else [ax_mat]

    # Add data to plots source by source
    for source_idx in range(source_values.shape[1]):
        # Plot the source
        ax_mat[source_idx].plot(source_values[:, source_idx])

        # If silhouettes and timestamps entered then highlight "best" timestamps
        if fitness_values is not None:
            colour = "or" if source_idx == np.argmax(fitness_values) else "ok"
        else:
            colour = "ok"

        # If timestamps entered then can mark these on the sources
        if timestamp_values is not None:
            ax_mat[source_idx].plot(
                timestamp_values[source_idx],
                source_values[timestamp_values[source_idx], source_idx],
                colour,
            )

        # Finally add additional text if exponents and/or fitness entered
        exp, sil = "", ""
        if exponent_values is not None:
            exp = "Exponent: " + str(np.round(exponent_values[source_idx], 2))
        if fitness_values is not None:
            sil = "Fitness: " + str(np.round(fitness_values[source_idx], 2))
        ax_mat[source_idx].set_title(exp + " " + sil, fontsize=22)

    plt.show()


def plot_accepted_source(source: torch.Tensor, best_timestamps: torch.Tensor) -> None:
    plt.figure(figsize=(40, 20))
    source_values = source.cpu().detach().numpy()
    timestamp_values = best_timestamps.cpu().detach().numpy()
    plt.plot(source_values, linewidth=2)
    plt.plot(timestamp_values, source_values[timestamp_values], "ro", markersize=20)
    plt.show()


# ─────────────────────────────────────────────────────────────────────────────
# Duplicate check figure (follow-up tool, see timestamping.duplicate_metrics)
# ─────────────────────────────────────────────────────────────────────────────
DUP_PLOT_SAVE = True  # <<< AJUSTAR  save one PNG per judged repeat
DUP_PLOT_SHOW = False  # <<< AJUSTAR  also open the figure (blocks the run until closed)
DUP_PLOT_DIR = "dup_plots"  # <<< AJUSTAR  folder for the PNGs (relative to the working dir)


def plot_duplicate_check(
    metrics: dict,
    fs: float,
    iteration: int,
    parent_idx: int,
    is_standard: bool,
    failed: list[str],
) -> None:
    """
    Plot t_ref (top) and the repeat t_k shifted by the estimated lag (bottom),
    so both trains sit one above the other, with the block limits, the RoA of
    each block and the metrics that decided the verdict.
    """

    if not (DUP_PLOT_SAVE or DUP_PLOT_SHOW):
        return

    t_ref = metrics["ts_ref"] / fs
    t_new = metrics["ts_new_aligned"] / fs
    hit_ref, hit_new = metrics["hit_ref"], metrics["hit_new"]
    edges = metrics["block_edges"] / fs

    fig, ax = plt.subplots(figsize=(12, 3.6))

    # Top row: t_ref. Bottom row: t_k aligned. Red = no partner in the other train
    lw = 1.5 if t_ref.size < 150 else 0.6  # thinner lines when there are many spikes
    ax.vlines(t_ref[hit_ref], 0.85, 1.15, color="0.35", lw=lw)
    ax.vlines(t_ref[~hit_ref], 0.85, 1.15, color="tab:red", lw=lw)
    ax.vlines(t_new[hit_new], -0.15, 0.15, color="tab:green", lw=lw)
    ax.vlines(t_new[~hit_new], -0.15, 0.15, color="tab:red", lw=lw)

    # Block limits and RoA of each block on top
    for edge in edges[1:-1]:
        ax.axvline(edge, color="0.7", ls="--", lw=0.8)
    for k, roa in enumerate(metrics["block_roas"]):
        label = "-" if np.isnan(roa) else f"{roa:.0f} %"
        ax.text((edges[k] + edges[k + 1]) / 2, 1.38, label, ha="center", fontsize=9)

    ax.set_yticks([0, 1])
    ax.set_yticklabels(["t_k (aligned)", "t_ref"])
    ax.set_ylim(-0.4, 1.6)
    ax.set_xlim(edges[0], edges[-1])
    ax.set_xlabel("time (s)   |   number on top of each block = block RoA")
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.legend(
        handles=[
            Line2D([], [], color="0.35", lw=2, label="t_ref with partner"),
            Line2D([], [], color="tab:green", lw=2, label="t_k coincides (TP)"),
            Line2D([], [], color="tab:red", lw=2, label="no partner (FP in t_k, FN in t_ref)"),
        ],
        loc="upper right",
        bbox_to_anchor=(1, -0.25),
        ncol=3,
        frameon=False,
        fontsize=8,
    )

    verdict = "STANDARD duplicate" if is_standard else f"INVALID duplicate ({', '.join(failed)})"
    ax.set_title(
        f"iteration {iteration}: repeat of unit {parent_idx} -> {verdict}\n"
        f"TP={metrics['tp']}  FP={metrics['fp']}  FN={metrics['fn']}  TN={metrics['tn']}  |  "
        f"specificity={metrics['specificity']:.3f}  precision={metrics['precision']:.2f}  "
        f"sensitivity={metrics['sensitivity']:.2f}  |  lag={metrics['lag_ms']:+.2f} ms  |  "
        f"worst block RoA={metrics['min_block_roa']:.0f} %",
        fontsize=9,
        loc="left",
    )
    fig.tight_layout()

    if DUP_PLOT_SAVE:
        out_dir = Path(DUP_PLOT_DIR)
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(
            out_dir / f"dup_iter{iteration:03d}_unit{parent_idx}.png",
            dpi=150,
            bbox_inches="tight",
        )
    if DUP_PLOT_SHOW:
        plt.show()
    plt.close(fig)

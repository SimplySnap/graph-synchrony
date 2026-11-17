"""
Phase diagnostics and plots for simulated patch networks.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from synchrony.dynamics import equilibrium

IMG_DIR = Path(__file__).resolve().parents[1] / "imgs"


def cycle_phase(state, p):
    """
    Computes a geometric community-phase for each patch.

    Args:
        state (np.ndarray): The states of shape (..., n_patches, 2).
        p (dict): The local parameters.

    Returns:
        np.ndarray: The angle of (R, P) around the equilibrium, in radians.

    Structure:
        Takes atan2 of the predator and resource offsets from equilibrium.
        This is one phase per community, not per species. It is an angle, not
        the asymptotic phase, so it advances unevenly along the cycle.
    """
    R_star, P_star = equilibrium(p)
    return np.arctan2(state[..., 1] - P_star, state[..., 0] - R_star)


def phase_difference(phase, i, j):
    """
    Computes the wrapped phase difference between two patches.

    Args:
        phase (np.ndarray): The phases of shape (n_times, n_patches).
        i (int): The index of the reference patch.
        j (int): The index of the compared patch.

    Returns:
        np.ndarray: The difference phase_j - phase_i, wrapped to (-pi, pi].

    Structure:
        Subtracts the phases and wraps the result through the complex unit circle.
    """
    return np.angle(np.exp(1j * (phase[:, j] - phase[:, i])))


def plot_timeseries(t, x, dphi, title, filename, t_settle=None):
    """
    Plots abundances in every patch and one phase difference, then saves the figure.

    Args:
        t (np.ndarray): The times of shape (n_times,).
        x (np.ndarray): The states of shape (n_times, n_patches, 2).
        dphi (np.ndarray): The phase difference of shape (n_times,).
        title (str): The figure title.
        filename (str): The output file name inside imgs/.
        t_settle (float, optional): The time migration switches on. If given,
            it is marked with a dashed line on every panel.

    Returns:
        Path: The path of the saved figure.

    Structure:
        Draws R, P and the phase difference on three stacked panels with a
        shared time axis, marks t_settle, then writes the figure to imgs/.
    """
    fig, axes = plt.subplots(3, 1, figsize=(8, 7), sharex=True)
    for i in range(x.shape[1]):
        axes[0].plot(t, x[:, i, 0], label=f"patch {i}")
        axes[1].plot(t, x[:, i, 1], label=f"patch {i}")
    axes[2].plot(t, dphi, "k")
    if t_settle is not None:
        for ax in axes:
            ax.axvline(t_settle, color="gray", ls="--", lw=1)
    axes[0].set_ylabel("R")
    axes[1].set_ylabel("P")
    axes[2].set_ylabel("phase difference")
    axes[2].set_xlabel("time")
    axes[0].legend()
    axes[0].set_title(title)
    fig.tight_layout()

    IMG_DIR.mkdir(exist_ok=True)
    out = IMG_DIR / filename
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out

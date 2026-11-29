"""
Plots and animations for saved XY runs.

The helpers take plain arrays (CSR graph, phases, positions). Therefore they
work on any saved ensemble graph and on small custom graphs alike.
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation
from matplotlib.collections import LineCollection

from synchrony.graphs import default_layout, from_csr

IMG_DIR = Path(__file__).resolve().parents[1] / "imgs"


def plot_order_parameter(runs, labels=None, threshold=0.8, filename=None, ax=None):
    """
    Plots r_hat(t) for one or more runs.

    Args:
        runs (list): Dicts with arrays "t" and "r_hat", such as loaded run files.
        labels (list, optional): One legend label per run.
        threshold (float, optional): A synchrony threshold to mark with a
            dashed line. None draws no line.
        filename (str, optional): If given, the figure is saved under imgs/.
        ax (matplotlib.axes.Axes, optional): The axes to draw on. A new figure
            is made if omitted.

    Returns:
        tuple: The figure and the axes.

    Structure:
        Draws one line per run, marks the threshold, fixes the y-range to
        [0, 1], and saves the figure if a file name is given.
    """
    fig, ax = plt.subplots(figsize=(8, 4)) if ax is None else (ax.figure, ax)
    for i, run in enumerate(runs):
        ax.plot(run["t"], run["r_hat"], lw=1, label=None if labels is None else labels[i])
    if threshold is not None:
        ax.axhline(threshold, color="gray", ls="--", lw=1)
    ax.set(xlabel="time", ylabel=r"$\hat{r}(t)$", ylim=(0, 1.02))
    if labels is not None:
        ax.legend()
    if filename is not None:
        IMG_DIR.mkdir(exist_ok=True)
        fig.savefig(IMG_DIR / filename, dpi=150)
    return fig, ax


def animate_phases(indptr, indices, phi_snapshots, pos=None, t_snaps=None, cmap="twilight",
                   interval=100, node_size=None, filename=None):
    """
    Animates node phases on a graph with a cyclic colormap.

    Args:
        indptr (np.ndarray): The CSR row pointers of shape (n + 1,).
        indices (np.ndarray): The CSR column indices.
        phi_snapshots (np.ndarray): The phases of shape (n_frames, n), or (n,)
            for a single frame.
        pos (np.ndarray, optional): Node positions of shape (n, 2). A seeded
            spring layout is used if omitted.
        t_snaps (np.ndarray, optional): The time of each frame, shown in the title.
        cmap (str): A cyclic colormap, such as "twilight" or "hsv".
        interval (int): The delay between frames in milliseconds.
        node_size (float, optional): The marker area. It scales with 1/n if omitted.
        filename (str, optional): If given, the animation is saved under imgs/.
            A .gif works everywhere through Pillow; .mp4 needs ffmpeg.

    Returns:
        FuncAnimation: The animation. Keep a reference to it while it plays.

    Structure:
        Draws the edges once as a LineCollection and the nodes as a scatter
        coloured on a fixed [0, 2 pi) scale, so equal phases share a colour in
        every frame. Each frame then updates only the node colours and title.
    """
    phi = np.atleast_2d(np.mod(np.asarray(phi_snapshots, dtype=float), 2 * np.pi))
    indices = np.asarray(indices)
    n = len(indptr) - 1
    if pos is None:
        pos = default_layout(from_csr(indptr, indices))
    pos = np.asarray(pos, dtype=float)
    rows = np.repeat(np.arange(n), np.diff(indptr))
    upper = rows < indices #draw each undirected edge once

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.add_collection(LineCollection(np.stack([pos[rows[upper]], pos[indices[upper]]], axis=1),
                                     colors="lightgray", linewidths=0.5, zorder=1))
    size = node_size if node_size is not None else float(np.clip(3000 / n, 4, 200))
    sc = ax.scatter(pos[:, 0], pos[:, 1], c=phi[0], cmap=cmap, vmin=0, vmax=2 * np.pi,
                    s=size, zorder=2)
    cbar = fig.colorbar(sc, ax=ax, ticks=[0, np.pi, 2 * np.pi], shrink=0.8)
    cbar.ax.set_yticklabels(["0", r"$\pi$", r"$2\pi$"])
    cbar.set_label(r"phase $\phi_i$")
    ax.set_aspect("equal")
    ax.axis("off")
    title = ax.set_title("")

    def update(frame):
        """
        Redraws the node colours and title for one frame.

        Args:
            frame (int): The frame index.

        Returns:
            tuple: The updated artists.

        Structure:
            Sets the scatter colours to the frame's phases and writes the time.
        """
        sc.set_array(phi[frame])
        title.set_text(f"t = {t_snaps[frame]:.1f}" if t_snaps is not None else f"frame {frame}")
        return sc, title

    update(0)
    anim = FuncAnimation(fig, update, frames=len(phi), interval=interval, blit=False)
    if filename is not None:
        IMG_DIR.mkdir(exist_ok=True)
        anim.save(IMG_DIR / filename)
    return anim

from pathlib import Path

import numpy as np

from plot_style import load_matplotlib, panel_figsize, save_figure


def plot_driving_pulse(times: np.ndarray, pulse: np.ndarray, envelope: np.ndarray, output_path: Path) -> None:
    _, plt, _ = load_matplotlib()
    fig, ax = plt.subplots(figsize=panel_figsize(), layout="constrained")
    ax.plot(times, pulse, label="Field")
    ax.plot(times, envelope, label="Envelope")
    ax.set_xlabel("Time (a.u.)")
    ax.set_ylabel("Field (a.u.)")
    ax.legend()
    save_figure(fig, output_path)


__all__ = ["plot_driving_pulse"]

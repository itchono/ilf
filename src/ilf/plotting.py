"""Headless-safe plotting helpers and standard ILF figure sizes.

All plotting helpers return the created Matplotlib figure. When ``save_path``
is provided the figure is saved immediately (300 dpi, tight bounding box) and
closed unless ``show=True``; no helper calls blocking ``plt.show()`` by
default. Helpers accept SI inputs (seconds, metres, metres per second) and
display conventional units (hours, kilometres, degrees).
"""

import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.colors import Normalize
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from .nondim import LU
from .trajectory import Trajectory

if TYPE_CHECKING:
    from .sequence import ImpulseSequence

FIG_SMALL = (3.5, 2.5)
FIG_LARGE = (7.0, 5.0)
DEFAULT_PLOT_PERCENTILES = (0.5, 99.5)

_STYLE_PATH = Path(__file__).with_name("plotstyle.mplstyle")


@dataclass(frozen=True)
class RobustLimits:
    """Robust axis limits derived from finite-value percentiles.

    Attributes
    ----------
    lower, upper : float
        Padded view limits suitable for a Matplotlib axis.
    lower_pct, upper_pct : float
        Percentiles used to derive the raw limits.
    n_finite : int
        Number of finite (and positive, when ``log=True``) values used.
    n_clipped_low, n_clipped_high : int
        Finite values outside ``[lower, upper]``.
    log : bool
        Whether limits were computed in log space.
    used_fallback : bool
        True when no usable finite data existed and fallback limits were
        returned.
    """

    lower: float
    upper: float
    lower_pct: float
    upper_pct: float
    n_finite: int
    n_clipped_low: int
    n_clipped_high: int
    log: bool = False
    used_fallback: bool = False

    @property
    def n_clipped(self) -> int:
        """Total number of finite values outside the robust limits."""
        return int(self.n_clipped_low + self.n_clipped_high)

    def annotation(self, axis: str = "") -> str:
        """Return a compact note describing the limits and clipped counts."""
        prefix = f"{axis} " if axis else ""
        if self.n_finite == 0:
            reason = (
                "no positive finite data" if self.log else "no finite data"
            )
            text = f"{prefix}{reason}"
        else:
            text = f"{prefix}p{self.lower_pct:g}-p{self.upper_pct:g}"
            if self.n_clipped:
                text += (
                    f" (clipped {self.n_clipped_low} low, "
                    f"{self.n_clipped_high} high)"
                )
        if self.used_fallback:
            text += " (fallback limits)"
        return text


def validate_percentiles(
    percentiles: Sequence[float],
) -> tuple[float, float]:
    """Validate and return a ``(lower_pct, upper_pct)`` pair."""
    try:
        lower, upper = (float(value) for value in percentiles)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            "plot percentiles must be a pair of numbers (lower, upper)"
        ) from exc
    if not (math.isfinite(lower) and math.isfinite(upper)):
        raise ValueError("plot percentiles must be finite")
    if not (0.0 <= lower < upper <= 100.0):
        raise ValueError(
            "plot percentiles must satisfy 0 <= lower < upper <= 100"
        )
    return lower, upper


def parse_percentiles(text: str) -> tuple[float, float]:
    """Parse a ``"lower,upper"`` plot-percentile CLI string."""
    tokens = [
        token for token in str(text).replace(" ", ",").split(",") if token
    ]
    if len(tokens) != 2:
        raise ValueError(
            "plot percentiles must be given as 'lower,upper', e.g. '0.5,99.5'"
        )
    try:
        values = (float(tokens[0]), float(tokens[1]))
    except ValueError as exc:
        raise ValueError(f"invalid plot percentiles: {text!r}") from exc
    return validate_percentiles(values)


def robust_limits(
    values: Any,
    *,
    lower_pct: float = DEFAULT_PLOT_PERCENTILES[0],
    upper_pct: float = DEFAULT_PLOT_PERCENTILES[1],
    pad: float = 0.05,
    log: bool = False,
    include_zero: bool = False,
    fallback: tuple[float, float] | None = None,
) -> RobustLimits:
    """
    Compute padded percentile-based axis limits robust to outliers.

    Parameters
    ----------
    values : array-like
        Data values; non-finite entries are ignored.
    lower_pct, upper_pct : float, optional
        Percentiles used for the raw lower/upper bounds. Must satisfy
        ``0 <= lower_pct < upper_pct <= 100``. Defaults are 0.5 and 99.5.
    pad : float, optional
        Fraction of the percentile span added on each side. In log mode the
        padding is applied in log space (multiplicative on the data).
    log : bool, optional
        Compute percentiles in log space so limits are positive; non-positive
        values are ignored for quantiles and counted as clipped below.
    include_zero : bool, optional
        If True, expand the returned linear range to include zero. Cannot be
        combined with ``log=True``.
    fallback : tuple of float, optional
        Limits used when no usable finite values exist. Defaults to
        ``(0.0, 1.0)`` for linear data and ``(1e-3, 1.0)`` for log data.

    Returns
    -------
    RobustLimits
        Limits and clipped-count metadata.
    """
    lower_pct, upper_pct = validate_percentiles((lower_pct, upper_pct))
    if not math.isfinite(pad) or pad < 0.0:
        raise ValueError("pad must be finite and >= 0")
    if log and include_zero:
        raise ValueError("include_zero is incompatible with log limits")
    if fallback is None:
        fallback = (1e-3, 1.0) if log else (0.0, 1.0)
    fb_lo, fb_hi = float(fallback[0]), float(fallback[1])
    if not (
        math.isfinite(fb_lo)
        and math.isfinite(fb_hi)
        and fb_hi > fb_lo
        and (not log or fb_lo > 0.0)
    ):
        raise ValueError("fallback limits must be finite with upper > lower")

    raw = np.asarray(values, dtype=float).reshape(-1)
    finite = raw[np.isfinite(raw)]
    usable = finite[finite > 0.0] if log else finite
    if usable.size == 0:
        return RobustLimits(
            lower=fb_lo,
            upper=fb_hi,
            lower_pct=lower_pct,
            upper_pct=upper_pct,
            n_finite=0,
            n_clipped_low=0,
            n_clipped_high=0,
            log=log,
            used_fallback=True,
        )

    if log:
        log_values = np.log(usable)
        q_lo, q_hi = np.percentile(log_values, [lower_pct, upper_pct])
        span = float(q_hi - q_lo)
        if span > 0.0:
            lower = float(np.exp(q_lo - pad * span))
            upper = float(np.exp(q_hi + pad * span))
        else:
            half = max(pad, 0.05)
            lower = float(np.exp(q_lo - half))
            upper = float(np.exp(q_hi + half))
    else:
        q_lo, q_hi = np.percentile(usable, [lower_pct, upper_pct])
        span = float(q_hi - q_lo)
        if span > 0.0:
            lower = float(q_lo - pad * span)
            upper = float(q_hi + pad * span)
        else:
            half = max(abs(float(q_hi)) * 0.05, 1e-9)
            lower = float(q_lo - half)
            upper = float(q_hi + half)
        if include_zero:
            lower = min(lower, 0.0)
            upper = max(upper, 0.0)

    if not (
        math.isfinite(lower)
        and math.isfinite(upper)
        and upper > lower
        and (not log or lower > 0.0)
    ):
        return RobustLimits(
            lower=fb_lo,
            upper=fb_hi,
            lower_pct=lower_pct,
            upper_pct=upper_pct,
            n_finite=int(usable.size),
            n_clipped_low=0,
            n_clipped_high=0,
            log=log,
            used_fallback=True,
        )

    return RobustLimits(
        lower=lower,
        upper=upper,
        lower_pct=lower_pct,
        upper_pct=upper_pct,
        n_finite=int(usable.size),
        n_clipped_low=int(np.sum(finite < lower)),
        n_clipped_high=int(np.sum(finite > upper)),
        log=log,
        used_fallback=False,
    )


def apply_style() -> None:
    """Apply the bundled ILF publication style if it is available."""
    if _STYLE_PATH.exists():
        plt.style.use(str(_STYLE_PATH))
        return
    try:
        plt.style.use("ilf.plotstyle")
    except OSError:
        pass


def finish_figure(
    fig: Any,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Any:
    """
    Save and/or show a figure headlessly.

    Parameters
    ----------
    fig : matplotlib.figure.Figure
        Figure to finish.
    save_path : str or Path, optional
        If given, save the figure immediately with ``dpi=300`` and
        ``bbox_inches="tight"``, creating parent directories as needed.
    show : bool, optional
        Call ``plt.show()`` only when True (default False). When False the
        figure is closed after saving.

    Returns
    -------
    matplotlib.figure.Figure
        The same figure.
    """
    if save_path is not None:
        path = Path(save_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=300, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)
    return fig


def _maybe_finish(
    fig: Any,
    save_path: str | Path | None,
    show: bool,
) -> Any:
    """Finish a figure only when saving or showing was requested."""
    if save_path is not None or show:
        finish_figure(fig, save_path=save_path, show=show)
    return fig


def _coerce_trajectory(
    data: Trajectory | np.ndarray,
    times: Any = None,
    state_type: str | None = None,
    *,
    name: str = "trajectory",
) -> Trajectory:
    """Coerce a Trajectory or raw states+times into a Trajectory."""
    if isinstance(data, Trajectory):
        if times is not None:
            raise ValueError(
                f"{name}: pass either a Trajectory or raw states with times, not both."
            )
        return data
    if times is None:
        raise ValueError(f"{name}: times are required when passing raw states.")
    return Trajectory(
        times=times,
        states=data,
        state_type=state_type if state_type is not None else "kep",
    )


_ANGLE_KEYS = {
    "kep": ("raan", "argp", "nu"),
    "mee": ("L",),
}


def _wrap_display_angles(values: Any) -> np.ndarray:
    """Wrap angles in radians to ``[0, 2*pi)`` for display only."""
    wrapped = np.mod(np.asarray(values, dtype=float), 2.0 * np.pi)
    return np.where(wrapped >= 2.0 * np.pi, 0.0, wrapped)


def _element_specs(display: str) -> list[tuple[str, str, float]]:
    """Return (key, label, scale) specs for an element grid display."""
    if display == "kep":
        deg = 180.0 / np.pi
        return [
            ("a", "a (km)", 1e-3),
            ("e", "e", 1.0),
            ("i", "i (deg)", deg),
            ("raan", r"$\Omega$ (deg, [0, 360))", deg),
            ("argp", r"$\omega$ (deg, [0, 360))", deg),
            ("nu", r"$\nu$ (deg, [0, 360))", deg),
        ]
    return [
        ("a", "a (km)", 1e-3),
        ("f", "f", 1.0),
        ("g", "g", 1.0),
        ("h", "h", 1.0),
        ("k", "k", 1.0),
        ("L", r"$L$ (deg, [0, 360))", 180.0 / np.pi),
    ]


def plot_elements(
    trajectory: Trajectory | np.ndarray,
    times: Any = None,
    *,
    state_type: str | None = None,
    target: Trajectory | np.ndarray | None = None,
    target_times: Any = None,
    target_state_type: str | None = None,
    title: str | None = None,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Any:
    """
    Plot a 2x3 orbital-element grid (``FIG_LARGE``).

    Parameters
    ----------
    trajectory : Trajectory or array-like
        Chaser trajectory or raw state array of shape ``(N, 6)``.
    times : array-like, optional
        Sample times in seconds when ``trajectory`` is a raw state array.
    state_type : {"cartesian", "kep", "mee"}, optional
        State type for raw ``trajectory`` input. For a ``Trajectory`` object
        this selects the element display (``"kep"`` or ``"mee"``); otherwise
        the trajectory's own element type is used when available, falling
        back to Keplerian.
    target : Trajectory or array-like, optional
        Optional target history overlaid as dashed curves.
    target_times : array-like, optional
        Target times in seconds when ``target`` is a raw state array.
    target_state_type : str, optional
        State type for raw ``target`` input; defaults to the display type.
    title : str, optional
        Figure title.
    save_path : str or Path, optional
        Save path for the PDF (or other Matplotlib format).
    show : bool, optional
        Show interactively when True. Default is False.

    Returns
    -------
    matplotlib.figure.Figure
        Figure containing six element axes.

    Notes
    -----
    Angular elements (Keplerian ``raan``, ``argp``, ``nu``; MEE ``L``) are
    wrapped to ``[0, 2*pi)`` (displayed in degrees as ``[0, 360)``) for both
    chaser and target so mixed converter conventions stay aligned. Only the
    plotted display values are transformed; trajectory data are unchanged.
    """
    apply_style()
    traj = _coerce_trajectory(trajectory, times, state_type, name="trajectory")
    if state_type in ("kep", "mee"):
        display = state_type
    elif traj.state_type in ("kep", "mee"):
        display = traj.state_type
    else:
        display = "kep"

    history = traj.element_history(display)
    specs = _element_specs(display)
    angle_keys = _ANGLE_KEYS[display]
    for key in angle_keys:
        history[key] = _wrap_display_angles(history[key])

    target_history = None
    if target is not None:
        target_traj = _coerce_trajectory(
            target,
            target_times,
            target_state_type
            if target_state_type is not None
            else display,
            name="target",
        )
        target_history = target_traj.element_history(display)
        for key in angle_keys:
            target_history[key] = _wrap_display_angles(target_history[key])

    fig, axes = plt.subplots(2, 3, figsize=FIG_LARGE, sharex=True)
    axes_flat = axes.ravel()
    time_h = history["t"] / 3600.0

    for index, (key, label, scale) in enumerate(specs):
        ax = axes_flat[index]
        ax.plot(time_h, history[key] * scale, color="black", label="Chaser")
        if target_history is not None:
            ax.plot(
                target_history["t"] / 3600.0,
                target_history[key] * scale,
                color="tab:red",
                linestyle="--",
                label="Target",
            )
        ax.set_ylabel(label)
        if index == 0 and target_history is not None:
            ax.legend(fontsize=8)
        if index >= 3:
            ax.set_xlabel("Time (h)")

    if title is not None:
        fig.suptitle(title)
    return _maybe_finish(fig, save_path, show)


def plot_clf(
    clf_values: Any,
    times: Any = None,
    *,
    conv_tol: float | None = None,
    title: str | None = None,
    ax: Any = None,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Any:
    """
    Plot CLF history on a semilog axis (``FIG_SMALL``).

    Parameters
    ----------
    clf_values : array-like, shape (n,)
        CLF values (initial value plus post-impulse values).
    times : array-like, shape (n,), optional
        Corresponding times in seconds; if omitted the x-axis is step index.
    conv_tol : float, optional
        If given, draw a horizontal tolerance reference line.
    title : str, optional
        Axes title.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on; a new figure is created when omitted.
    save_path : str or Path, optional
        Save path.
    show : bool, optional
        Show interactively when True. Default is False.

    Returns
    -------
    matplotlib.figure.Figure
        Figure containing the CLF curve.
    """
    apply_style()
    clf = np.asarray(clf_values, dtype=float)
    if clf.ndim != 1 or clf.size == 0:
        raise ValueError("clf_values must be a non-empty 1D array.")
    if not np.all(np.isfinite(clf)):
        raise ValueError("clf_values must be finite.")

    if times is not None:
        time_arr = np.asarray(times, dtype=float)
        if time_arr.shape != clf.shape:
            raise ValueError("times must have the same shape as clf_values.")
        if not np.all(np.isfinite(time_arr)):
            raise ValueError("times must be finite.")
        x = time_arr / 3600.0
        x_label = "Time (h)"
    else:
        x = np.arange(clf.size)
        x_label = "Step"

    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=FIG_SMALL)
    else:
        fig = ax.figure

    ax.semilogy(
        x,
        np.maximum(clf, 1e-12),
        color="black",
        marker="o",
        markersize=3,
        label="CLF",
    )
    if conv_tol is not None:
        ax.axhline(
            float(conv_tol),
            color="tab:red",
            linestyle=":",
            linewidth=0.9,
            label="Tolerance",
        )
        ax.legend(fontsize=8)
    ax.set_xlabel(x_label)
    ax.set_ylabel("CLF")
    if title is not None:
        ax.set_title(title)
    return _maybe_finish(fig, save_path, show)


def plot_impulse_stem(
    sequence_or_times: Any,
    impulse_dvs: Any = None,
    *,
    time_unit: str = "h",
    title: str | None = None,
    ax: Any = None,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Any:
    """
    Plot impulse magnitudes as a ball-and-stick/stem plot (``FIG_SMALL``).

    Parameters
    ----------
    sequence_or_times : ImpulseSequence or array-like
        An ``ImpulseSequence`` (times in s, delta-v in m/s), or an array of
        impulse times in seconds.
    impulse_dvs : array-like, optional
        Impulse magnitudes in m/s (or vectors of shape ``(n, 3)``) when
        ``sequence_or_times`` is a time array.
    time_unit : {"h", "s"}, optional
        Display unit for the x-axis. Default is ``"h"``.
    title : str, optional
        Axes title.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.
    save_path : str or Path, optional
        Save path.
    show : bool, optional
        Show interactively when True. Default is False.

    Returns
    -------
    matplotlib.figure.Figure
        Figure containing the impulse stem plot (empty axes for no impulses).
    """
    apply_style()
    if hasattr(sequence_or_times, "impulse_times") and hasattr(
        sequence_or_times, "impulse_vals"
    ):
        if impulse_dvs is not None:
            raise ValueError(
                "Pass either an ImpulseSequence or times plus impulse_dvs."
            )
        times_s = np.asarray(sequence_or_times.impulse_times, dtype=float)
        vals = np.asarray(sequence_or_times.impulse_vals, dtype=float)
        if vals.ndim != 2 or vals.shape[1] != 3:
            raise ValueError("impulse_vals must have shape (n, 3).")
        dvs = np.linalg.norm(vals, axis=1) if vals.size else np.zeros((0,))
    else:
        if impulse_dvs is None:
            raise ValueError("impulse_dvs is required when passing impulse times.")
        times_s = np.asarray(sequence_or_times, dtype=float)
        dvs = np.asarray(impulse_dvs, dtype=float)
        if dvs.ndim == 2:
            if dvs.shape[1] != 3:
                raise ValueError("impulse_dvs must have shape (n,) or (n, 3).")
            dvs = np.linalg.norm(dvs, axis=1)
        if times_s.ndim != 1 or dvs.ndim != 1 or times_s.shape != dvs.shape:
            raise ValueError("impulse times and dvs must be matching 1D arrays.")
    if not np.all(np.isfinite(times_s)) or not np.all(np.isfinite(dvs)):
        raise ValueError("impulse times and dvs must be finite.")

    if time_unit == "h":
        times_plot = times_s / 3600.0
        x_label = "Time (h)"
    elif time_unit == "s":
        times_plot = times_s
        x_label = "Time (s)"
    else:
        raise ValueError("time_unit must be 'h' or 's'.")

    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=FIG_SMALL)
    else:
        fig = ax.figure

    if times_plot.size > 0:
        ax.vlines(times_plot, 0.0, dvs, color="black", linewidth=1.1)
        ax.plot(
            times_plot,
            dvs,
            linestyle="none",
            marker="o",
            color="black",
            markersize=4,
        )
    ax.set_xlabel(x_label)
    ax.set_ylabel(r"Impulse $\Delta v$ (m/s)")
    if title is not None:
        ax.set_title(title)
    return _maybe_finish(fig, save_path, show)


def plot_trajectory_3d(
    trajectory: Trajectory | np.ndarray | None = None,
    *,
    times: Any = None,
    states: Any = None,
    state_type: str | None = None,
    target: Trajectory | None = None,
    impulses: ImpulseSequence | np.ndarray | None = None,
    title: str | None = None,
    ax: Any = None,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Any:
    """
    Plot a 3D trajectory with an Earth wireframe (``FIG_LARGE``).

    Parameters
    ----------
    trajectory : Trajectory or array-like, optional
        Trajectory object, or raw states ``(N, 6)`` with ``times`` given.
    times : array-like, optional
        Sample times in seconds for raw ``states``.
    states : array-like, optional
        Raw states ``(N, 6)`` when ``trajectory`` is omitted.
    state_type : str, optional
        State type for raw states. Default is ``"cartesian"``.
    target : Trajectory, optional
        Optional target trajectory overlaid as a dashed line.
    impulses : ImpulseSequence or array-like, optional
        Optional impulses; either an ``ImpulseSequence`` or positions
        ``(n, 3)`` / states ``(n, 6)`` in metres.
    title : str, optional
        Axes title.
    ax : matplotlib.axes.Axes, optional
        3D axes to draw on; a new figure is created when omitted.
    save_path : str or Path, optional
        Save path.
    show : bool, optional
        Show interactively when True. Default is False.

    Returns
    -------
    matplotlib.figure.Figure
        Figure containing the 3D trajectory.
    """
    apply_style()
    if trajectory is None:
        if times is None or states is None:
            raise ValueError("Provide a Trajectory or both times and states.")
        traj = Trajectory(
            times=times,
            states=states,
            state_type=state_type if state_type is not None else "cartesian",
        )
    elif isinstance(trajectory, Trajectory):
        if times is not None or states is not None:
            raise ValueError(
                "Pass either a Trajectory or raw times/states, not both."
            )
        traj = trajectory
    else:
        if times is None:
            raise ValueError("times are required when passing raw states.")
        traj = Trajectory(
            times=times,
            states=trajectory,
            state_type=state_type if state_type is not None else "cartesian",
        )

    cart_traj = traj.to_cartesian()
    time_h = cart_traj.times / 3600.0
    positions = cart_traj.states[:, :3]
    velocities = cart_traj.states[:, 3:]

    if ax is None:
        fig = plt.figure(figsize=FIG_LARGE)
        ax = fig.add_subplot(111, projection="3d", computed_zorder=False)
    else:
        fig = ax.figure

    # Earth wireframe (radius LU = Earth equatorial radius).
    u = np.linspace(0.0, 2.0 * np.pi, 60)
    v = np.linspace(0.0, np.pi, 60)
    x = LU * np.outer(np.cos(u), np.sin(v))
    y = LU * np.outer(np.sin(u), np.sin(v))
    z = LU * np.outer(np.ones_like(u), np.cos(v))
    ax.plot_surface(x, y, z, color="blue", alpha=0.2)

    if positions.shape[0] >= 2:
        points = np.stack([positions[:-1], positions[1:]], axis=1)
        vmin = float(time_h[0])
        vmax = float(time_h[-1])
        if vmax <= vmin:
            vmax = vmin + 1e-9
        norm = Normalize(vmin=vmin, vmax=vmax)
        segments = Line3DCollection(
            points, cmap="viridis", linewidth=1.8, norm=norm
        )
        segments.set_array(time_h[:-1])
        ax.add_collection3d(segments)
        cbar = fig.colorbar(segments, ax=ax, pad=0.1, shrink=0.7)
        cbar.set_label("Time (h)")
    else:
        ax.scatter(
            positions[:, 0],
            positions[:, 1],
            positions[:, 2],
            color="black",
            label="Chaser",
        )

    if target is not None:
        if not isinstance(target, Trajectory):
            raise TypeError("target must be a Trajectory or None.")
        target_cart = target.to_cartesian()
        target_positions = target_cart.states[:, :3]
        ax.plot(
            target_positions[:, 0],
            target_positions[:, 1],
            target_positions[:, 2],
            color="tab:orange",
            linestyle="--",
            linewidth=1.0,
            label="Target",
        )

    if impulses is not None:
        if hasattr(impulses, "pos_vel_at_impulses"):
            pos_imp = np.asarray(impulses.pos_vel_at_impulses[0], dtype=float)
            pos_imp = pos_imp.reshape(-1, 3)
        else:
            pos_imp = np.asarray(impulses, dtype=float)
            if pos_imp.ndim == 1 and pos_imp.size == 3:
                pos_imp = pos_imp[None, :]
            if pos_imp.ndim == 2 and pos_imp.shape[1] == 6:
                pos_imp = pos_imp[:, :3]
            elif pos_imp.ndim != 2 or pos_imp.shape[1] != 3:
                raise ValueError("impulses must have shape (n, 3) or (n, 6).")
        if pos_imp.shape[0] > 0:
            ax.scatter(
                pos_imp[:, 0],
                pos_imp[:, 1],
                pos_imp[:, 2],
                color="red",
                s=22,
                label="Impulses",
                zorder=20,
            )

    # Declutter the 3D view: keep trajectory, Earth, impulses, and colorbar
    # while hiding axes, ticks, labels, panes, and grid lines.
    ax.axes.set_aspect("equal")
    ax.set_axis_off()

    normal_vec = np.cross(positions[0], velocities[0])
    normal_norm = np.linalg.norm(normal_vec)
    if normal_norm > 0.0:
        ax.view_init(
            elev=float(np.arcsin(normal_vec[2] / normal_norm) * 180.0 / np.pi),
            azim=float(np.arctan2(normal_vec[1], normal_vec[0]) * 180.0 / np.pi),
        )

    handles, _ = ax.get_legend_handles_labels()
    if handles:
        ax.legend(loc="upper right")
    if title is not None:
        ax.set_title(title)
    return _maybe_finish(fig, save_path, show)


def plot_control_history(
    data: Trajectory | np.ndarray,
    controls: Any = None,
    *,
    times: Any = None,
    control_type: str | None = None,
    title: str | None = None,
    ax: Any = None,
    save_path: str | Path | None = None,
    show: bool = False,
) -> Any:
    """
    Plot a three-component control history (``FIG_SMALL``).

    Parameters
    ----------
    data : Trajectory or array-like
        A ``Trajectory`` with ``controls``, or a raw control array of shape
        ``(N, 3)`` (in which case ``times`` is required).
    controls : array-like, optional
        Control history overriding ``Trajectory.controls`` when ``data`` is a
        Trajectory.
    times : array-like, optional
        Times in seconds; required for raw arrays, optional override for a
        Trajectory.
    control_type : str, optional
        Label for the control (e.g. ``"accel_lvlh"``); defaults to the
        Trajectory's ``control_type``.
    title : str, optional
        Axes title.
    ax : matplotlib.axes.Axes, optional
        Existing axes to draw on.
    save_path : str or Path, optional
        Save path.
    show : bool, optional
        Show interactively when True. Default is False.

    Returns
    -------
    matplotlib.figure.Figure
        Figure containing the three control components.
    """
    apply_style()
    if isinstance(data, Trajectory):
        time_arr = (
            np.asarray(times, dtype=float) if times is not None else data.times.copy()
        )
        ctrl = (
            np.asarray(controls, dtype=float)
            if controls is not None
            else (
                data.controls.copy() if data.controls is not None else None
            )
        )
        label_type = (
            control_type if control_type is not None else data.control_type
        )
    else:
        if controls is not None:
            raise ValueError(
                "When data is a raw control array, pass only one control array."
            )
        if times is None:
            raise ValueError("times are required when passing a raw control array.")
        time_arr = np.asarray(times, dtype=float)
        ctrl = np.asarray(data, dtype=float)
        label_type = control_type if control_type is not None else "none"

    if ctrl is None:
        raise ValueError("No control history available to plot.")
    if ctrl.ndim != 2 or ctrl.shape[1] != 3:
        raise ValueError("controls must have shape (N, 3).")
    if time_arr.ndim != 1 or time_arr.shape[0] != ctrl.shape[0]:
        raise ValueError("times and controls must have matching lengths.")
    if not np.all(np.isfinite(time_arr)) or not np.all(np.isfinite(ctrl)):
        raise ValueError("times and controls must be finite.")

    if ax is None:
        fig, ax = plt.subplots(1, 1, figsize=FIG_SMALL)
    else:
        fig = ax.figure

    time_h = time_arr / 3600.0
    for index, (component, color) in enumerate(
        zip(("x", "y", "z"), ("tab:blue", "tab:orange", "tab:green"), strict=True)
    ):
        ax.plot(time_h, ctrl[:, index], color=color, label=component)
    ax.set_xlabel("Time (h)")
    if label_type and label_type != "none":
        ax.set_ylabel(f"Control ({label_type})")
    else:
        ax.set_ylabel("Control (SI)")
    ax.legend(fontsize=8)
    if title is not None:
        ax.set_title(title)
    return _maybe_finish(fig, save_path, show)


__all__ = [
    "DEFAULT_PLOT_PERCENTILES",
    "FIG_LARGE",
    "FIG_SMALL",
    "RobustLimits",
    "apply_style",
    "finish_figure",
    "parse_percentiles",
    "plot_clf",
    "plot_control_history",
    "plot_elements",
    "plot_impulse_stem",
    "plot_trajectory_3d",
    "robust_limits",
    "validate_percentiles",
]

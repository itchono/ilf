"""SI impulse-sequence container and two-body propagation/sampling helpers.

``ImpulseSequence`` stores impulse times in seconds and inertial delta-v
vectors in metres per second. ``to_trajectory`` and ``sample_trajectory``
propagate the sequence analytically with Lagrange coefficients; J2-aware
simulators sample dense trajectories with :func:`ilf.j2.sample_j2_trajectory`
instead.
"""

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import numpy as np

from .logging import logger
from .orbit import propagate_lagrange_dim
from .trajectory import Trajectory


@jax.tree_util.register_dataclass
@dataclass
class ImpulseSequence:
    """
    Class to represent a sequence of impulses applied to a spacecraft.

    Attributes
    ----------
    r0 : Array
        Initial position vector.
    v0 : Array
        Initial velocity vector.
    impulse_times : Array
        Times of the impulses of size (n,)
    impulse_vals : Array
        Delta velocities for each impulse of size (n, 3)
    mu : float
        Gravitational parameter of the central body.
    """

    r0: jax.Array
    v0: jax.Array
    impulse_times: jax.Array
    impulse_vals: jax.Array
    mu: float

    def __post_init__(self):
        # Validate the input dimensions
        if self.impulse_times.ndim != 1:
            raise ValueError("impulse_times must be a 1D array.")
        if self.impulse_vals.ndim != 2 or self.impulse_vals.shape[1] != 3:
            raise ValueError("impulse_vals must be a 2D array with shape (n, 3).")
        if len(self.impulse_times) != len(self.impulse_vals):
            raise ValueError(
                "impulse_times and impulse_vals must have the same length."
            )

    def __len__(self):
        return len(self.impulse_times)

    @property
    def impulse_dvs(self) -> jax.Array:
        """
        Delta-v of each impulse.
        """
        return jnp.linalg.norm(self.impulse_vals, axis=1)

    @property
    def total_dv(self) -> jax.Array:
        """
        Total delta-v of the impulse sequence.
        """
        return jnp.sum(self.impulse_dvs)

    @property
    def total_tof(self) -> jax.Array:
        """
        Total time of flight of the impulse sequence.
        """
        return self.impulse_times[-1] if len(self.impulse_times) > 0 else 0.0

    @property
    def wait_times(self) -> jax.Array:
        """
        Wait times between impulses.
        """
        return jnp.diff(self.impulse_times, prepend=0)

    @property
    @jax.jit
    def pos_vel_at_impulses(self) -> tuple[jax.Array, jax.Array]:
        """
        Position and velocity vectors for the sequence of impulses.

        Returns
        -------
        tuple[jax.Array, jax.Array]
            Position and velocity vectors at each impulse time.
        """
        wait_times = jnp.diff(self.impulse_times, prepend=0)

        positions = []
        velocities = []

        r = self.r0
        v = self.v0

        for dt, dv in zip(wait_times, self.impulse_vals, strict=True):
            r, v = propagate_lagrange_dim(dt, r, v, self.mu)
            v += dv

            positions.append(r)
            velocities.append(v)

        return jnp.array(positions), jnp.array(velocities)

    def concatenate(
        self, impulse_times: jax.Array, impulse_vals: jax.Array
    ) -> ImpulseSequence:
        """
        Concatenate a new sequence of impulses to the existing sequence.

        Parameters
        ----------
        impulse_times : Array
            Times of the new impulses.
        impulse_dvs : Array
            Delta velocities for each new impulse.

        Returns
        -------
        ImpulseSequence
            New ImpulseSequence with concatenated impulses.
        """
        # Validate the input dimensions
        if impulse_times.ndim != 1:
            raise ValueError("impulse_times must be a 1D array.")
        if impulse_vals.ndim != 2 or impulse_vals.shape[1] != 3:
            raise ValueError("impulse_vals must be a 2D array with shape (n, 3).")
        if len(impulse_times) != len(impulse_vals):
            raise ValueError(
                "impulse_times and impulse_vals must have the same length."
            )

        # validate that the new impulse times are after the last existing impulse time
        if len(self.impulse_times) > 0 and impulse_times[0] <= self.impulse_times[-1]:
            raise ValueError(
                "New impulse times must be after the last existing impulse time."
            )

        # Concatenate the new impulses to the existing ones
        new_impulse_times = np.concatenate([self.impulse_times, impulse_times])
        new_impulse_vals = np.concatenate([self.impulse_vals, impulse_vals])

        return ImpulseSequence(
            r0=self.r0,
            v0=self.v0,
            impulse_times=new_impulse_times,
            impulse_vals=new_impulse_vals,
            mu=self.mu,
        )

    def to_trajectory(
        self,
        times: jax.Array | np.ndarray | float | list[float] | None = None,
        n_samples: int = 500,
    ) -> Trajectory:
        """
        Build a Cartesian SI trajectory sampled from this sequence.

        Parameters
        ----------
        times : array-like, optional
            Sample times in seconds. Defaults to ``n_samples`` uniformly
            spaced times from ``0`` to the last impulse epoch (or ``[0.0]``
            for an empty sequence).
        n_samples : int, optional
            Number of default samples. Default is 500.

        Returns
        -------
        Trajectory
            Cartesian SI trajectory.
        """
        if times is None:
            total_tof = float(self.total_tof) if len(self) > 0 else 0.0
            if total_tof > 0.0:
                if n_samples < 1:
                    raise ValueError("n_samples must be >= 1.")
                times_arr = np.linspace(0.0, total_tof, int(n_samples))
            else:
                times_arr = np.array([0.0], dtype=float)
        else:
            times_arr = np.atleast_1d(np.asarray(times, dtype=float))
        positions, velocities = self.sample_trajectory(times_arr)
        states = np.concatenate([positions, velocities], axis=1)
        return Trajectory(
            times=times_arr,
            states=states,
            state_type="cartesian",
            metadata={"mu": float(self.mu)},
        )

    def sample_trajectory(self, t: jax.Array) -> tuple[np.ndarray, np.ndarray]:
        """
        Sample the trajectory of the spacecraft at specified times.

        Impulses are treated as instantaneous: at an exact impulse epoch the
        returned state is the post-impulse state. Negative times propagate
        backwards from the initial state.

        Parameters
        ----------
        t : float or Array
            Scalar or 1D array of times in seconds at which to sample.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Position and velocity vectors at each sampled time. For a scalar
            input each has shape ``(3,)``; for an array input each has shape
            ``(len(t), 3)``.
        """
        scalar_input = np.ndim(t) == 0
        t_arr = np.atleast_1d(np.asarray(t, dtype=float))
        if t_arr.ndim != 1:
            raise ValueError("t must be a scalar or 1D array.")
        if not np.all(np.isfinite(t_arr)):
            raise ValueError("t must be finite.")

        r0 = np.asarray(self.r0, dtype=float)
        v0 = np.asarray(self.v0, dtype=float)
        positions = []
        velocities = []

        if len(self) == 0:
            for t_eval in t_arr:
                r, v = propagate_lagrange_dim(
                    float(t_eval), r0, v0, self.mu
                )
                positions.append(np.asarray(r, dtype=float))
                velocities.append(np.asarray(v, dtype=float))
        else:
            pos_ckpts, vel_ckpts = self.pos_vel_at_impulses
            pos_ckpts = np.asarray(pos_ckpts, dtype=float).reshape(-1, 3)
            vel_ckpts = np.asarray(vel_ckpts, dtype=float).reshape(-1, 3)
            t_imp = np.asarray(self.impulse_times, dtype=float)

            # side="right" maps t == impulse_times[i] to the post-impulse
            # checkpoint i (idx = i), and t < impulse_times[0] to idx = -1.
            for t_eval in t_arr:
                idx = int(np.searchsorted(t_imp, t_eval, side="right")) - 1
                if idx < 0:
                    r, v = propagate_lagrange_dim(
                        float(t_eval), r0, v0, self.mu
                    )
                else:
                    r, v = propagate_lagrange_dim(
                        float(t_eval - t_imp[idx]),
                        pos_ckpts[idx],
                        vel_ckpts[idx],
                        self.mu,
                    )
                positions.append(np.asarray(r, dtype=float))
                velocities.append(np.asarray(v, dtype=float))

        positions_arr = np.asarray(positions, dtype=float).reshape(-1, 3)
        velocities_arr = np.asarray(velocities, dtype=float).reshape(-1, 3)
        if scalar_input:
            return positions_arr[0], velocities_arr[0]
        return positions_arr, velocities_arr

    def plot_trajectory(
        self,
        t: jax.Array,
        save_path: str | None = None,
        show: bool = False,
    ):
        """
        Plot the trajectory of the spacecraft in 3D,
        showing impulses as points along the trajectory.

        Parameters
        ----------
        t : Array
            Times at which to sample the trajectory.
        save_path : str, optional
            If given, the figure is saved immediately to this path
            (300 dpi, tight bounding box) and closed unless ``show=True``.
        show : bool, optional
            Show the figure interactively when True. If neither ``save_path``
            nor ``show`` is given, the plot is shown (legacy default) with a
            warning.

        Returns
        -------
        matplotlib.figure.Figure
            The created figure.
        """
        t_arr = np.atleast_1d(np.asarray(t, dtype=float))
        if save_path is None and not show:
            show = True  # preserve legacy interactive default when not saving
            logger.warning(
                "No save path provided for trajectory plot. Defaulting to showing the plot."
            )

        trajectory = self.to_trajectory(t_arr)
        from .plotting import plot_trajectory_3d

        return plot_trajectory_3d(
            trajectory,
            impulses=self,
            save_path=save_path,
            show=show,
        )

    def as_latex_table(self, clf_values: np.ndarray | None = None) -> str:
        """
        Generate a LaTeX table representation of the impulse sequence.

        The CLF column (when provided) formats each value with
        ``siunitx``'s ``\\num{...}``; the trailing total-row CLF cell stays
        empty and is not wrapped, so the table compiles under ``siunitx``.

        """
        if clf_values is None:
            heading = r"        Impulse \#       & {Wait Time \\ ({\unit{\second}})} & {Impulse \(\Delta v\) \\ (\unit{\meter\per\second})} \\ "
            rows = [
                f"        {index}                & {wait_time:.2f}    & {dv:.2f} \\\\"
                for index, (wait_time, dv) in enumerate(
                    zip(self.wait_times, self.impulse_dvs, strict=True),
                    start=1,
                )
            ]

        else:
            heading = r"        Impulse \#       & {Wait Time \\ ({\unit{\second}})} & {Impulse \(\Delta v\) \\ (\unit{\meter\per\second})} & {Value of CLF \\ After Impulse \\ (Nondimensional)} \\ "

            rows = [
                rf"        \text{{(Initial)}} &            &         & \num{{{clf_values[0]:.4e}}} \\"
            ]
            rows.extend(
                f"        {index}                & {wait_time:.2f}    & {dv:.2f}  & \\num{{{value:.4e}}} \\\\"
                for index, (wait_time, dv, value) in enumerate(
                    zip(self.wait_times, self.impulse_dvs, clf_values[1:], strict=True),
                    start=1,
                )
            )
        total_row = (
            f"        \\text{{(Total)}}   & {self.wait_times.sum():.2f}   "
            f"& {self.impulse_dvs.sum():.2f}              "
        )
        if clf_values is not None:
            total_row += "& "
        rows.extend(
            [
                "        \\midrule",
                total_row + "\\\\ ",
                "        \\bottomrule",
            ]
        )

        return "\n".join(
            [
                r"\begin{tblr}{row{2-Z}={mode=dmath},row{1}={font=\bfseries,cmd={}}, colspec={crrr}}",
                "        \\toprule",
                heading,
                "        \\midrule",
                *rows,
                "    \\end{tblr}",
            ]
        )

from dataclasses import dataclass

import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.mplot3d import Axes3D
from mpl_toolkits.mplot3d.art3d import Line3DCollection

from .logging import logger
from .orbit import propagate_lagrange_dim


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

    def sample_trajectory(self, t: jax.Array) -> tuple[np.ndarray, np.ndarray]:
        """
        Sample the trajectory of the spacecraft at specified times.

        Parameters
        ----------
        t : Array
            Times at which to sample the trajectory.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            Position and velocity vectors at each sampled time.
        """
        positions = []
        velocities = []

        pos_ckpts, vel_ckpts = self.pos_vel_at_impulses

        # evaluation
        # t < 0: propagate lagrange backwards from r0, v0
        # 0 < t < impulse_times[0]: propagate lagrange from r0, v0
        # impulse_times[i] < t < impulse_times[i+1]: propagate lagrange from pos_ckpts[i], vel_ckpts[i]
        # t > impulse_times[-1]: propagate lagrange from pos_ckpts[-1], vel_ckpts[-1]
        for t_eval in t:
            if t_eval < 0 or t_eval < self.impulse_times[0]:
                r, v = propagate_lagrange_dim(t_eval, self.r0, self.v0, self.mu)
            elif t_eval > self.impulse_times[-1]:
                r, v = propagate_lagrange_dim(
                    t_eval - self.impulse_times[-1],
                    pos_ckpts[-1],
                    vel_ckpts[-1],
                    self.mu,
                )
            else:
                # find the index of the last impulse time that is less than t_eval
                idx = np.searchsorted(self.impulse_times, t_eval) - 1
                r, v = propagate_lagrange_dim(
                    t_eval - self.impulse_times[idx],
                    pos_ckpts[idx],
                    vel_ckpts[idx],
                    self.mu,
                )

            positions.append(r)
            velocities.append(v)
        return np.array(positions), np.array(velocities)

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
        """
        plt.style.use("ilf.plotstyle")

        positions, _ = self.sample_trajectory(t)
        pos_ckpts, _ = self.pos_vel_at_impulses

        fig = plt.figure()
        ax: Axes3D = fig.add_subplot(111, projection="3d", computed_zorder=False)

        # Earth wireframe
        u = np.linspace(0, 2 * np.pi, 100)
        v = np.linspace(0, np.pi, 100)
        x = 6378.137e3 * np.outer(np.cos(u), np.sin(v))
        y = 6378.137e3 * np.outer(np.sin(u), np.sin(v))
        z = 6378.137e3 * np.outer(np.ones_like(u), np.cos(v))
        ax.plot_surface(x, y, z, color="blue", alpha=0.2)

        # colour line segments based on time
        # reshape positions into (n_segments, 2, 3) for Line3DCollection
        points = np.array([positions[:-1], positions[1:]]).transpose(1, 0, 2)
        cm_norm = plt.Normalize(vmin=t[0], vmax=t[-1])
        segments = Line3DCollection(points, cmap="viridis", linewidth=2, norm=cm_norm)
        segments.set_array(t[:-1])  # set the color based on time
        ax.add_collection3d(segments)

        # Plot impulse points
        ax.scatter(
            pos_ckpts[:, 0],
            pos_ckpts[:, 1],
            pos_ckpts[:, 2],
            color="red",
            label="Impulse Points",
            zorder=20,
        )
        ax.legend()
        ax.set_xlabel("X (m)")
        ax.set_ylabel("Y (m)")
        ax.set_zlabel("Z (m)")
        ax.axes.set_aspect("equal")
        ax.axes.set_axis_off()

        # colorbar
        cbar = plt.colorbar(segments, ax=ax, pad=0.1)
        cbar.set_label("Time since $t=0$ point (s)")

        # aim camera to be normal to the plane of the initial orbit
        normal_vec = np.cross(self.r0, self.v0)
        ax.view_init(
            elev=np.arcsin(normal_vec[2] / np.linalg.norm(normal_vec)) * 180 / np.pi,
            azim=np.arctan2(normal_vec[1], normal_vec[0]) * 180 / np.pi,
        )

        # show/export
        if not show and not save_path:
            show = True  # default to showing if no save path is provided
            logger.warning(
                "No save path provided for trajectory plot. Defaulting to showing the plot."
            )

        if save_path is not None:

            def on_close(event):
                event.canvas.figure.savefig(save_path, dpi=300, bbox_inches="tight")
                print("Figure saved.")

            fig.canvas.mpl_connect("close_event", on_close)

        if show:
            plt.show()

    def as_latex_table(self, clf_values: np.ndarray | None = None) -> str:
        """
        Generate a LaTeX table representation of the impulse sequence.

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
                rf"        \text{{(Initial)}} &            &         & {clf_values[0]:.4e} \\"
            ]
            rows.extend(
                f"        {index}                & {wait_time:.2f}    & {dv:.2f}  & {value:.4e} \\\\"
                for index, (wait_time, dv, value) in enumerate(
                    zip(self.wait_times, self.impulse_dvs, clf_values[1:], strict=True),
                    start=1,
                )
            )
        rows.extend(
            [
                "        \\midrule",
                f"        \\text{{(Total)}}   & {self.wait_times.sum():.2f}   & {self.impulse_dvs.sum():.2f}              \\\\ ",
                "        \\bottomrule",
            ]
        )

        return "\n".join(
            [
                r"\begin{tblr}{row{2-Z}={mode=dmath},column{4}={cmd=\num},row{1}={font=\bfseries,cmd={}}, colspec={crrr}}",
                "        \\toprule",
                heading,
                "        \\midrule",
                *rows,
                "    \\end{tblr}",
            ]
        )

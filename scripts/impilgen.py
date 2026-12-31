import numpy as np

from ilf.guidance import ImpIlgen
from ilf.sim import propagate_discrete_guidance

kep0 = np.array([7164040.5518, 0.0019, 1.5079, 2.8765, 0.8909, 5.3923])
kept = np.array([6989199.3166, 0.0030, 1.5081, 2.6417, 2.1655, 1.8687])

W = np.diag([1.0, 1.0, 1.0, 1.0, 1.0])


impilgen = ImpIlgen(
    params={
        "W": W,
        "kp": 100,
        "wp": 0,
        "rp_min": 6878e3,
    },
    gamma=50.0,
)


impulses, clf_values = propagate_discrete_guidance(
    initial_state=kep0,
    target_state=kept,
    guidance=impilgen,
    conv_tol=1e-6,
    max_steps=50,
)
print(f"Final Lyapunov function value: {clf_values[-1]:.6e}")

breakpoint()

t = np.linspace(0, impulses.impulse_times[-1], 500)

impulses.plot_trajectory(t)

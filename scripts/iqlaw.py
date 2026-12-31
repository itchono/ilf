import numpy as np

from ilf.converters import keplerian_to_mee
from ilf.guidance import IQLaw
from ilf.sim import propagate_discrete_guidance

kep0 = np.array([7164040.5518, 0.0019, 1.5079, 2.8765, 0.8909, 5.3923])
kept = np.array([6989199.3166, 0.0030, 1.5081, 2.6417, 2.1655, 1.8687])
mee0 = keplerian_to_mee(kep0)
meet = keplerian_to_mee(kept)

W = np.diag([1.0, 1.0, 1.0, 1.0, 1.0])


iqlaw = IQLaw(
    params={
        "woe": np.array([1.0, 1.0, 1.0, 1.0, 1.0]),
        "kp": 100,
        "wp": 0,
        "rp_min": 6878e3,
        "deadband": np.array([0.0, 0.0, 0.0, 0.0, 0.0]),
    },
    gamma=100.0,
)


impulses, clf_values = propagate_discrete_guidance(
    initial_state=mee0,
    target_state=meet,
    guidance=iqlaw,
    conv_tol=1e-6,
    max_steps=50,
)
print(f"Final Lyapunov function value: {clf_values[-1]:.6e}")

print(impulses.as_latex_table())

t = np.linspace(0, impulses.impulse_times[-1], 500)

impulses.plot_trajectory(t)

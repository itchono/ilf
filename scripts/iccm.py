import numpy as np
from matplotlib import pyplot as plt

from ilf.converters import keplerian_to_cartesian
from ilf.guidance import ICCM
from ilf.nondim import MU_EARTH
from ilf.sim import propagate_discrete_guidance

kep0 = np.array([7164040.5518, 0.0019, 1.5079, 2.8765, 0.8909, 5.3923])
kept = np.array([6989199.3166, 0.0030, 1.5081, 2.6417, 2.1655, 1.8687])
cart0 = keplerian_to_cartesian(kep0, MU_EARTH)
cartt = keplerian_to_cartesian(kept, MU_EARTH)


iccm = ICCM(
    params={
        "k": 10,
        "kp": 100,
        "wp": 1,
        "rp_min": 6878e3,
    },
    gamma=100.0,
)

for i in range(50):
    impulses, clf_values = propagate_discrete_guidance(
        initial_state=cart0,
        target_state=cartt,
        guidance=iccm,
        conv_tol=1e-6,
        max_steps=10,
    )
    print(f"Final Lyapunov function value: {clf_values[-1]:.6e}")

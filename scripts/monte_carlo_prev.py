import numpy as np
from miro.constants import MU_EARTH
from miro.converters import keplerian_to_cartesian
from miro.guidance.ccm import apply_ccm_step, penalized_ccm_lyapunov
from tqdm import trange


def run_sequence(kep0_ch, kep0_tg) -> np.ndarray:

    LU = kep0_ch[0]
    TU = np.sqrt(LU**3 / MU_EARTH)

    ccm_params = {
        "ccm_k": 10,
        "pe_k": 100,
        "rp_min": 6878e3 / LU,
        "pe_w": 1,
        "lm_factor": 200.0,
        "max_accel": 1.0,
    }

    kep0_ch_nd = kep0_ch.copy()
    kep0_ch_nd[0] /= LU
    x0_chaser_nd = keplerian_to_cartesian(kep0_ch_nd, 1.0)

    kep0_tg_nd = kep0_tg.copy()
    kep0_tg_nd[0] /= LU
    x0_target_nd = keplerian_to_cartesian(kep0_tg_nd, 1.0)

    v_val_0 = penalized_ccm_lyapunov(x0_chaser_nd, x0_target_nd, ccm_params)

    impulse_times = []
    impulse_amts = []
    objective_values = [v_val_0]

    r_chaser_nd = x0_chaser_nd[:3]
    v_chaser_nd = x0_chaser_nd[3:]

    converged = False

    for i in range(50):
        r_chaser_nd, v_chaser_nd, v_val, impulse = apply_ccm_step(
            r_chaser_nd,
            v_chaser_nd,
            x0_target_nd,
            ccm_params,
        )
        impulse_times.append(impulse[0] * TU)
        impulse_amts.append(impulse[1] * LU / TU)
        objective_values.append(v_val)
        if v_val < 1e-6:
            converged = True
            break

    impulse_times = np.cumsum(impulse_times)
    impulse_amts = np.array(impulse_amts)

    # export data row
    data_row = np.array(
        [
            *kep0_ch,
            *kep0_tg,
            np.sum(np.linalg.norm(impulse_amts, axis=1)),
            impulse_times[-1],
            len(impulse_times),
            v_val_0,
        ],
    )

    return data_row


rng = np.random.default_rng(seed=185217)


def generate_random_states() -> tuple[np.ndarray, np.ndarray]:
    """
    Generate random initial states for chaser and target.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Random initial states for chaser and target.
    """
    # Random semi-major axis between 6900 km and 10000 km
    a_ch = rng.uniform(6900e3, 8000e3)
    a_tg = rng.uniform(6900e3, 8000e3)

    # Random eccentricity between 0 and 0.03
    e_ch = rng.uniform(0, 0.03)
    e_tg = rng.uniform(0, 0.03)

    # Random inclination between 0 and pi/2, with chaser starting up to 10 degrees either way from target
    i_tg = rng.uniform(0, np.radians(90))
    i_ch = (i_tg + rng.uniform(-np.pi / 180, np.pi / 180)) % (np.pi / 2)

    # Random RAAN between 0 and 2*pi for target, then chaser starts up to 20 degrees either way
    raan_tg = rng.uniform(0, 2 * np.pi)
    raan_ch = (raan_tg + rng.uniform(-np.pi / 9, np.pi / 9)) % (2 * np.pi)

    # Random argument of perigee between 0 and 2*pi
    argp_ch = rng.uniform(0, 2 * np.pi)
    argp_tg = rng.uniform(0, 2 * np.pi)

    # Random true anomaly between 0 and 2*pi
    nu_ch = rng.uniform(0, 2 * np.pi)
    nu_tg = rng.uniform(0, 2 * np.pi)

    chaser_state = np.array([a_ch, e_ch, i_ch, raan_ch, argp_ch, nu_ch])
    target_state = np.array([a_tg, e_tg, i_tg, raan_tg, argp_tg, nu_tg])

    return chaser_state, target_state


if __name__ == "__main__":
    arr = np.empty(
        (0, 16)
    )  # 16 columns for chaser and target states + total_dv + total_tof + num_steps + initial Lyapunov value

    for i in trange(2000, desc="Monte Carlo Simulation"):
        chaser_state, target_state = generate_random_states()
        data_row = run_sequence(chaser_state, target_state)
        arr = np.append(arr, [data_row], axis=0)

    # save to file
    np.savetxt(
        "mc_results.csv",
        arr,
        delimiter=",",
        header="ch_a,ch_e,ch_i,ch_raan,ch_argp,ch_nu,tg_a,tg_e,tg_i,tg_raan,tg_argp,tg_nu,total_dv,total_tof,num_steps,initial_lyapunov_value",
        comments="",
    )


## POSTPROCESS BELOW...
# postprocess MC runs
from argparse import ArgumentParser

import numpy as np
from matplotlib import pyplot as plt
from miro.converters import keplerian_to_mee
from miro.guidance.qlaw import est_dv_go

parser = ArgumentParser()
parser.add_argument("file", type=str, help="Input file path")

# read csv
arr = np.genfromtxt(parser.parse_args().file, delimiter=",")

# header: "ch_a,ch_e,ch_i,ch_raan,ch_argp,ch_nu,tg_a,tg_e,tg_i,tg_raan,tg_argp,tg_nu,total_dv,total_tof,num_steps,initial_lyapunov_value",

print(f"Read {len(arr)} runs from {parser.parse_args().file}")

arr = arr[(arr[:, 12] < 4000) & (arr[:, 15] < 1), :]

num_steps = arr[:, 14]
dv = arr[:, 12]
tof = arr[:, 13]
v0 = arr[:, 15]


# estimate time to go for each run
def est_t_go_row(row):
    ch_kep = row[:6]
    tg_kep = row[6:12]

    ch_mee = keplerian_to_mee(ch_kep)
    tg_mee = keplerian_to_mee(tg_kep)

    # nondimensionalize
    lu = np.linalg.norm(ch_kep[0])
    tu = np.sqrt(lu**3 / 398600.4418e9)

    ch_mee = ch_mee[:5] / np.array([lu, 1.0, 1.0, 1.0, 1.0])
    tg_mee = tg_mee[:5] / np.array([lu, 1.0, 1.0, 1.0, 1.0])

    return est_dv_go(ch_mee, tg_mee) * lu / tu


dv_est = np.apply_along_axis(est_t_go_row, 1, arr)

ratio = dv_est / dv
print(f"Mean ratio of estimated to actual delta-v: {np.mean(ratio):.3f}")

plt.style.use("seaborn-v0_8-talk")

plt.figure()
plt.scatter(v0, dv, c=v0, cmap="viridis", alpha=0.7)
plt.xlabel("Initial CLF Value")
plt.ylabel("Total Delta-V (m/s)")
plt.title("Monte Carlo")
plt.savefig("mc_results.pdf", dpi=300, bbox_inches="tight")

plt.figure()
plt.scatter(dv, dv_est, c=v0, cmap="viridis", alpha=0.7)
plt.ylabel("Q-law Estimated Delta-V (m/s)")
plt.xlabel("Total Delta-V (m/s)")
plt.title("Monte Carlo")
plt.savefig("mc_est.pdf", dpi=300, bbox_inches="tight")


plt.show()

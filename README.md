# Impulsive Lyapunov Feedback for Orbit Transfers

Python implementation of **Impulsive Lyapunov Feedback (ILF)** accompanying the conference paper
*"Impulsive Orbit Transfers Through Transformation of Continuous-Thrust Lyapunov Feedback"* to be presented at SFM 2027.

ILF converts continuous-thrust Lyapunov guidance laws (such as the Q-law and the
modified CCM law) into sequences of impulsive maneuvers. The next impulse time is chosen
by minimizing the Lie derivative of the control Lyapunov function (CLF) over the upcoming
orbit, and the impulse vector is obtained from a damped Newton step projected through the
Gauss variational equations:

```math
\Delta \mathbf{v}_k =
-\left(\mathbf{G}^T \mathbf{H}_V \mathbf{G} + \gamma V \mathbf{I}\right)^{-1}
\mathbf{G}^T \nabla V .
```

The damping parameter `γ` trades off impulse magnitude against time of flight, and the
number and timing of impulses are determined automatically by the feedback law.

## Repository structure

```text
src/ilf/
  nondim.py          Canonical unit conversions (LU, TU, Earth μ)
  converters.py      Cartesian / Keplerian / modified equinoctial conversions, frames
  gve.py             Gauss variational equations (Keplerian and MEE forms)
  orbit.py           Universal-variable Kepler propagation (Stumpff functions, Lagrange f/g)
  lambert.py         JAX implementation of Izzo's Lambert solver
  maneuvers.py       Analytic maneuvers (Hohmann transfer)
  sequence.py        ImpulseSequence: propagation, sampling, and 3D trajectory plotting
  guidance/
    continuous.py    Abstract CLF-based continuous guidance law (gradient, Hessian, effectivity)
    discrete.py      Impulsive/discrete guidance law (in progress)
tests/               Propagation, Lambert, and impulse-sequence tests
scripts/             Example Hohmann transfer trajectory script
```

## Setup

Regular Python:

```bash
python -m venv venv
source venv/bin/activate  # Linux/macOS
venv\Scripts\activate     # Windows
pip install -e .
```

uv:
```bash
uv venv venv
source venv/bin/activate  # Linux/macOS
venv\Scripts\activate     # Windows
uv pip install -e .
```


"""
Closed-form RK4 integrator and orbit propagation driver.

We use a hand-rolled RK4 (not scipy.solve_ivp) for two reasons:
  1. Deterministic step size — required for closed-loop NMPC consistency in Week 2.
  2. CasADi will need the exact same integrator structure for multiple shooting.
"""
import numpy as np

from dynamics.symbolic import f_dyn
from dynamics.constants import (
    MU_EARTH, R_EARTH, A_ORBIT, OMEGA_EARTH,
)


def rk4_step(x, u, B_eci, dt):
    """Single RK4 step of the 16-state dynamics."""
    k1 = f_dyn(x, u, B_eci)
    k2 = f_dyn(x + 0.5 * dt * k1, u, B_eci)
    k3 = f_dyn(x + 0.5 * dt * k2, u, B_eci)
    k4 = f_dyn(x + dt * k3, u, B_eci)
    x_next = x + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

    # Renormalize quaternion to combat numerical drift (RK4 doesn't preserve unit norm)
    q = x_next[6:10]
    x_next[6:10] = q / np.linalg.norm(q)
    return x_next


def magnetic_field_eci(r, t):
    """
    Simple tilted-dipole IGRF approximation in ECI.
    Sufficient for Week 1 validation; replaced by full IGRF-13 in Phase 2.

    r : ECI position [m]
    t : time since epoch [s]   (used only when we add Earth rotation later)

    Returns B [T] in ECI frame.
    """
    # Earth's magnetic dipole moment magnitude (Wertz Eq. 5-18a)
    B0 = 3.12e-5            # [T] surface equatorial field strength
    R = R_EARTH

    r_norm = np.linalg.norm(r)
    r_hat = r / r_norm

    # Dipole tilt ~11.5 deg from spin axis; for Week 1 we use aligned dipole
    # B = (B0 * R^3 / r^3) * [3(m_hat . r_hat) r_hat - m_hat]   with m_hat = -z_hat
    m_hat = np.array([0.0, 0.0, -1.0])
    B = (B0 * (R / r_norm)**3) * (3.0 * np.dot(m_hat, r_hat) * r_hat - m_hat)
    return B


def propagate(x0, t_span, dt, u_func=None):
    """
    Propagate the 16-state system from t_span[0] to t_span[1] with step dt.

    Parameters
    ----------
    x0 : (16,) ndarray initial state
    t_span : (t0, tf) tuple in seconds
    dt : step size [s]
    u_func : callable u_func(t, x) -> (9,) control. None means free dynamics.

    Returns
    -------
    t_hist : (N+1,) time grid
    x_hist : (N+1, 16) state trajectory
    """
    t0, tf = t_span
    N = int(np.ceil((tf - t0) / dt))
    t_hist = t0 + dt * np.arange(N + 1)
    x_hist = np.zeros((N + 1, 16))
    x_hist[0] = x0

    if u_func is None:
        u_func = lambda t, x: np.zeros(9)

    for k in range(N):
        u_k = u_func(t_hist[k], x_hist[k])
        B_k = magnetic_field_eci(x_hist[k, 0:3], t_hist[k])
        x_hist[k + 1] = rk4_step(x_hist[k], u_k, B_k, dt)

    return t_hist, x_hist


def orbital_period(a=A_ORBIT, mu=MU_EARTH):
    """Keplerian period of a circular orbit with semi-major axis a."""
    return 2.0 * np.pi * np.sqrt(a**3 / mu)

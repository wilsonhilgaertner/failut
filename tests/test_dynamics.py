"""
Unit tests for the dynamics module.

Run with:  pytest tests/   (from repo root)
Or:        python -m tests.test_dynamics
"""
import numpy as np

from dynamics.constants import (
    initial_circular_state, MU_EARTH, R_EARTH, A_ORBIT, J_INERTIA,
)
from dynamics.symbolic import f_dyn
from sim.propagate import propagate, orbital_period, rk4_step, magnetic_field_eci


TOL = 1e-9


def test_zero_input_at_identity_quaternion():
    """With identity quaternion, zero spin, zero control: only gravity & perturbations act."""
    x = initial_circular_state()
    u = np.zeros(9)
    B = np.zeros(3)
    xd = f_dyn(x, u, B)
    # rdot should equal velocity
    assert np.allclose(xd[0:3], x[3:6])
    # qdot should be zero (zero angular velocity)
    assert np.allclose(xd[6:10], 0.0, atol=TOL)
    # wdot should be zero (zero torque, zero gyroscopic with zero w)
    assert np.allclose(xd[10:13], 0.0, atol=TOL)
    # h_rw_dot zero
    assert np.allclose(xd[13:16], 0.0, atol=TOL)


def test_gravity_magnitude_at_500km():
    """At 500 km circular orbit, |a_grav| ≈ μ/r² ≈ 8.43 m/s² (with small J2 correction)."""
    x = initial_circular_state()
    xd = f_dyn(x, np.zeros(9), np.zeros(3))
    a_dominant = np.linalg.norm(xd[3:6])
    expected = MU_EARTH / A_ORBIT**2
    rel_err = abs(a_dominant - expected) / expected
    # Tolerance accounts for J2 (1e-3) + drag/SRP (1e-7)
    assert rel_err < 5e-3, f"|a| = {a_dominant:.4f} vs expected {expected:.4f}"


def test_quaternion_kinematics():
    """For pure rotation about z at rate ω, quaternion derivative q̇ = (1/2)[0,0,0,ω]·q."""
    x = initial_circular_state()
    omega_z = 0.1   # rad/s
    x[10:13] = np.array([0.0, 0.0, omega_z])
    xd = f_dyn(x, np.zeros(9), np.zeros(3))
    # With identity quaternion q = [1,0,0,0]:
    # q̇ = 0.5 * [0, 0, 0, omega_z]^T
    expected = np.array([0.0, 0.0, 0.0, 0.5 * omega_z])
    assert np.allclose(xd[6:10], expected, atol=TOL)


def test_torque_acceleration():
    """Apply pure torque about x-axis; angular acceleration should match J⁻¹·τ."""
    x = initial_circular_state()
    tau = np.array([1e-3, 0.0, 0.0])  # 1 mNm about x
    u = np.zeros(9); u[3:6] = tau
    xd = f_dyn(x, u, np.zeros(3))
    # The control sign in our formulation: Jb·wdot = tau_mag − tau_rw − ω×(...)
    # with τ_mag=0, ω=0:  wdot = −J⁻¹·tau_rw
    expected_wdot = -np.linalg.solve(J_INERTIA, tau)
    assert np.allclose(xd[10:13], expected_wdot, atol=TOL)


def test_rk4_step_smoke():
    """RK4 step should not blow up and should preserve quaternion norm (with renorm)."""
    x = initial_circular_state()
    x_next = rk4_step(x, np.zeros(9), magnetic_field_eci(x[0:3], 0.0), 1.0)
    q_next = x_next[6:10]
    assert abs(np.linalg.norm(q_next) - 1.0) < 1e-12


def test_keplerian_period():
    """T = 2π√(a³/μ)."""
    T = orbital_period()
    expected = 2 * np.pi * np.sqrt(A_ORBIT**3 / MU_EARTH)
    assert abs(T - expected) < 1e-9


def test_orbit_radius_band_short_propagation():
    """Over 1 orbit, radius should stay within ~0.5% band."""
    x0 = initial_circular_state()
    T = orbital_period()
    t, x = propagate(x0, (0.0, T), 5.0)
    r = np.linalg.norm(x[:, 0:3], axis=1)
    band = (r.max() - r.min()) / r.mean()
    assert band < 5e-3, f"radius band = {band*100:.4f}%"


if __name__ == "__main__":
    tests = [v for k, v in globals().items() if k.startswith("test_")]
    passed = failed = 0
    for t in tests:
        name = t.__name__
        try:
            t()
            print(f"  ✓ {name}")
            passed += 1
        except AssertionError as e:
            print(f"  ✗ {name} — {e}")
            failed += 1
    print(f"\n{passed} passed, {failed} failed.")
    raise SystemExit(0 if failed == 0 else 1)

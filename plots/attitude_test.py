"""
Bonus Week-1 test: open-loop attitude slew.

Apply a square-pulse wheel torque about the body-z axis for 10 s, then turn off.
Verify:
  - Body angular velocity ramps up linearly (J·dω/dt = -τ_rw command).
  - Quaternion rotates accordingly.
  - After torque ends, ω stays constant (no torque, free rotation).
  - h_rw integrates τ_rw correctly.

This sanity-checks the rotational side of the coupled dynamics that Week 1's
orbit-only verification didn't exercise.
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from dynamics.constants import initial_circular_state, J_INERTIA
from sim.propagate import propagate

plt.rcParams.update({'font.family': 'serif', 'font.size': 9})


def torque_pulse(t, x, axis=2, magnitude=1e-3, duration=10.0):
    """Apply pulse torque on chosen body axis for `duration` seconds."""
    u = np.zeros(9)
    if t < duration:
        u[3 + axis] = magnitude
    return u


def run_attitude_test():
    print("=" * 70)
    print(" Bonus: Open-loop attitude pulse test")
    print("=" * 70)
    x0 = initial_circular_state()
    t_hist, x_hist = propagate(x0, (0.0, 60.0), 0.1,
                                u_func=lambda t, x: torque_pulse(t, x, axis=2,
                                                                  magnitude=1e-3,
                                                                  duration=10.0))

    omega = x_hist[:, 10:13]
    quats = x_hist[:, 6:10]
    h_rw = x_hist[:, 13:16]

    # Predict expected ω_z at t=10 s: J_zz * ω = ∫ τ dt = τ * Δt = 1e-3 * 10 = 1e-2
    # ω_z = -1e-2 / 0.02 = -0.5 rad/s   (negative because Jb·wdot = -tau_rw)
    expected_omega_z_at_10 = -1e-3 * 10.0 / J_INERTIA[2, 2]
    actual_omega_z_at_10 = omega[np.argmin(np.abs(t_hist - 10.0)), 2]
    print(f"Expected ω_z(10s): {expected_omega_z_at_10:.4f} rad/s")
    print(f"Actual   ω_z(10s): {actual_omega_z_at_10:.4f} rad/s")
    err = abs(actual_omega_z_at_10 - expected_omega_z_at_10)
    print(f"Error:             {err:.2e} rad/s   "
          f"{'PASS' if err < 1e-3 else 'FAIL'}")

    # h_rw should integrate to τ * Δt = 0.01 N·m·s on z
    print(f"\nExpected h_rw_z(10s): {1e-3 * 10:.4f} N·m·s")
    print(f"Actual   h_rw_z(10s): {h_rw[np.argmin(np.abs(t_hist-10.0)), 2]:.4f} N·m·s")

    # Plot
    fig, axes = plt.subplots(3, 1, figsize=(7, 7), sharex=True)

    axes[0].plot(t_hist, omega[:, 0], label=r'$\omega_x$', lw=1)
    axes[0].plot(t_hist, omega[:, 1], label=r'$\omega_y$', lw=1)
    axes[0].plot(t_hist, omega[:, 2], label=r'$\omega_z$', lw=1.5, color='C3')
    axes[0].axvline(10.0, color='k', ls='--', alpha=0.5, label='pulse end')
    axes[0].set_ylabel('body rate [rad/s]')
    axes[0].set_title('Open-loop attitude pulse: 1 mNm on body-z for 10 s')
    axes[0].legend(loc='upper right')
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(t_hist, quats[:, 0], label='$q_0$', lw=1)
    axes[1].plot(t_hist, quats[:, 1], label='$q_1$', lw=1)
    axes[1].plot(t_hist, quats[:, 2], label='$q_2$', lw=1)
    axes[1].plot(t_hist, quats[:, 3], label='$q_3$', lw=1.5, color='C3')
    axes[1].set_ylabel('quaternion')
    axes[1].legend(loc='upper right')
    axes[1].grid(True, alpha=0.3)

    axes[2].plot(t_hist, h_rw[:, 0], label='$h_x$', lw=1)
    axes[2].plot(t_hist, h_rw[:, 1], label='$h_y$', lw=1)
    axes[2].plot(t_hist, h_rw[:, 2], label='$h_z$', lw=1.5, color='C3')
    axes[2].axvline(10.0, color='k', ls='--', alpha=0.5)
    axes[2].set_xlabel('time [s]')
    axes[2].set_ylabel(r'$h_{rw}$ [N·m·s]')
    axes[2].legend(loc='upper right')
    axes[2].grid(True, alpha=0.3)

    fig.tight_layout()
    out = 'plots/week1_attitude_test.png'
    fig.savefig(out, bbox_inches='tight', dpi=110)
    print(f"\n   Plot saved: {out}")


if __name__ == "__main__":
    run_attitude_test()

"""
Symbolic derivation of the coupled orbit-attitude dynamics for a CubeSat.

State vector x ∈ R^16:
    r       (3)  position in ECI [m]
    v       (3)  velocity in ECI [m/s]
    q       (4)  attitude quaternion ECI->Body, scalar-first [q0, q1, q2, q3]
    omega   (3)  angular velocity in body frame [rad/s]
    h_rw    (3)  reaction wheel angular momentum in body frame [N*m*s]

Control vector u ∈ R^9:
    F_body  (3)  thrust in body frame [N]   -> rotated to ECI for translation
    tau_rw  (3)  wheel torque commanded on body [N*m]
    m_mtq   (3)  magnetic dipole in body frame [A*m^2]

Perturbations:
    - J2 (analytic)
    - Exponential atmospheric drag
    - Cannonball SRP (Sun direction frozen at vernal equinox for Week 1)

Outputs of this module:
    f_dyn(x, u, B_eci) : numeric R^16 -> R^16 continuous-time dynamics
    f_dyn_jac_x(...)   : Jacobian wrt state
    f_dyn_jac_u(...)   : Jacobian wrt control
"""
import numpy as np
import sympy as sp

from dynamics.constants import (
    MU_EARTH, R_EARTH, J2, RHO_REF, H_REF, H_SCALE,
    P_SOLAR, C_R, AU, SUN_DIR_ECI,
    MASS, J_INERTIA, A_DRAG, A_SRP, C_D,
)


# -------------------------------------------------------------------------
# Symbolic variable setup
# -------------------------------------------------------------------------
def build_symbolic_dynamics():
    """
    Build symbolic continuous-time dynamics xdot = f(x, u, B_eci).

    Returns
    -------
    dict with keys:
        x, u, B, xdot     : sympy symbols/expressions
        f_num             : lambdified R^(16+9+3) -> R^16
        f_jac_x_num       : lambdified Jacobian
        f_jac_u_num       : lambdified Jacobian
    """
    # -- state symbols ----------------------------------------------------
    rx, ry, rz = sp.symbols('rx ry rz', real=True)
    vx, vy, vz = sp.symbols('vx vy vz', real=True)
    q0, q1, q2, q3 = sp.symbols('q0 q1 q2 q3', real=True)
    wx, wy, wz = sp.symbols('wx wy wz', real=True)
    hx, hy, hz = sp.symbols('hx hy hz', real=True)

    r = sp.Matrix([rx, ry, rz])
    v = sp.Matrix([vx, vy, vz])
    q = sp.Matrix([q0, q1, q2, q3])
    w = sp.Matrix([wx, wy, wz])
    h = sp.Matrix([hx, hy, hz])
    x_sym = sp.Matrix([r, v, q, w, h])

    # -- control symbols --------------------------------------------------
    Fbx, Fby, Fbz = sp.symbols('Fbx Fby Fbz', real=True)
    tx, ty, tz = sp.symbols('tx ty tz', real=True)
    mx, my, mz = sp.symbols('mx my mz', real=True)
    F_body = sp.Matrix([Fbx, Fby, Fbz])
    tau_rw = sp.Matrix([tx, ty, tz])
    m_mtq = sp.Matrix([mx, my, mz])
    u_sym = sp.Matrix([F_body, tau_rw, m_mtq])

    # -- environmental input ---------------------------------------------
    Bx, By, Bz = sp.symbols('Bx By Bz', real=True)        # ECI magnetic field [T]
    B_eci = sp.Matrix([Bx, By, Bz])

    # -- DCM from quaternion (ECI -> Body), scalar-first ------------------
    # Markley & Crassidis Eq. (2.124)
    R_eci2body = sp.Matrix([
        [q0**2 + q1**2 - q2**2 - q3**2,   2*(q1*q2 + q0*q3),         2*(q1*q3 - q0*q2)],
        [2*(q1*q2 - q0*q3),               q0**2 - q1**2 + q2**2 - q3**2,  2*(q2*q3 + q0*q1)],
        [2*(q1*q3 + q0*q2),               2*(q2*q3 - q0*q1),         q0**2 - q1**2 - q2**2 + q3**2],
    ])
    R_body2eci = R_eci2body.T

    # =====================================================================
    # 1. Translational dynamics:  rdot = v ;  vdot = a_grav + a_J2 + a_drag + a_SRP + a_thrust
    # =====================================================================
    r_norm = sp.sqrt(rx**2 + ry**2 + rz**2)

    # Two-body gravity
    a_grav = -MU_EARTH * r / r_norm**3

    # J2 perturbation (Vallado Eq. 8-37)
    z_over_r = rz / r_norm
    j2_factor = -1.5 * J2 * MU_EARTH * R_EARTH**2 / r_norm**5
    a_J2 = sp.Matrix([
        j2_factor * rx * (1 - 5 * z_over_r**2),
        j2_factor * ry * (1 - 5 * z_over_r**2),
        j2_factor * rz * (3 - 5 * z_over_r**2),
    ])

    # Atmospheric drag — exponential model.
    # NOTE: ignoring Earth rotation in the relative-velocity for Week 1
    # (correction <2% at LEO; will add OMEGA_EARTH x r in Phase 2).
    altitude = r_norm - R_EARTH
    rho = RHO_REF * sp.exp(-(altitude - H_REF) / H_SCALE)
    v_norm = sp.sqrt(vx**2 + vy**2 + vz**2)
    a_drag = -0.5 * rho * C_D * A_DRAG / MASS * v_norm * v

    # Solar radiation pressure (cannonball, fixed Sun direction)
    s_hat = sp.Matrix([SUN_DIR_ECI[0], SUN_DIR_ECI[1], SUN_DIR_ECI[2]])
    a_SRP = -P_SOLAR * C_R * A_SRP / MASS * s_hat

    # Thrust: body-frame command rotated into ECI
    a_thrust = R_body2eci * F_body / MASS

    rdot = v
    vdot = a_grav + a_J2 + a_drag + a_SRP + a_thrust

    # =====================================================================
    # 2. Attitude kinematics — quaternion derivative
    #    qdot = 0.5 * Omega(omega) * q     (scalar-first convention)
    # =====================================================================
    Omega = sp.Matrix([
        [0,   -wx, -wy, -wz],
        [wx,   0,   wz, -wy],
        [wy,  -wz,  0,   wx],
        [wz,   wy, -wx,  0],
    ])
    qdot = sp.Rational(1, 2) * Omega * q

    # =====================================================================
    # 3. Rotational dynamics
    #    J wdot + omega x (J omega + h_rw) = tau_ext - tau_rw
    #    where tau_ext = magnetic torque = m x B_body  + (gravity gradient — neglected Week 1)
    # =====================================================================
    Jb = sp.Matrix(J_INERTIA)
    B_body = R_eci2body * B_eci
    tau_mag = m_mtq.cross(B_body)        # magnetic torque on body

    # angular momentum of body+wheels
    Jw_plus_h = Jb * w + h
    gyro_term = w.cross(Jw_plus_h)
    wdot = Jb.inv() * (tau_mag - tau_rw - gyro_term)

    # =====================================================================
    # 4. Reaction wheel momentum dynamics
    #    h_rw_dot = +tau_rw  (wheel accelerates by what it applies on body, sign convention)
    # =====================================================================
    h_rw_dot = tau_rw

    # =====================================================================
    # Assemble xdot
    # =====================================================================
    xdot = sp.Matrix([rdot, vdot, qdot, wdot, h_rw_dot])

    # -- Lambdify ---------------------------------------------------------
    args = list(x_sym) + list(u_sym) + list(B_eci)
    f_num = sp.lambdify(args, sp.flatten(xdot), 'numpy')

    # Jacobians (used by NMPC in Week 2; we build them now to verify they exist)
    print("[symbolic] Computing Jacobian wrt state (this takes ~10 s)...")
    Jx = xdot.jacobian(x_sym)
    print("[symbolic] Computing Jacobian wrt control...")
    Ju = xdot.jacobian(u_sym)

    f_jac_x_num = sp.lambdify(args, Jx, 'numpy')
    f_jac_u_num = sp.lambdify(args, Ju, 'numpy')

    return {
        'x_sym': x_sym, 'u_sym': u_sym, 'B_sym': B_eci,
        'xdot_sym': xdot,
        'f_num': f_num,
        'f_jac_x_num': f_jac_x_num,
        'f_jac_u_num': f_jac_u_num,
    }


# Build once at import — caches the (somewhat expensive) sympy work.
_DYN = None
def get_dynamics():
    global _DYN
    if _DYN is None:
        _DYN = build_symbolic_dynamics()
    return _DYN


def f_dyn(x, u, B_eci):
    """Numeric continuous-time dynamics. Returns ndarray (16,)."""
    d = get_dynamics()
    args = list(x) + list(u) + list(B_eci)
    return np.array(d['f_num'](*args), dtype=float)


if __name__ == "__main__":
    # Quick smoke test when run directly.
    from dynamics.constants import initial_circular_state
    print("Building symbolic dynamics...")
    d = get_dynamics()
    x0 = initial_circular_state()
    u0 = np.zeros(9)
    B0 = np.array([0.0, 0.0, 30e-6])    # ~30 microtesla nominal
    xd = f_dyn(x0, u0, B0)
    print(f"Smoke test xdot = {xd}")
    print("OK.")

"""
Physical constants and CubeSat parameters.
SI units throughout (meters, seconds, kilograms, radians).
"""
import numpy as np

# =========================================================================
# Earth gravitational and geometric constants (WGS-84 / EGM-96 J2)
# =========================================================================
MU_EARTH = 3.986004418e14       # [m^3/s^2] standard gravitational parameter
R_EARTH = 6378.137e3            # [m] equatorial radius
J2 = 1.08262668e-3              # [-] zonal harmonic coefficient
OMEGA_EARTH = 7.2921159e-5      # [rad/s] Earth rotation rate

# =========================================================================
# Atmospheric model (simple exponential — refined to NRLMSISE-00 in Phase 2)
# =========================================================================
# Reference: USSA-76 / Vallado Table 8-4 at 500 km
RHO_REF = 6.967e-13             # [kg/m^3] reference density at h_ref
H_REF = 500e3                   # [m] reference altitude
H_SCALE = 63.822e3              # [m] scale height at ~500 km

# =========================================================================
# Solar radiation pressure (cannonball model)
# =========================================================================
P_SOLAR = 4.56e-6               # [N/m^2] solar pressure at 1 AU
C_R = 1.5                       # [-] reflectivity coefficient (1=absorb, 2=mirror)
AU = 1.495978707e11             # [m] astronomical unit

# Sun direction in ECI — for Week 1 we fix it; Phase 2 will use ephemeris
SUN_DIR_ECI = np.array([1.0, 0.0, 0.0])  # [-] simplified vernal-equinox direction

# =========================================================================
# Spacecraft parameters — 6U CubeSat (representative)
# =========================================================================
MASS = 8.0                      # [kg] dry mass
J_INERTIA = np.diag([0.05, 0.05, 0.02])  # [kg*m^2] body-frame inertia
A_DRAG = 0.06                   # [m^2] drag reference area (broadside 6U)
A_SRP = 0.06                    # [m^2] SRP reference area
C_D = 2.2                       # [-] drag coefficient (typical free-molecular)

# Reaction wheel array (3 orthogonal wheels along body axes)
J_RW = 1.0e-5                   # [kg*m^2] each wheel inertia
RW_SPEED_MAX = 6000 * 2*np.pi/60   # [rad/s] = 628.32 rad/s
RW_TORQUE_MAX = 5.0e-3          # [N*m] per wheel

# Magnetic torquer
DIPOLE_MAX = 0.2                # [A*m^2] per axis

# Thruster (3-axis cold-gas, body-fixed)
THRUST_MAX = 1.0e-3             # [N] per axis  (1 mN, typical CubeSat cold gas)

# =========================================================================
# Reference orbit — 500 km circular, ISS-like inclination
# =========================================================================
ALT_REF = 500e3                 # [m]
A_ORBIT = R_EARTH + ALT_REF     # [m] semi-major axis
INC_REF = np.deg2rad(51.6)      # [rad] inclination

# Initial state convenience: circular orbit in equatorial plane (simplest sanity)
# Phase 2 promotes this to a true ISS-like inclined orbit.
def initial_circular_state():
    """Return [r(3), v(3), q(4), omega(3), h_rw(3)] = 16-state with wheels."""
    r0 = np.array([A_ORBIT, 0.0, 0.0])                    # [m]
    v_circ = np.sqrt(MU_EARTH / A_ORBIT)
    v0 = np.array([0.0, v_circ * np.cos(INC_REF), v_circ * np.sin(INC_REF)])
    q0 = np.array([1.0, 0.0, 0.0, 0.0])                   # identity quaternion (scalar-first)
    w0 = np.array([0.0, 0.0, 0.0])                        # initially detumbled
    h_rw0 = np.array([0.0, 0.0, 0.0])                     # wheels at zero
    return np.concatenate([r0, v0, q0, w0, h_rw0])

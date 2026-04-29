# CubeSat NMPC — Coupled Orbit-Attitude Control

Companion code for the paper:

> **Nonlinear Model Predictive Control for Coupled Orbit-Attitude Maneuvering of Underactuated CubeSats with Reaction Wheel Desaturation**
> Target: AIAA SciTech 2027 (abstract due 27 May 2026)

---

## Status

| Phase | Milestone | Status |
|-------|-----------|--------|
| Week 1 | Symbolic dynamics + RK4 propagator + verification | ✅ done |
| Week 2 | CasADi NMPC + IPOPT closed loop | ⏳ next |
| Week 3 | PD+LQR baseline + comparison study | — |
| Week 4 | Extended abstract draft + ScholarOne submission | — |

## Repo layout
```
cubesat-nmpc/
├── dynamics/
│   ├── constants.py      ← all physical/sat parameters (single source of truth)
│   └── symbolic.py       ← sympy derivation of f(x,u,B); lambdified to numpy
├── sim/
│   └── propagate.py      ← RK4 step + orbit propagator + IGRF dipole field
├── plots/
│   ├── verify.py         ← Week-1 verification harness (run me!)
│   └── week1_verification.png
├── tests/
│   └── test_dynamics.py  ← 7 unit tests
└── paper/                ← extended abstract LaTeX (Week 4)
```

## State and control vectors
**State** `x ∈ ℝ¹⁶`:
- `r ∈ ℝ³` ECI position [m]
- `v ∈ ℝ³` ECI velocity [m/s]
- `q ∈ ℝ⁴` attitude quaternion ECI→Body, scalar-first
- `ω ∈ ℝ³` body-frame angular velocity [rad/s]
- `h_rw ∈ ℝ³` reaction-wheel angular momentum [N·m·s]

**Control** `u ∈ ℝ⁹`:
- `F_body ∈ ℝ³` thrust in body frame [N], rotated to ECI for translation
- `τ_rw ∈ ℝ³` wheel torque commands [N·m]
- `m ∈ ℝ³` magnetic dipole [A·m²]

**Perturbations:** Two-body gravity + J2 + exponential-atmosphere drag + cannonball SRP. (Phase 2 will replace exponential atmosphere with NRLMSISE-00 and add full IGRF-13 magnetic field model.)

## How to run

```bash
# Verify the dynamics (regenerates the Week-1 plot):
python -m plots.verify

# Run unit tests:
python -m tests.test_dynamics
```

## Week-1 verification results

| Check | Target | Result |
|-------|--------|--------|
| Orbit radius band over 1 orbit | < 0.5 % | **0.165 %** ✓ |
| Quaternion unit-norm drift | < 1e-6 | **2.2e-16** ✓ |
| Specific orbital energy spread (twice-per-orbit J2 signature) | informational | 0.17 % |
| Unit tests | all pass | **7/7** ✓ |

## Design notes worth capturing for the paper

1. **Quaternion convention:** scalar-first `[q0, q1, q2, q3]`, ECI→Body, Markley & Crassidis Eq. (2.124). Renormalized after every RK4 step (drift was machine-epsilon already, but renormalization is cheap insurance for long propagations).
2. **Why 1.35% closure with perturbations active is correct:** J2 causes nodal regression (~5°/day at 500 km, 51.6° inclination) so the orbit plane is rotating in ECI — the satellite cannot return to the *same* inertial position after one Keplerian period. The right metric is the radius band, not position closure.
3. **Why hand-rolled RK4:** matches what CasADi will use inside the multiple-shooting NMPC formulation in Week 2 — same integrator structure, deterministic step size, no adaptive surprises during NMPC convergence sweeps.
4. **Inertia tensor `J = diag([0.05, 0.05, 0.02])`:** representative of a 6U CubeSat with elongated z-axis; gives a meaningful underactuated coupling structure for the slew dynamics.

## Next steps (Week 2)

1. Reformulate `f_dyn` directly in CasADi `SX` symbolic graph (avoids round-trip through sympy → numpy).
2. Multiple-shooting with `N=20`, `Δt=10 s` → 200 s lookahead.
3. Cost: position tracking + attitude vector-part error + wheel-speed regularization + control effort.
4. Constraints: `‖ω_rw‖ ≤ 6000 RPM`, wheel torque saturation, thrust limits, magnetic dipole limits, dynamics defects.
5. Closed-loop driver: solve → apply `u[0]` → propagate plant 10 s → resolve.
6. Test scenario: 30° body slew + 1 m/s ΔV burn, verify IPOPT converges in < 5 s wall-clock.

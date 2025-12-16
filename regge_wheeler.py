import numpy as np
from scipy.integrate import solve_ivp

def tortoise(r, M):
    return r + 2*M*np.log(r/(2*M) - 1)

def V_l(r, l, M):
    f = 1 - 2*M/r
    return f * (l*(l+1)/r**2 + 2*M/r**3)

def regge_wheeler_rhs(r, y, omega, l, M):
    # y = [R, dR/dr]
    R, dR = y
    f = 1 - 2*M/r
    d2R = -(omega**2 / f**2 - V_l(r,l,M)/f) * R \
          - (2*M/(r*(r-2*M))) * dR
    return [dR, d2R]

def solve_mode(omega, l, M, r_eval):
    r0 = 2*M * 1.0001   # just outside horizon
    rmax = max(r_eval) * 1.05

    # ingoing near-horizon BC
    k = omega
    R0 = np.exp(-1j * k * tortoise(r0, M))
    dR0 = -1j * k / (1 - 2*M/r0) * R0

    sol = solve_ivp(
        regge_wheeler_rhs,
        (r0, rmax),
        [R0, dR0],
        args=(omega, l, M),
        t_eval=r_eval,
        rtol=1e-6,
        atol=1e-9
    )

    return sol.y[0]

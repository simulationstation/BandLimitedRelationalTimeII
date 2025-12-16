import numpy as np
from regge_wheeler import solve_mode

def local_spectral_density(r, omega_grid, M, l_max=20):
    J = np.zeros_like(omega_grid)
    r_eval = np.array([r])  # solve_mode expects an array of r values

    for l in range(l_max+1):
        weight = (2*l + 1) / (4*np.pi)

        for i, omega in enumerate(omega_grid):
            R_vals = solve_mode(omega, l, M, r_eval)
            if R_vals is not None and len(R_vals) > 0:
                J[i] += weight * np.abs(R_vals[0])**2 / (4*np.pi * omega * r**2)

    return J

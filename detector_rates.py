import numpy as np

def redshift(r, M):
    return np.sqrt(1 - 2*M/r)

def occupation_number(omega, beta_H):
    return 1 / (np.exp(beta_H * omega) - 1)

def transition_rates(J, omega_grid, r, Omega, M, beta_H, lam=1.0):
    g = redshift(r, M)
    omega_eff = g * Omega

    # interpolate J(omega)
    J_eff = np.interp(omega_eff, omega_grid, J)

    n = occupation_number(omega_eff, beta_H)

    Gamma_down = 2*np.pi * lam**2 * g * J_eff * (1 + n)
    Gamma_up   = 2*np.pi * lam**2 * g * J_eff * n

    return Gamma_down, Gamma_up

def beta_effective(Gd, Gu, Omega):
    return (1/Omega) * np.log(Gd / Gu)

import numpy as np
import matplotlib.pyplot as plt
from detector_rates import transition_rates, redshift

# PARAMETERS (do NOT tune these)
M = 1.0
beta_H = 8*np.pi*M
Omega_list = [0.5, 1.0, 2.0]   # detector gaps
radii = np.linspace(2.2, 10.0, 8)
t_max = 50.0
dt = 0.01

def non_markovianity_measure(r, Omega, J, omega_grid):
    g = redshift(r, M)
    times = np.arange(0, t_max, dt)
    gamma_t = []

    for t in times:
        # map coordinate time to proper time
        tau = g * t

        # instantaneous rates (adiabatic limit)
        Gd, Gu = transition_rates(
            J, omega_grid, r, Omega, M, beta_H
        )

        # effective decay rate entering generator
        gamma = Gd + Gu
        gamma_t.append(gamma)

    gamma_t = np.array(gamma_t)

    # CP-divisibility violation if gamma_t < 0 (never expected here)
    nm = np.trapz(np.maximum(0, -gamma_t), times)
    return nm

# MAIN LOOP
results = []

for r in radii:
    print(f"\nRadius r={r:.2f}")
    from spectral_density import local_spectral_density
    omega_grid = np.linspace(0.01, 5.0, 120)
    J = local_spectral_density(r, omega_grid, M, l_max=15)

    for Omega in Omega_list:
        N = non_markovianity_measure(r, Omega, J, omega_grid)
        print(f"  Omega={Omega:.2f} | Non-Markovianity={N:.6e}")
        results.append((r, Omega, N))

# PLOT
plt.figure()
for Omega in Omega_list:
    rs = [x[0] for x in results if x[1]==Omega]
    Ns = [x[2] for x in results if x[1]==Omega]
    plt.plot(rs, Ns, 'o-', label=f'Omega={Omega}')

plt.xlabel("r")
plt.ylabel("Non-Markovianity measure N")
plt.title("Geometry vs Detector Dependence Test")
plt.legend()
plt.savefig("non_markovianity_test.png", dpi=150)
print(f"\nPlot saved to non_markovianity_test.png")

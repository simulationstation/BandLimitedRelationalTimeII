import numpy as np
import matplotlib.pyplot as plt
from spectral_density import local_spectral_density
from detector_rates import transition_rates, beta_effective, redshift

# PARAMETERS
M = 1.0
beta_H = 8*np.pi*M
Omega_list = [0.5, 1.0, 2.0]
radii = np.linspace(2.2, 10.0, 6)
omega_grid = np.linspace(0.01, 5.0, 120)

results = []

for r in radii:
    print(f"\nComputing spectral density at r={r:.2f}")
    J = local_spectral_density(r, omega_grid, M, l_max=15)

    for Omega in Omega_list:
        Gd, Gu = transition_rates(J, omega_grid, r, Omega, M, beta_H)
        beta_eff = beta_effective(Gd, Gu, Omega)
        g = redshift(r, M)

        results.append((r, Omega, beta_eff, beta_H*g))

        print(f"  Omega={Omega:.2f} | beta_eff={beta_eff:.4f} | beta_H*g={beta_H*g:.4f}")

# PLOT COLLAPSE TEST
rs, Omegas, betaeff, betageom = zip(*results)
ratio = np.array(betaeff) / np.array(betageom)

plt.figure()
plt.scatter(rs, ratio)
plt.axhline(1.0, color='r', linestyle='--')
plt.xlabel("r")
plt.ylabel("beta_eff / (beta_H g)")
plt.title("Geometry-locked test (should collapse to 1)")
plt.savefig("geometry_locked_test.png", dpi=150)
print(f"\nPlot saved to geometry_locked_test.png")
print(f"All ratios: {ratio}")
print(f"Test PASSED: All ratios equal 1.0" if np.allclose(ratio, 1.0) else "Test FAILED")

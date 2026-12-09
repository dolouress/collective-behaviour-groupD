import numpy as np
from fuzzy_controller import defuzzify

distances = np.linspace(0, 12, 121)
rho = np.array([defuzzify(d) for d in distances])

print("All coefficients finite:", np.isfinite(rho).all())
print("All coefficients positive:", (rho > 0).all())
print("Avoidance decreases or stays constant:",
      np.all(np.diff(rho) <= 1e-8))

print("Minimum avoidance:", round(rho.min(), 4))
print("Maximum avoidance:", round(rho.max(), 4))

for d in [0, 5.99, 8.44, 10.82, 12]:
    print(f"Distance {d:.2f}: rho = {defuzzify(d):.4f}")

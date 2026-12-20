import numpy as np
from fuzzy_extended import defuzzify_extended, fuzzify_dog_distance, \
    fuzzify_centre_distance, fuzzify_neighbours, fuzzify_avoidance

print("=== Monotonicity in d_dog (other inputs neutral) ===")
ds = np.linspace(0, 12, 121)
rhos = np.array([defuzzify_extended(d, 3.0, 2.0) for d in ds])
print("All finite:", np.isfinite(rhos).all())
print("All positive:", (rhos > 0).all())
print("Non-increasing in d_dog:", np.all(np.diff(rhos) <= 1e-8))
print("rho(0) =", round(rhos[0], 3), " rho(12) =", round(rhos[-1], 3))

print("\n=== Membership sums ===")
for d in [0, 3, 6, 8, 10, 12]:
    n, m, f = fuzzify_dog_distance(d)
    print(f"d_dog={d:5.1f}: near={n:.2f} medium={m:.2f} far={f:.2f} sum={n+m+f:.2f}")
for dc in [0, 1, 2, 3, 4, 5, 8]:
    e, m, c = fuzzify_centre_distance(dc)
    print(f"d_centre={dc:5.1f}: edge={e:.2f} middle={m:.2f} core={c:.2f} sum={e+m+c:.2f}")
for n in [0, 1, 2, 3, 4, 6, 10]:
    i, f, m = fuzzify_neighbours(n)
    print(f"n_neigh={n:3d}: isolated={i:.2f} few={f:.2f} many={m:.2f} sum={i+f+m:.2f}")

print("\n=== Rule coverage (should not all be zero) ===")
for d in [0, 3, 6, 8, 10, 12]:
    for dc in [0.5, 2.0, 4.0]:
        for nn in [0, 2, 5]:
            r = defuzzify_extended(d, dc, nn)
            assert np.isfinite(r), f"non-finite at {d},{dc},{nn}"
print("All combos finite: OK")

print("\n=== Edge cases ===")
for args in [(0, 0, 0), (12, 0, 0), (30, 0, 0), (0, 0, 14), (12, 10, 14)]:
    r = defuzzify_extended(*args)
    print(f"defuzzify_extended{args} = {r:.4f}")
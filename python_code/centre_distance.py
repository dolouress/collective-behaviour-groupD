import numpy as np

d = np.load("scenario_a_m3.npz")   # ili scenario_a_m3.npz
pos_s = d["pos_s"]            # (N, 2, T, R)

# transponuj u (R, T, N, 2) za lakše računanje
s = np.transpose(pos_s, (3, 2, 0, 1))
centre = s.mean(axis=2, keepdims=True)         # (R, T, 1, 2)
d_centre = np.linalg.norm(s - centre, axis=3)  # (R, T, N)

vals = d_centre.ravel()
vals = vals[np.isfinite(vals)]
print("10/25/50/75/90 percentiles:", np.percentile(vals, [10, 25, 50, 75, 90]).round(2))
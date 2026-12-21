import numpy as np
import fuzzy_extended
from simulation import simulate

# bp1: 20/50/80
fuzzy_extended.DOG_BREAKS = (6.8, 8.43, 10.11)
result = simulate(runs=300, seed=42, scenario="F")
np.savez_compressed("fuzzy_f_bp1_300.npz", **result)
print("Saved fuzzy_f_bp1_300.npz")

# bp2: 5/50/95
fuzzy_extended.DOG_BREAKS = (5.23, 8.43, 11.25)
result = simulate(runs=300, seed=42, scenario="F")
np.savez_compressed("fuzzy_f_bp2_300.npz", **result)
print("Saved fuzzy_f_bp2_300.npz")
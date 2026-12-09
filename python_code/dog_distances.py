import numpy as np
import matplotlib.pyplot as plt

d = np.load("baseline.npz")
dist = d["dog_dist"]
dist = dist[np.isfinite(dist)]
inside = dist[dist <= 12]

print(f"{inside.size / dist.size:.1%} of sheep-steps have the dog within 12")
print("10/25/50/75/90% quantiles:", np.percentile(inside, [10, 25, 50, 75, 90]).round(2))

plt.hist(inside, bins=np.arange(0, 12.25, 0.25), density=True)
plt.xlabel("Sheep-dog distance (dog within 12)")
plt.ylabel("PDF")
plt.savefig("fuzzy_analysis/dog_distance_hist.png", dpi=150)
print("Saved dog_distance_hist.png")
import numpy as np
from fuzzy_controller import defuzzify

data = np.load("baseline.npz")
dist = data["dog_dist"]
dist = dist[np.isfinite(dist)]
inside = dist[dist <= 12]

grid = np.linspace(0, 12, 1201)
table = np.array([defuzzify(x) for x in grid])

def average_strength(factor):
    perceived = np.minimum(inside * factor, 12)
    return np.interp(perceived, grid, table).mean()

fearful = 0.8
for bold in np.arange(1.0, 1.51, 0.05):
    mean = (5*average_strength(fearful) + 4*average_strength(1.0) + 5*average_strength(bold)) / 14
    print(round(bold, 2), round(mean, 3))

c = np.load("scenario_c.npz")
d = c["dog_dist"]
s = np.broadcast_to(c["sensitivity"][:, None, :], d.shape)
ok = np.isfinite(d) & (d <= 12)
strength = np.interp(np.minimum(d[ok]*s[ok], 12), grid, table)
print("scenario C, real average:", round(strength.mean(), 3))

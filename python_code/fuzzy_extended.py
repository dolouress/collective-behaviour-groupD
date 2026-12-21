import numpy as np


def triangular(x, a, b, c):
    if x <= a or x >= c:
        return 0.0
    if x <= b:
        return (x - a) / (b - a)
    return (c - x) / (c - b)


def trapezoidal(x, a, b, c, d):
    if x < a or x > d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if x < b:
        return (x - a) / (b - a)
    return (d - x) / (d - c)


# dog distance breakpoints (10/50/90 percentiles)
DOG_BREAKS = (5.99, 8.44, 10.82)
# DOG_BREAKS = (6.8, 8.43, 10.11)   # 20/50/80
# DOG_BREAKS = (5.23, 8.43, 11.25)  # 5/50/95


def fuzzify_dog_distance(d):
    near   = trapezoidal(d, 0.0, 0.0, DOG_BREAKS[0], DOG_BREAKS[1])
    medium = triangular(d, DOG_BREAKS[0], DOG_BREAKS[1], DOG_BREAKS[2])
    far    = trapezoidal(d, DOG_BREAKS[1], DOG_BREAKS[2], 100.0, 100.0)
    return near, medium, far


# centre distance breakpoints (10/50/90 percentiles from baseline)
CENTRE_BREAKS = (1.16, 2.88, 5.47)


def fuzzify_centre_distance(dc):
    core   = trapezoidal(dc, 0.0, 0.0, CENTRE_BREAKS[0], CENTRE_BREAKS[1])
    middle = triangular(dc, CENTRE_BREAKS[0], CENTRE_BREAKS[1], CENTRE_BREAKS[2])
    edge   = trapezoidal(dc, CENTRE_BREAKS[1], CENTRE_BREAKS[2], 100.0, 100.0)
    return edge, middle, core


def fuzzify_neighbours(n):
    isolated = trapezoidal(n, 0.0, 0.0, 0.5, 1.5)
    few      = triangular(n, 0.0, 2.0, 4.0)
    many     = trapezoidal(n, 2.0, 4.0, 14.0, 14.0)
    return isolated, few, many


def fuzzify_avoidance(rho):
    weak     = trapezoidal(rho, 0.0, 0.0, 0.5, 1.0)
    moderate = triangular(rho, 0.5, 1.0, 1.5)
    strong   = trapezoidal(rho, 1.0, 1.5, 2.0, 2.0)
    return weak, moderate, strong


def evaluate_rules_extended(d_dog, d_centre, n_neigh):
    near, medium, far = fuzzify_dog_distance(d_dog)
    edge, middle, core = fuzzify_centre_distance(d_centre)
    isolated, few, many = fuzzify_neighbours(n_neigh)

    r1  = min(near,   edge,   isolated)
    r2  = min(near,   edge,   many)
    r3  = min(near,   core,   many)
    r4  = min(near,   core,   isolated)
    r5  = min(medium, edge,   isolated)
    r6  = min(medium, edge,   many)
    r7  = min(medium, core,   many)
    r8  = min(medium, core,   isolated)
    r9  = far
    r10 = min(near,   middle, isolated)
    r11 = min(near,   middle, many)
    r12 = min(near,   middle, few)

    strong   = max(r1, r2, r4, r10, r12)
    moderate = max(r3, r5, r6, r8, r11)
    weak     = max(r7, r9)

    return strong, moderate, weak


def aggregate_rules_extended(d_dog, d_centre, n_neigh, rho_values):
    strong, moderate, weak = evaluate_rules_extended(d_dog, d_centre, n_neigh)
    aggregated = []
    for rho in rho_values:
        weak_mu, moderate_mu, strong_mu = fuzzify_avoidance(rho)
        weak_clipped     = min(weak, weak_mu)
        moderate_clipped = min(moderate, moderate_mu)
        strong_clipped   = min(strong, strong_mu)
        aggregated.append(max(weak_clipped, moderate_clipped, strong_clipped))
    return np.array(aggregated)


def defuzzify_extended(d_dog, d_centre, n_neigh):
    rho_values = np.linspace(0.0, 2.0, 201)
    aggregated = aggregate_rules_extended(d_dog, d_centre, n_neigh, rho_values)
    numerator = np.trapezoid(rho_values * aggregated, rho_values)
    denominator = np.trapezoid(aggregated, rho_values)
    if denominator == 0:
        return 0.5
    return numerator / denominator


def rho_dog_centre(d_dog, d_centre, n_neigh):
    # config D: dog distance + flock position
    return defuzzify_extended(d_dog, d_centre, 2.0)


def rho_dog_neighbours(d_dog, d_centre, n_neigh):
    # config E: dog distance + neighbours
    return defuzzify_extended(d_dog, 3.0, n_neigh)


def rho_all_three(d_dog, d_centre, n_neigh):
    # config F: all three inputs
    return defuzzify_extended(d_dog, d_centre, n_neigh)
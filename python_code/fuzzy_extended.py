"""
Extended Mamdani fuzzy controller with three inputs:
  1. distance to dog        (near / medium / far)
  2. distance to flock centre (edge / middle / core)
  3. number of nearby sheep (isolated / few / many)

Output: avoidance intensity rho on [0, 2]
         (weak / moderate / strong)

The 1-input controller in fuzzy_controller.py is left untouched so
scenario B keeps working. This module is used by scenarios D, E, F, G.
"""

import numpy as np


# ---------------------------------------------------------------------------
# Membership functions (same shapes as fuzzy_controller.py)
# ---------------------------------------------------------------------------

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


# ---------------------------------------------------------------------------
# Input 1: distance to dog  (breakpoints from Ana's dog_distances.py)
#   10th percentile = 5.99, 50th = 8.44, 90th = 10.82
# ---------------------------------------------------------------------------

DOG_BREAKS = (5.99, 8.44, 10.82)   # default: 10/50/90
# DOG_BREAKS = (6.8, 8.43, 10.11)   # 20/50/80
# DOG_BREAKS = (5.23, 8.43, 11.25)   # 5/50/95

def fuzzify_dog_distance(d):
    near   = trapezoidal(d, 0.0, 0.0, DOG_BREAKS[0], DOG_BREAKS[1])
    medium = triangular(d, DOG_BREAKS[0], DOG_BREAKS[1], DOG_BREAKS[2])
    far    = trapezoidal(d, DOG_BREAKS[1], DOG_BREAKS[2], 100.0, 100.0)
    return near, medium, far


# ---------------------------------------------------------------------------
# Input 2: distance to flock centre
#   Breakpoints are placeholders — replace after running
#   percentile analysis on baseline (see section 5 below).
#   Defaults chosen so they are reasonable for N=14, rad_rep_s=2.
# ---------------------------------------------------------------------------

# 10th / 50th / 90th percentiles of d_centre in baseline (scenario_a_m3.npz)
CENTRE_BREAKS = (1.16, 2.88, 5.47)

def fuzzify_centre_distance(dc):
    """
    dc = distance from sheep to flock centre.

    core   : dc <= 1.16  (10th percentile)
    middle : triangle centred at 2.88 (median)
    edge   : dc >= 5.47  (90th percentile)
    """
    core   = trapezoidal(dc, 0.0, 0.0, CENTRE_BREAKS[0], CENTRE_BREAKS[1])
    middle = triangular(dc, CENTRE_BREAKS[0], CENTRE_BREAKS[1], CENTRE_BREAKS[2])
    edge = trapezoidal(dc, CENTRE_BREAKS[1], CENTRE_BREAKS[2], 100.0, 100.0) # ili 10 i 10
    return edge, middle, core


# ---------------------------------------------------------------------------
# Input 3: number of nearby sheep (inside rad_rep_s = 2.0)
# ---------------------------------------------------------------------------

def fuzzify_neighbours(n):
    isolated = trapezoidal(n, 0.0, 0.0, 0.5, 1.5)
    few      = triangular(n, 0.0, 2.0, 4.0)     # počinje od 0, ne od 0.5
    many     = trapezoidal(n, 2.0, 4.0, 14.0, 14.0)
    return isolated, few, many


# ---------------------------------------------------------------------------
# Output: avoidance intensity rho on [0, 2]  (same as fuzzy_controller.py)
# ---------------------------------------------------------------------------

def fuzzify_avoidance(rho):
    weak     = trapezoidal(rho, 0.0, 0.0, 0.5, 1.0)
    moderate = triangular(rho, 0.5, 1.0, 1.5)
    strong   = trapezoidal(rho, 1.0, 1.5, 2.0, 2.0)
    return weak, moderate, strong


# ---------------------------------------------------------------------------
# Rule base (9 rules, Mamdani: min implication, max aggregation)
#
#   d_dog   d_centre   n_neigh    ->  rho
#   near    edge       isolated   ->  strong
#   near    edge       many       ->  strong
#   near    core       many       ->  moderate
#   near    core       isolated   ->  strong
#   medium  edge       isolated   ->  moderate
#   medium  edge       many       ->  moderate
#   medium  core       many       ->  weak
#   medium  core       isolated   ->  moderate
#   far     *          *          ->  weak
# ---------------------------------------------------------------------------

def evaluate_rules_extended(d_dog, d_centre, n_neigh):
    near, medium, far = fuzzify_dog_distance(d_dog)
    edge, middle, core = fuzzify_centre_distance(d_centre)
    isolated, few, many = fuzzify_neighbours(n_neigh)

    # firing strengths (min over inputs of each rule)
    r1 = min(near,   edge, isolated)   # near + edge + isolated -> strong
    r2 = min(near,   edge, many)       # near + edge + many     -> strong
    r3 = min(near,   core, many)       # near + core + many     -> moderate
    r4 = min(near,   core, isolated)   # near + core + isolated -> strong
    r5 = min(medium, edge, isolated)   # medium + edge + isolated -> moderate
    r6 = min(medium, edge, many)       # medium + edge + many     -> moderate
    r7 = min(medium, core, many)       # medium + core + many     -> weak
    r8 = min(medium, core, isolated)   # medium + core + isolated -> moderate
    r9 = far                           # far + anything -> weak
    r10 = min(near, middle, isolated)   # near + middle + isolated -> strong
    r11 = min(near, middle, many)       # near + middle + many -> moderate
    r12 = min(near, middle, few)        # near + middle + few -> strong

    # max aggregation per output term
    strong   = max(r1, r2, r4, r10, r12)
    moderate = max(r3, r5, r6, r8, r11)
    weak     = max(r7, r9)

    return strong, moderate, weak


# ---------------------------------------------------------------------------
# Defuzzification (centroid)
# ---------------------------------------------------------------------------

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
        # nothing fired -> safest is weak avoidance
        return 0.5
    return numerator / denominator


# ---------------------------------------------------------------------------
# Convenience wrappers for the 4 controller configurations
# ---------------------------------------------------------------------------

def rho_dog_centre(d_dog, d_centre, n_neigh):
    """Config D: dog distance + flock position."""
    _, _, _ = fuzzify_neighbours(n_neigh)
    # average neighbours into 'few' so it does not distort the rule base
    return defuzzify_extended(d_dog, d_centre, 2.0)


def rho_dog_neighbours(d_dog, d_centre, n_neigh):
    """Config E: dog distance + neighbours."""
    return defuzzify_extended(d_dog, 3.0, n_neigh)


def rho_all_three(d_dog, d_centre, n_neigh):
    """Config F: all three inputs."""
    return defuzzify_extended(d_dog, d_centre, n_neigh)
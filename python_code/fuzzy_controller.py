import numpy as np
import matplotlib.pyplot as plt

def triangular(x, a, b, c):
    if x <= a or x >= c:
        return 0.0
    if x <= b:
        return (x - a)/(b - a)
    return (c - x)/(c - b)

def trapezoidal(x, a, b, c, d):
    if x < a or x > d:
        return 0.0
    if b <= x <= c:
        return 1.0
    if x < b:
        return (x - a)/(b - a)
    return (d - x)/(d - c)

def fuzzify_distance(distance):
    near = trapezoidal(distance, 0, 0, 5.99, 8.44)
    medium = triangular(distance, 5.99, 8.44, 10.82)
    far = trapezoidal(distance, 8.44, 10.82, 12, 12)
    return near, medium, far

def evaluate_rules(distance):
    near, medium, far = fuzzify_distance(distance)
    strong = near
    moderate = medium
    weak = far
    return strong, moderate, weak

def fuzzify_avoidance(rho):
    weak = trapezoidal(rho, 0, 0, 0.5, 1.0)
    moderate = triangular(rho, 0.5, 1.0, 1.5)
    strong = trapezoidal(rho, 1.0, 1.5, 2.0, 2.0)
    return weak, moderate, strong

def aggregate_rules(distance, rho_values):
    strong, moderate, weak = evaluate_rules(distance)

    aggregated = []

    for rho in rho_values:
        weak_mu, moderate_mu, strong_mu = fuzzify_avoidance(rho)

        weak_clipped = min(weak, weak_mu)
        moderate_clipped = min(moderate, moderate_mu)
        strong_clipped = min(strong, strong_mu)

        aggregated.append(
            max(weak_clipped, moderate_clipped, strong_clipped)
        )

    return np.array(aggregated)

def defuzzify(distance):
    rho_values = np.linspace(0, 2, 201)
    aggregated = aggregate_rules(distance, rho_values)
    numerator = np.trapezoid(
        rho_values * aggregated, rho_values
    )
    denominator = np.trapezoid(
        aggregated, rho_values
    )
    if denominator == 0:
        raise ValueError("No fuzzy rules activated")

    return numerator/denominator


if __name__ == "__main__":
    distances = np.linspace(0, 12, 200)
    near = [fuzzify_distance(d)[0] for d in distances]
    medium = [fuzzify_distance(d)[1] for d in distances]
    far = [fuzzify_distance(d)[2] for d in distances]

    plt.plot(distances, near, label = "Near")
    plt.plot(distances, medium, label = "Medium")
    plt.plot(distances, far, label = "Far")
    plt.xlabel("Dog-sheep distance")
    plt.ylabel("Membership degree")
    plt.title("Fuzzy distance membership functions")
    plt.legend()
    plt.grid(alpha = 0.3)
    plt.savefig("fuzzy_analysis/fuzzy_membership_functions.png", dpi=150)
    plt.show()

    print("\nRule evaluation:")
    for distance in [3, 6, 8, 10, 12]:
        strong, moderate, weak = evaluate_rules(distance)
        print(
            f"Distance {distance}: "
            f"Strong={strong:.2f}, "
            f"Moderate={moderate:.2f}, "
            f"Weak={weak:.2f}"
        )

    rho_values = np.linspace(0, 2, 201)
    aggregated = aggregate_rules(6, rho_values)
    plt.figure()
    plt.plot(rho_values, aggregated, label="Aggregated output")
    plt.xlabel("Avoidance coefficient")
    plt.ylabel("Membership degree")
    plt.title("Mamdani aggregation - dog distance = 6")
    plt.ylim(0, 1.05)
    plt.grid(alpha=0.3)
    plt.legend()
    plt.savefig("fuzzy_analysis/fuzzy_aggregation.png", dpi=150)
    plt.show()

    #final check
    print("\nDefuzzification results:")

    for distance in [3, 6, 8, 10, 12]:
        rho = defuzzify(distance)
        print(f"Dog distance {distance}: rho = {rho:.3f}")



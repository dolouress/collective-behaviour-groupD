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
    near = trapezoidal(distance, 0, 0, 5, 8)
    medium = triangular(distance, 5, 8, 11)
    far = trapezoidal(distance, 8, 11, 12, 12)
    return near, medium, far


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

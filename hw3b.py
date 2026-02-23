# hw3b.py
# This code is my own work. I used ChatGPT for guidance on structure and formatting.

import math
import NumericalMethods as NM


def t_pdf(args):

    u, m = args
    return (1.0 + (u * u) / m) ** (-(m + 1.0) / 2.0)


def Km(m):

    return math.gamma(0.5 * (m + 1.0)) / (math.sqrt(m * math.pi) * math.gamma(0.5 * m))


def t_cdf(z, m, N=2000):

    A = 50.0
    if z <= -A:
        return 0.0


    def shim(args):
        u, _mu_dummy, _sig_dummy = args
        return t_pdf((u, m))

    lhl = -A
    rhl = z

    area = NM.Simpson(shim, (0.0, 1.0, lhl, rhl), N=N)
    F = Km(m) * area

    if F < 0.0:
        F = 0.0
    if F > 1.0:
        F = 1.0
    return F


def main():
    print("HW3b: t-distribution CDF")
    print("F(z) = Km * integral_{-inf}^{z} (1 + u^2/m)^(-(m+1)/2) du\n")

    m = int(input("Enter degrees of freedom m (e.g., 7, 11, 15): "))
    while m <= 0:
        m = int(input("m must be positive. Enter degrees of freedom m: "))

    for i in range(1, 4):
        z = float(input(f"Enter z value #{i}: "))
        F = t_cdf(z, m, N=2000)
        print(f"F({z:.4f}) for m={m} is {F:.6f}")


if __name__ == "__main__":
    main()
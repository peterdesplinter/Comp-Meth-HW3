
# This code is my own work. I used ChatGPT for guidance.

import math
import random
import copy


def GPDF(args):
    x, mu, sig = args
    if sig <= 0:
        raise ValueError("sig must be > 0")

    z = (x - mu) / sig
    return (1.0 / (sig * math.sqrt(2.0 * math.pi))) * math.exp(-0.5 * z * z)


def Simpson(fn, args, N=50):
    mu, sig, lhl, rhl = args

    if N <= 0:
        raise ValueError("N must be a positive integer.")
    if N % 2 != 0:
        N += 1

    sign = 1.0
    if rhl < lhl:
        lhl, rhl = rhl, lhl
        sign = -1.0

    h = (rhl - lhl) / N

    s = fn((lhl, mu, sig)) + fn((rhl, mu, sig))

    for k in range(1, N):
        xk = lhl + k * h
        if k % 2 == 1:
            s += 4.0 * fn((xk, mu, sig))
        else:
            s += 2.0 * fn((xk, mu, sig))

    area = (h / 3.0) * s
    return sign * area


def Probability(PDF, args, c, GT=True):
    mu, sig = args
    if sig <= 0:
        raise ValueError("sig must be > 0")

    lhl = mu - 5.0 * sig

    if c <= lhl:
        return 1.0 if GT else 0.0

    p_less = Simpson(PDF, (mu, sig, lhl, c), N=200)

    if p_less < 0.0:
        p_less = 0.0
    if p_less > 1.0:
        p_less = 1.0

    if GT:
        return 1.0 - p_less
    return p_less

def Secant(fcn, x0, x1, maxiter=10, xtol=1e-5):
    x_prev = float(x0)
    x_curr = float(x1)

    f_prev = fcn(x_prev)
    f_curr = fcn(x_curr)

    if f_prev == 0.0:
        return x_prev, 0
    if f_curr == 0.0:
        return x_curr, 0

    iters_used = 0
    for iters_used in range(1, maxiter + 1):
        denom = f_curr - f_prev
        if denom == 0.0:
            return x_curr, iters_used

        x_new = x_curr - f_curr * (x_curr - x_prev) / denom

        if abs(x_new - x_curr) < xtol:
            return x_new, iters_used

        x_prev, f_prev = x_curr, f_curr
        x_curr = x_new
        f_curr = fcn(x_curr)

    return x_curr, iters_used

def GaussSeidel(Aaug, x, Niter=15):
    import copy
    import Gauss_Elim as GE

    Awork = copy.deepcopy(Aaug)

    Awork = GE.MakeDiagDom(Awork)

    n = len(Awork)
    if len(x) != n:
        raise ValueError("Initial guess x must have length N.")

    x_old = [float(v) for v in x]

    for _ in range(Niter):
        x_new = x_old[:]

        for i in range(n):
            a_ii = Awork[i][i]
            if a_ii == 0.0:
                raise ZeroDivisionError("Zero diagonal entry; cannot proceed.")

            s = 0.0
            for j in range(n):
                if j != i:
                    s += Awork[i][j] * x_new[j]

            b_i = Awork[i][n]
            x_new[i] = (b_i - s) / a_ii

        x_old = x_new

    return x_old


def main():
    a = Simpson(GPDF, (0.0, 1.0, -5.0, 0.0), N=200)
    print("Simpson sanity check (should be ~0.5):", a)


if __name__ == "__main__":
    main()

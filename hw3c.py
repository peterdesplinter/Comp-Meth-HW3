# hw3c.py
# This code is my own work. I used ChatGPT for guidance on structure and formatting.

import math


def is_symmetric(A, tol=1e-12):
    n = len(A)
    for i in range(n):
        for j in range(n):
            if abs(A[i][j] - A[j][i]) > tol:
                return False
    return True


def cholesky_decompose(A, tol=1e-14):

    n = len(A)
    L = [[0.0] * n for _ in range(n)]

    for j in range(n):

        s = 0.0
        for k in range(j):
            s += L[j][k] * L[j][k]
        diag = A[j][j] - s
        if diag <= tol:
            raise ValueError("Matrix is not positive definite (Cholesky failed).")
        L[j][j] = math.sqrt(diag)

        for i in range(j + 1, n):
            s = 0.0
            for k in range(j):
                s += L[i][k] * L[j][k]
            L[i][j] = (A[i][j] - s) / L[j][j]

    return L


def forward_substitute(L, b):

    n = len(L)
    y = [0.0] * n
    for i in range(n):
        s = 0.0
        for j in range(i):
            s += L[i][j] * y[j]
        y[i] = (b[i] - s) / L[i][i]
    return y


def back_substitute(U, b):

    n = len(U)
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = 0.0
        for j in range(i + 1, n):
            s += U[i][j] * x[j]
        x[i] = (b[i] - s) / U[i][i]
    return x


def transpose(A):
    n = len(A)
    return [[A[j][i] for j in range(n)] for i in range(n)]


def cholesky_solve(A, b):
    L = cholesky_decompose(A)
    y = forward_substitute(L, b)
    Lt = transpose(L)
    x = back_substitute(Lt, y)
    return x


def doolittle_lu(A, tol=1e-14):
    n = len(A)
    L = [[0.0] * n for _ in range(n)]
    U = [[0.0] * n for _ in range(n)]

    for i in range(n):
        L[i][i] = 1.0

    for k in range(n):
        for j in range(k, n):
            s = 0.0
            for p in range(k):
                s += L[k][p] * U[p][j]
            U[k][j] = A[k][j] - s

        if abs(U[k][k]) <= tol:
            raise ValueError("Zero/near-zero pivot encountered in Doolittle LU (no pivoting).")

        for i in range(k + 1, n):
            s = 0.0
            for p in range(k):
                s += L[i][p] * U[p][k]
            L[i][k] = (A[i][k] - s) / U[k][k]

    return L, U


def lu_solve(A, b):
    L, U = doolittle_lu(A)
    y = forward_substitute(L, b)
    x = back_substitute(U, y)
    return x


def solve_system(A, b):
    if is_symmetric(A):
        try:
            x = cholesky_solve(A, b)
            return x, "Cholesky"
        except ValueError:
            x = lu_solve(A, b)
            return x, "Doolittle LU"
    else:
        x = lu_solve(A, b)
        return x, "Doolittle LU"


def print_solution(x, method_name):
    print(f"Method used: {method_name}")
    for i, val in enumerate(x, start=1):
        print(f"x{i} = {val:.6f}")
    print()


def main():
    A1 = [
        [ 1.0, -1.0,  3.0,  2.0],
        [-1.0,  5.0, -5.0, -2.0],
        [ 3.0, -5.0, 19.0,  3.0],
        [ 2.0, -2.0,  3.0, 21.0],
    ]
    b1 = [15.0, -35.0, 94.0, 1.0]

    A2 = [
        [4.0, 2.0, 4.0, 0.0],
        [2.0, 2.0, 3.0, 2.0],
        [4.0, 3.0, 6.0, 3.0],
        [0.0, 2.0, 3.0, 9.0],
    ]
    b2 = [20.0, 36.0, 60.0, 122.0]

    print("HW3c: Solve Ax=b using Cholesky if A is symmetric PD, else Doolittle LU.\n")

    x1, method1 = solve_system(A1, b1)
    print("System 1 solution:")
    print_solution(x1, method1)

    x2, method2 = solve_system(A2, b2)
    print("System 2 solution:")
    print_solution(x2, method2)


if __name__ == "__main__":
    main()
# hw3a.py
# This code is my own work. I used ChatGPT for guidance on structure and formatting.

import NumericalMethods as NM

def main():

    mu = float(input("Enter mean mu: "))
    sig = float(input("Enter standard deviation sig: "))

    print("\nChoose probability form:")
    print("1) P(x < c)")
    print("2) P(x > c)")
    choice = input("Enter 1 or 2: ")

    print("\nMode:")
    print("A) Specify c, compute P")
    print("B) Specify P, compute c using Secant")
    mode = input("Enter A or B: ").upper()

    if mode == "A":

        c = float(input("Enter c: "))

        if choice == "1":
            P = NM.Probability(NM.GPDF, (mu, sig), c, GT=False)
            print(f"P(x<{c:.4f}|N({mu},{sig})) = {P:.6f}")

        elif choice == "2":
            P = NM.Probability(NM.GPDF, (mu, sig), c, GT=True)
            print(f"P(x>{c:.4f}|N({mu},{sig})) = {P:.6f}")

    elif mode == "B":

        Ptarget = float(input("Enter desired probability P: "))


        if choice == "1":
            def f(c):
                return NM.Probability(NM.GPDF, (mu, sig), c, GT=False) - Ptarget
        elif choice == "2":
            def f(c):
                return NM.Probability(NM.GPDF, (mu, sig), c, GT=True) - Ptarget

        x0 = mu
        x1 = mu + sig

        root, iters = NM.Secant(f, x0, x1, maxiter=25, xtol=1e-6)

        print(f"c ≈ {root:.6f} (found in {iters} iterations)")


if __name__ == "__main__":
    main()
import numpy as np
from scipy.optimize import linprog
import cvxpy as cp

### Dane ###

# Kolejność zmiennych: [xLekI, xLekII, xSurI, xSurII]
# Koszty:
# f_costs = 100*xSurI + 199.90*xSurII + 700*xLekI + 800*xLekII
# f_income = 6500*xLekI + 7100*xLekII
# f0 = f_costs - f_income  -> minimalizujemy

c = np.array([
    700 - 6500,      # xLekI    (koszty - cena ponieważ minimalizujemy -zysk (zamiast maksymalizować +zysk))
    800 - 7100,      # xLekII   (koszty - cena ponieważ minimalizujemy -zysk (zamiast maksymalizować +zysk))
    100.0,           # xSurI    (tutaj tylko dodatnie bo surowce generują tylko koszta)
    199.90           # xSurII   (tutaj tylko dodatnie bo surowce generują tylko koszta)
], dtype=float)

# Ograniczenia:
# (pkt 19) 0.01 xSurI + 0.02 xSurII - 0.50 xLekI - 0.60 xLekII >= 0
#      -> po *(-1): 0.50 xLekI + 0.60 xLekII - 0.01 xSurI - 0.02 xSurII <= 0
A19 = np.array([0.50, 0.60, -0.01, -0.02], dtype=float)
b19 = 0.0

# (pkt 20) xSurI + xSurII <= 1000
A20 = np.array([0.0, 0.0, 1.0, 1.0], dtype=float)
b20 = 1000.0

# (pkt 21) 90 xLekI + 100 xLekII <= 2000
A21 = np.array([90.0, 100.0, 0.0, 0.0], dtype=float)
b21 = 2000.0

# (pkt 22) 40 xLekI + 50 xLekII <= 800
A22 = np.array([40.0, 50.0, 0.0, 0.0], dtype=float)
b22 = 800.0

# (pkt 23) budżet:
# 100 xSurI + 199.90 xSurII + 700 xLekI + 800 xLekII <= 100000
A23 = np.array([700.0, 800.0, 100.0, 199.90], dtype=float)
b23 = 100000.0

# Tworzenie jednej macierzy ograniczeń A_ub i b_ub
A_ub = np.vstack([A19, A20, A21, A22, A23])
b_ub = np.array([b19, b20, b21, b22, b23], dtype=float)

bounds = [(0, None)] * 4  # (24) wszystkie zmienne >= 0

# funkcja do wypisywania wyników
def _report(name: str, x: np.ndarray, f0: float):
    print(f"=== {name} ===")
    print("x* = [xLekI, xLekII, xSurI, xSurII] =", x)
    print("f0* (koszty - przychod) =", f0)
    print("zysk = -(f0*) =", -f0)
    print()

### LINPROG (dual-simplex (HiGHS-DS)) ###

def solve_highs_dual_simplex():
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs-ds")
    _report("LINPROG (HiGHS dual-simplex: highs-ds)", res.x, res.fun)

### LINPROG: interior-point (HiGHS-IPM) ###

def solve_highs_interior_point():
    res = linprog(c, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs-ipm")
    _report("LINPROG (HiGHS interior-point: highs-ipm)", res.x, res.fun)

### CVXPY ###
def solve_cvxpy():
    x = cp.Variable(4, nonneg=True)

    obj = cp.Minimize(c @ x)

    constraints = [
        # (19) w oryginalnej postaci >=
        0.01*x[2] + 0.02*x[3] - 0.50*x[0] - 0.60*x[1] >= 0,
        # (20)-(23)
        x[2] + x[3] <= 1000,
        90*x[0] + 100*x[1] <= 2000,
        40*x[0] + 50*x[1] <= 800,
        100*x[2] + 199.90*x[3] + 700*x[0] + 800*x[1] <= 100000,
    ]

    prob = cp.Problem(obj, constraints)
    prob.solve()

    print("=== CVXPY ===")
    print("status:", prob.status)
    _report("CVXPY", x.value, prob.value)

# Wywołanie
solve_highs_dual_simplex()
solve_highs_interior_point()
solve_cvxpy()
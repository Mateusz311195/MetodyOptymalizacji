import numpy as np
from scipy.optimize import linprog
import cvxpy as cp

### Dane ###

# x1 = płatki, x2 = mleko, x3 = chleb
cost = np.array([0.15, 0.25, 0.05], dtype=float)
vit  = np.array([107,  500,  0  ], dtype=float)
sug  = np.array([45,   40,   60 ], dtype=float)
cal  = np.array([70,   121,  65 ], dtype=float)

# ograniczenia
cal_min, cal_max = 2000, 2250
vit_min, vit_max = 5000, 10000
sug_max = 1000

# maksymalnie 10 porcji
bounds = [(0, 10), (0, 10), (0, 10)]  # 0 <= xi <= 10

def _build_ub():
    """
    linprog przyjmuje tylko <= więc:
    - górne limity: cal <= cal_max, vit <= vit_max, sug <= sug_max
    - dolne limity: mnożenie przez -1:
      cal >= cal_min  <=>  -cal <= -cal_min
      vit >= vit_min  <=>  -vit <= -vit_min
      """
    
    A_ub = np.vstack([
        cal,        # cal <= cal_max
        -cal,       # -cal <= -cal_min  (czyli cal >= cal_min)
        vit,        # vit <= vit_max
        -vit,       # -vit <= -vit_min  (czyli vit >= vit_min)
        sug         # sug <= sug_max
    ])
    b_ub = np.array([cal_max, -cal_min, vit_max, -vit_min, sug_max], dtype=float)
    return A_ub, b_ub

### LINPROG (dual-simplex (HiGHS-DS)) ###

def solve_highs_dual_simplex():
    A_ub, b_ub = _build_ub()
    res = linprog(cost, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs-ds")

    print("=== LINPROG (HiGHS dual-simplex: highs-ds) ===")
    print("status:", res.message)
    print("x*:", res.x)
    print("f*:", res.fun)
    print()

### LINPROG: interior-point (HiGHS-IPM) ###

def solve_highs_interior_point():
    A_ub, b_ub = _build_ub()
    res = linprog(cost, A_ub=A_ub, b_ub=b_ub, bounds=bounds, method="highs-ipm")

    print("=== LINPROG (HiGHS interior-point: highs-ipm) ===")
    print("status:", res.message)
    print("x*:", res.x)
    print("f*:", res.fun)
    print()

### CVXPY ###

def solve_cvxpy():
    x = cp.Variable(3)
    obj = cp.Minimize(cost @ x)

    constraints = [
        x >= 0,
        x <= 10,
        cal @ x >= cal_min,
        cal @ x <= cal_max,
        vit @ x >= vit_min,
        vit @ x <= vit_max,
        sug @ x <= sug_max,
    ]

    prob = cp.Problem(obj, constraints)
    prob.solve()

    print("=== CVXPY ===")
    print("status:", prob.status)
    print("x*:", x.value)
    print("f*:", prob.value)
    print()

### Wywołanie ###

solve_highs_dual_simplex()
solve_highs_interior_point()
solve_cvxpy()
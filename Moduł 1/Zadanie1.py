import numpy as np
from scipy.optimize import linprog
import cvxpy as cp
import numpy as np
import pulp as pl


### Dane ###

# koszty
f = np.array([300, 500, 800], dtype=float)

# ograniczenia z zadania: A_ge @ x >= b_ge
A_ge = np.array([
    [0.8,  0.3, 0.1],   # węglowodany
    [0.01, 0.4, 0.7],   # białko
    [0.15, 0.1, 0.2]    # sole mineralne
], dtype=float)

b_ge = np.array([0.3, 0.7, 0.1], dtype=float)

def _to_linprog_form(A_ge: np.ndarray, b_ge: np.ndarray):
    """Konwersja A_ge x >= b_ge  ->  A_ub x <= b_ub dla scipy.linprog."""
    A_ub = -A_ge
    b_ub = -b_ge
    bounds = [(0, None)] * A_ge.shape[1]  # x >= 0
    return A_ub, b_ub, bounds

### LINPROG (dual-simplex (HiGHS-DS)) ###

def solve_highs_dual_simplex():

  # lineprog przyjmuje tylko wartości ujemne dlatego zamieniam na wartości ujemne
  A_ub, b_ub, bounds = _to_linprog_form(A_ge, b_ge)

  # uruchomienie linprog
  res = linprog(
      c=f,
      A_ub=A_ub,
      b_ub=b_ub,
      bounds=bounds,
      method="highs-ds"     # solver dual simplex
  )

  # wyniki
  print("=== LINPROG (HiGHS dual-simplex: highs-ds) ===")
  print("status:", res.message)
  print("success:", res.success)
  print("x*:", res.x)       # [x1, x2, x3]
  print("f*:", res.fun)     # minimalny koszt
  print()

### LINPROG: interior-point (HiGHS-IPM) ###

def solve_highs_interior_point():
    
    # lineprog przyjmuje tylko wartości ujemne dlatego zamieniam na wartości ujemne
    A_ub, b_ub, bounds = _to_linprog_form(A_ge, b_ge)

    # uruchomienie linprog
    res = linprog(
        c=f,
        A_ub=A_ub,
        b_ub=b_ub,
        bounds=bounds,
        method="highs-ipm"  # solver interior point
    )

    print("=== LINPROG (HiGHS interior-point: highs-ipm) ===")
    print("status:", res.message)
    print("success:", res.success)
    print("x*:", res.x)
    print("f*:", res.fun)
    print()

### CVXPY ###

def solve_cvxpy():

  # Zmienna decyzyjna x >= 0
  x = cp.Variable(3, nonneg=True)

  # funkcja celu - minimalny koszt
  cost = 300*x[0] + 500*x[1] + 800*x[2]

  # ograniczenia
  constraints = [
      0.8*x[0]  + 0.3*x[1] + 0.1*x[2] >= 0.3,
      0.01*x[0] + 0.4*x[1] + 0.7*x[2] >= 0.7,
      0.15*x[0] + 0.1*x[1] + 0.2*x[2] >= 0.1,
  ]

  # stworzenie problemu (przekazanie mu danych) i solve (rozwiązanie problemu)
  prob = cp.Problem(cp.Minimize(cost), constraints)
  prob.solve()   # zwykle samo dobierze solver

  # wyniki
  print("=== CVXPY ===")
  print("status:", prob.status)
  print("x*:", x.value)
  print("f*:", prob.value)
  print()

### Wywołanie ###
solve_highs_dual_simplex()
solve_highs_interior_point()
solve_cvxpy()
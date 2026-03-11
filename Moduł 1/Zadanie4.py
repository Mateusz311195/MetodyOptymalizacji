import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.optimize import linprog

### Wczytanie danych z pliku ###

data = pd.read_csv("data01.csv", header=None)
x = data[0].values
y = data[1].values

N = len(x)

# minimalizuję sumą kwadratów błędów czyli LS — Least Squares

# tworzymy macierz phi  [x1 1]
#                       [x2 1]
#                       [x3 1]
#                       [....]
Phi = np.vstack([x, np.ones(N)]).T

# obliczanie parametrów prostej (a i b) metodą najmniejszych kwadratów
theta_ls = np.linalg.pinv(Phi) @ y
a_ls, b_ls = theta_ls

print("LS:")
print("a =", a_ls)
print("b =", b_ls)

# Regresja L1 - minimalizacja sumy wartości bezwzględnych błędów za pomocą LP - Linear Programming

# (pkt 28 - chcemy minimalizować tylko x, więc a i b mają współczynnik 0)
c = np.hstack([0, 0, np.ones(N)])

# (pkt 33 - jako że solver nie umie działać na wartości bezwzględnej, zamieniamy ją na dwa przypadki wychodząc z ∣ axi​ + b −yi ∣ =< τi​)
# dodatkowo, wiemy że linprog nie przyjmuje nic innego jak <= to A2 mnożymy przez -1
A1 = np.hstack([Phi, -np.eye(N)])
A2 = np.hstack([-Phi, -np.eye(N)])

# łączymy A1 i A2 w jedne A i b
A = np.vstack([A1, A2])
b = np.hstack([y, -y])

# ograniczenia zakresu zmiennych
bounds = [(None,None), (None,None)] + [(0,None)]*N

# solver (wynik)
res = linprog(c, A_ub=A, b_ub=b, bounds=bounds, method="highs")

# współczynniki a i b
a_lp = res.x[0]
b_lp = res.x[1]

print("\nLP:")
print("a =", a_lp)
print("b =", b_lp)

# Rysowanie wykresu
x_plot = np.linspace(min(x), max(x), 100)

y_ls = a_ls*x_plot + b_ls
y_lp = a_lp*x_plot + b_lp

plt.figure(figsize=(8,5))
plt.scatter(x,y,color="red",s=10,label="data")
plt.plot(x_plot,y_ls,"k",label="LS")
plt.plot(x_plot,y_lp,"b",label="LP")

plt.xlabel("x")
plt.ylabel("y")
plt.legend()
plt.ylim(0, 12) # By nie wyświetlać zmiennych odstających (daleko w górze, można usunąć)
plt.show()
import numpy as np
import matplotlib.pyplot as plt
from scipy.io import loadmat
from scipy.optimize import minimize


# ============================================================
# 1. FUNKCJE POMOCNICZE
# ============================================================

def wczytaj_dane(nazwa_pliku="isoPerimData.mat"):
    """
    Wczytuje dane z pliku .mat.

    Zwraca:
    a        - koniec przedziału [0, a]
    L        - maksymalna długość krzywej
    C        - maksymalna krzywizna
    N        - liczba podziałów siatki
    F        - indeksy punktów, przez które ma przechodzić krzywa
    y_fixed  - wartości funkcji w punktach siatki
    """
    dane = loadmat(nazwa_pliku)

    a = float(dane["a"][0, 0])
    L = float(dane["L"][0, 0])
    C = float(dane["C"][0, 0])
    N = int(dane["N"][0, 0])

    F = dane["F"].flatten().astype(int)
    y_fixed = dane["y_fixed"].flatten()

    return a, L, C, N, F, y_fixed


def przygotuj_siatke(a, N):
    """
    Tworzy siatkę punktów x oraz krok h.
    """
    h = a / N
    x = np.linspace(0, a, N + 1)
    return x, h


def pole_pod_krzywa(y, h):
    """
    Oblicza dyskretne przybliżenie pola:
        A ≈ h * sum(y_1, ..., y_N)

    Uwaga:
    korzystam z y[:-1], czyli od y[0] do y[N-1].
    To odpowiada wzorowi z PDF.
    """
    return h * np.sum(y[:-1])


def dlugosc_krzywej(y, h):
    """
    Oblicza dyskretne przybliżenie długości krzywej:
        sum sqrt(h^2 + (y_{i+1} - y_i)^2)
    """
    return np.sum(np.sqrt(h**2 + np.diff(y)**2))


def druga_pochodna_dyskretna(y, h):
    """
    Oblicza dyskretne przybliżenie drugiej pochodnej:
        (y_{i+2} - 2y_{i+1} + y_i) / h^2
    dla kolejnych punktów siatki.
    """
    return (y[2:] - 2 * y[1:-1] + y[:-2]) / (h**2)


def zbuduj_punkt_startowy(N, F, y_fixed):
    """
    Tworzy prosty punkt startowy do optymalizacji.

    Bierze same zera, ale od razu wpisuje wartości
    w punktach stałych oraz na końcach przedziału.
    Dzięki temu start jest zgodny z warunkami.
    """
    y0 = np.zeros(N + 1)

    # warunki brzegowe
    y0[0] = 0.0
    y0[-1] = 0.0

    # punkty stałe z danych
    for j in F:
        y0[j - 1] = float(y_fixed[j - 1])

    return y0


def funkcja_celu(y, h, tryb="max"):
    """
    Funkcja celu dla scipy.optimize.minimize.

    Jeśli chcemy maksymalizować pole, to minimalizujemy -pole.
    Jeśli chcemy minimalizować pole, to minimalizujemy pole.
    """
    A = pole_pod_krzywa(y, h)

    if tryb == "max":
        return -A
    else:
        return A


def zbuduj_ograniczenia(L, C, N, F, y_fixed, h, bez_krzywizny=False):
    """
    Buduje listę ograniczeń do metody SLSQP.

    Ograniczenia:
    1) długość krzywej <= L
    2) y_1 = 0
    3) y_{N+1} = 0
    4) y_j = y_fixed[j] dla j należących do F
    5) |druga pochodna| <= C   (opcjonalnie)
    """
    ograniczenia = []

    # --------------------------------------------------------
    # Ograniczenie długości krzywej
    # --------------------------------------------------------
    ograniczenia.append({
        "type": "ineq",
        "fun": lambda y: L - dlugosc_krzywej(y, h)
    })

    # --------------------------------------------------------
    # Warunki brzegowe
    # --------------------------------------------------------
    ograniczenia.append({
        "type": "eq",
        "fun": lambda y: y[0]
    })

    ograniczenia.append({
        "type": "eq",
        "fun": lambda y: y[-1]
    })

    # --------------------------------------------------------
    # Przechodzenie przez zadane punkty
    # --------------------------------------------------------
    for j in F:
        wartosc = float(y_fixed[j - 1])

        ograniczenia.append({
            "type": "eq",
            "fun": lambda y, j=j, wartosc=wartosc: y[j - 1] - wartosc
        })

    # --------------------------------------------------------
    # Ograniczenie krzywizny
    # -C <= druga_pochodna <= C
    # --------------------------------------------------------
    if not bez_krzywizny:
        for i in range(N - 1):
            ograniczenia.append({
                "type": "ineq",
                "fun": lambda y, i=i: C - druga_pochodna_dyskretna(y, h)[i]
            })
            ograniczenia.append({
                "type": "ineq",
                "fun": lambda y, i=i: C + druga_pochodna_dyskretna(y, h)[i]
            })

    return ograniczenia


def rozwiaz_zadanie(a, L, C, N, F, y_fixed, tryb="max",
                     nieujemnosc=False, bez_krzywizny=False):
    """
    Rozwiązuje jedno wybrane zadanie optymalizacji.

    Parametry:
    tryb = "max" albo "min"
    nieujemnosc = True  -> dodaje warunek y_i >= 0
    bez_krzywizny = True -> usuwa ograniczenie krzywizny

    Zwraca:
    x, y_opt, A, wynik_optymalizacji
    """
    x, h = przygotuj_siatke(a, N)
    y0 = zbuduj_punkt_startowy(N, F, y_fixed)

    ograniczenia = zbuduj_ograniczenia(
        L=L,
        C=C,
        N=N,
        F=F,
        y_fixed=y_fixed,
        h=h,
        bez_krzywizny=bez_krzywizny
    )

    # Jeśli wymagamy y_i >= 0, to ustawiamy bounds
    bounds = None
    if nieujemnosc:
        bounds = [(0.0, None)] * (N + 1)

    wynik = minimize(
        fun=lambda y: funkcja_celu(y, h, tryb=tryb),
        x0=y0,
        method="SLSQP",
        constraints=ograniczenia,
        bounds=bounds,
        options={"maxiter": 1000, "ftol": 1e-9, "disp": False}
    )

    y_opt = wynik.x
    A = pole_pod_krzywa(y_opt, h)

    return x, y_opt, A, wynik


def rysuj_wykres(x, y, tytul):
    """
    Rysuje wykres znalezionej funkcji.
    """
    plt.figure(figsize=(8, 4.5))
    plt.plot(x, y, linewidth=2, label="f(x)")
    plt.scatter(x, y, s=18)
    plt.grid(True, alpha=0.3)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(tytul)
    plt.legend()
    plt.tight_layout()
    plt.show()


def wypisz_podsumowanie(nazwa, A, wynik):
    """
    Wypisuje podstawowe informacje o rozwiązaniu.
    """
    print("=" * 60)
    print(nazwa)
    print("=" * 60)
    print("Sukces optymalizacji:", wynik.success)
    print("Komunikat:", wynik.message)
    print(f"Pole A = {A:.6f}")
    print()
    

# ============================================================
# 2. GŁÓWNE CIAŁO PROGRAMU
# ============================================================

# KROK 1: wczytanie danych
a, L, C, N, F, y_fixed = wczytaj_dane("isoPerimData.mat")

# KROK 2: wypisanie danych wejściowych
print("Dane z pliku:")
print(f"a = {a}")
print(f"L = {L}")
print(f"C = {C}")
print(f"N = {N}")
print(f"F = {F}")
print()

# ------------------------------------------------------------
# KROK 3: zadanie podstawowe
# maksymalizacja pola przy wszystkich ograniczeniach
# ------------------------------------------------------------
x1, y1, A1, wynik1 = rozwiaz_zadanie(
    a=a,
    L=L,
    C=C,
    N=N,
    F=F,
    y_fixed=y_fixed,
    tryb="max",
    nieujemnosc=False,
    bez_krzywizny=False
)

wypisz_podsumowanie("Zadanie podstawowe - maksymalizacja pola", A1, wynik1)
rysuj_wykres(x1, y1, "Zadanie podstawowe - maksymalizacja pola")


# ------------------------------------------------------------
# KROK 4: modyfikacja (a)
# minimalizacja pola przy wszystkich ograniczeniach
# ------------------------------------------------------------
x2, y2, A2, wynik2 = rozwiaz_zadanie(
    a=a,
    L=L,
    C=C,
    N=N,
    F=F,
    y_fixed=y_fixed,
    tryb="min",
    nieujemnosc=False,
    bez_krzywizny=False
)

wypisz_podsumowanie("Modyfikacja (a) - minimalizacja pola", A2, wynik2)
rysuj_wykres(x2, y2, "Modyfikacja (a) - minimalizacja pola")


# ------------------------------------------------------------
# KROK 5: modyfikacja (b)
# minimalizacja pola z dodatkowym warunkiem y_i >= 0
# ------------------------------------------------------------
x3, y3, A3, wynik3 = rozwiaz_zadanie(
    a=a,
    L=L,
    C=C,
    N=N,
    F=F,
    y_fixed=y_fixed,
    tryb="min",
    nieujemnosc=True,
    bez_krzywizny=False
)

wypisz_podsumowanie("Modyfikacja (b) - minimalizacja pola przy y >= 0", A3, wynik3)
rysuj_wykres(x3, y3, "Modyfikacja (b) - minimalizacja pola przy y >= 0")


# ------------------------------------------------------------
# KROK 6: modyfikacja (c)
# maksymalizacja pola po usunięciu ograniczenia krzywizny
# ------------------------------------------------------------
x4, y4, A4, wynik4 = rozwiaz_zadanie(
    a=a,
    L=L,
    C=C,
    N=N,
    F=F,
    y_fixed=y_fixed,
    tryb="max",
    nieujemnosc=False,
    bez_krzywizny=True
)

wypisz_podsumowanie("Modyfikacja (c) - maksymalizacja pola bez krzywizny", A4, wynik4)
rysuj_wykres(x4, y4, "Modyfikacja (c) - maksymalizacja pola bez krzywizny")
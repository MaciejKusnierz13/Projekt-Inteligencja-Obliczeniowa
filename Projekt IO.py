import os
import time

import numpy as np
import pandas as pd

PLIKI_INSTANCJI = [
    "Dane29.xlsx",
    "Dane_TSP_48.xlsx",
    "Dane_TSP_76.xlsx",
    "Dane_TSP_127.xlsx",
]


def wczytaj_macierz(sciezka):
    """Wczytuje macierz odleglosci z pliku .xlsx (wiersz 1 i kolumna A to numery miast).
    Ignoruje dodatkowe kolumny/wiersze (np. model Solvera) i uzupelnia pusta przekatna zerami."""
    df = pd.read_excel(sciezka, index_col=0, engine="openpyxl")

    wiersze = pd.to_numeric(df.index, errors="coerce").notna()
    kolumny = pd.to_numeric(df.columns, errors="coerce").notna()
    df = df.loc[wiersze, kolumny]

    df = df.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return df.to_numpy(dtype=float)


def tour_length(tour, d):
    """Oblicza dlugosc trasy zamknietej (z powrotem do miasta startowego).
    Parametr `tour` zawiera indeksy miast od 0 do n-1."""
    suma = 0.0
    n = len(tour)
    for i in range(n):
        a = tour[i]
        b = tour[(i + 1) % n]
        suma += d[a, b]
    return float(suma)


def nearest_neighbor(d, start):
    """Algorytm najblizszego sasiada (NN) zaczynajacy w miescie `start` (indeks 0..n-1).
    Zwraca krotke (trasa_od_0, dlugosc)."""
    n = len(d)
    odwiedzone = np.zeros(n, dtype=bool)
    trasa = [start]
    odwiedzone[start] = True
    biezace = start

    for _ in range(n - 1):
        odleglosci = d[biezace].copy()
        odleglosci[odwiedzone] = np.inf
        nastepne = int(np.argmin(odleglosci))
        trasa.append(nastepne)
        odwiedzone[nastepne] = True
        biezace = nastepne

    return trasa, tour_length(trasa, d)


def analizuj_instancje(sciezka):
    """Uruchamia NN z kazdego miasta startowego, mierzy czas i zbiera statystyki."""
    d = wczytaj_macierz(sciezka)
    n = len(d)

    if n == 29:
        trasa_1, dl_1 = nearest_neighbor(d, start=0)
        print(f"  [Zadanie 3.4] Start z miasta 1 -> dlugosc: {dl_1:.2f}")
        print(f"  Trasa (od 1): {[m + 1 for m in trasa_1]}")

    start_czasu = time.perf_counter()

    dlugosci = []
    najlepsza_trasa = None
    najlepsza_dlugosc = float("inf")
    najlepszy_start = None

    for start in range(n):
        trasa, dlugosc = nearest_neighbor(d, start)
        dlugosci.append(dlugosc)
        if dlugosc < najlepsza_dlugosc:
            najlepsza_dlugosc = dlugosc
            najlepsza_trasa = trasa
            najlepszy_start = start + 1  # numeracja od 1

    czas_s = time.perf_counter() - start_czasu

    tab = np.array(dlugosci)
    najlepsza_od_1 = [m + 1 for m in najlepsza_trasa]

    print(f"  Liczba miast: {n}")
    print(f"  Min:          {tab.min():.2f} (start z miasta {najlepszy_start})")
    print(f"  Srednia:      {tab.mean():.2f}")
    print(f"  Max:          {tab.max():.2f}")
    print(f"  Czas [s]:     {czas_s:.4f}")
    print(f"  Najlepsza trasa (numeracja od 1): {najlepsza_od_1}")

    return najlepsza_od_1, najlepsza_dlugosc


def main():
    for plik in PLIKI_INSTANCJI:
        print(f"\n=== {plik} ===")
        if not os.path.exists(plik):
            print(f"  [POMINIETO] Nie znaleziono pliku: {plik}")
            continue
        analizuj_instancje(plik)


if __name__ == "__main__":
    main()
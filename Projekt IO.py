"""TSP - algorytm najblizszego sasiada (NN) w dwoch wersjach:
  1) nn_podstawowy - klasyczny NN, losowe miasto startowe
  2) nn_z_grupami  - jak w analizie danych: najpierw podzial miast na grupy (k-medoidow
                     na macierzy odleglosci; k <= n wybierane automatycznie wspolczynnikiem
                     sylwetki albo podane recznie), potem rozwiazanie problemu w grupie
                     (NN tylko po miastach tej grupy) i przejscie do najblizszego sasiada
                     (najblizsze nieodwiedzone miasto), czyli do kolejnej grupy.

Dane: trzy instancje (pliki .xlsx z macierza odleglosci, w tym samym folderze co program),
wczytywane automatycznie przy starcie. Statystyki liczone osobno dla kazdej instancji i kazdego
algorytmu. (Losowanie macierzy zostalo zakomentowane.)
Macierz odleglosci: pandas.DataFrame (n x n). Tablica odwiedzonych: 1D numpy (bool).
"""
import os
import random

import numpy as np
import pandas as pd

PLIKI = ("Dane_TSP_48.xlsx", "Dane_TSP_76.xlsx", "Dane_TSP_127.xlsx")   # instancje (obok programu)
FOLDER = os.path.dirname(os.path.abspath(__file__))

# ROZMIARY = (20, 50, 70, 100)   # rozmiary losowanych macierzy (wylaczone)


# --------------------------------------------------------------------------
# Wczytywanie danych
# --------------------------------------------------------------------------
def wczytaj_macierz(sciezka):
    """Wczytuje macierz odleglosci z .xlsx/.xls/.csv; rozmiar n x n wykrywany jest z danych.
    Jesli pierwszy wiersz i pierwsza kolumna to numeracja miast (1..n), sa usuwane; puste komorki
    na przekatnej (odleglosc miasta od siebie) sa zamieniane na 0."""
    if sciezka.lower().endswith((".xlsx", ".xls")):
        ramka = pd.read_excel(sciezka, header=None)
    else:
        ramka = pd.read_csv(sciezka, header=None)
    ramka = ramka.apply(pd.to_numeric, errors="coerce").dropna(how="all").dropna(axis=1, how="all")
    tablica = ramka.to_numpy(dtype=float, copy=True)   # kopia - do zapisu

    # numeracja miast: wiersz 0 i kolumna 0 (bez naroznika) to dokladnie 1..n
    m = tablica.shape[0] - 1
    if (tablica.shape[0] == tablica.shape[1] and m >= 2
            and np.array_equal(tablica[0, 1:], np.arange(1, m + 1))
            and np.array_equal(tablica[1:, 0], np.arange(1, m + 1))):
        tablica = tablica[1:, 1:]

    nazwa = os.path.basename(sciezka)
    if tablica.shape[0] != tablica.shape[1]:
        raise ValueError(f"{nazwa}: wczytano {tablica.shape[0]}x{tablica.shape[1]}, "
                         "a macierz odleglosci musi byc kwadratowa. Sprawdz uklad pliku.")
    np.fill_diagonal(tablica, np.nan_to_num(np.diag(tablica)))   # pusta przekatna -> 0
    if np.isnan(tablica).any():
        raise ValueError(f"{nazwa}: w macierzy sa puste lub nieliczbowe komorki poza przekatna.")
    return pd.DataFrame(tablica)


def wczytaj_instancje():
    """Wczytuje wszystkie pliki z PLIKI z folderu programu. Zwraca slownik nazwa_pliku -> macierz."""
    instancje = {}
    for nazwa in PLIKI:
        sciezka = os.path.join(FOLDER, nazwa)
        if not os.path.isfile(sciezka):
            raise FileNotFoundError(f"Brak pliku {nazwa} w folderze programu: {FOLDER}")
        instancje[nazwa] = wczytaj_macierz(sciezka)
        print(f"Wczytano {nazwa}: {instancje[nazwa].shape[0]}x{instancje[nazwa].shape[1]}")
    return instancje


# --------------------------------------------------------------------------
# Losowanie danych (wylaczone - uzywamy plikow z instancjami)
# --------------------------------------------------------------------------
# def losowa_macierz(liczba_miast, ziarno=None):
#     """Symetryczna macierz odleglosci losowych punktow na plaszczyznie."""
#     generator = np.random.default_rng(ziarno)
#     punkty = generator.random((liczba_miast, 2)) * 100
#     odleglosci = np.sqrt(((punkty[:, None, :] - punkty[None, :, :]) ** 2).sum(axis=2))
#     return pd.DataFrame(odleglosci)


# --------------------------------------------------------------------------
# Pomocnicze
# --------------------------------------------------------------------------
def dlugosc_trasy(macierz, trasa):
    """Dlugosc trasy zamknietej (z powrotem do miasta startowego)."""
    miasta = np.asarray(trasa)
    odleglosci = macierz.to_numpy() if hasattr(macierz, "to_numpy") else macierz
    return float(odleglosci[miasta, np.roll(miasta, -1)].sum())


def najblizszy_sasiad(odleglosci, biezace, wykluczone):
    """Najblizsze miasto od `biezace` poza `wykluczone` (tablica bool). Wynik jak pierwszy element
    stabilnego sortowania wiersza: przy remisie wybierane jest miasto o mniejszym numerze."""
    return int(np.where(wykluczone, np.inf, odleglosci[biezace]).argmin())


# --------------------------------------------------------------------------
# 1) Podstawowy NN
# --------------------------------------------------------------------------
def nn_podstawowy(macierz, start=None):
    odleglosci = macierz.to_numpy()                  # jednorazowa konwersja ramki do tablicy
    liczba_miast = len(odleglosci)
    odwiedzone = np.zeros(liczba_miast, dtype=bool)  # tablica przebytych (1D)
    if start is None:
        start = random.randrange(liczba_miast)       # losowe miasto poczatkowe
    trasa = [start]
    odwiedzone[start] = True

    biezace = start
    for _ in range(liczba_miast - 1):
        nastepne = najblizszy_sasiad(odleglosci, biezace, odwiedzone)
        trasa.append(nastepne)
        odwiedzone[nastepne] = True
        biezace = nastepne

    return trasa, dlugosc_trasy(macierz, trasa)


# --------------------------------------------------------------------------
# 2) NN z grupami (klasteryzacja k-medoidow na macierzy odleglosci)
# --------------------------------------------------------------------------
def maks_liczba_grup(liczba_miast):
    """Gorna granica przeszukiwania k przy automatycznym wyborze: ok. 2*sqrt(n) (20 dla n = 100)."""
    return max(2, min(liczba_miast - 1, int(round(2 * liczba_miast ** 0.5))))


def grupuj_k_medoidow(macierz, liczba_grup, maks_iteracji=50):
    """Dzieli miasta na co najwyzej `liczba_grup` (<= n) grup metoda k-medoidow,
    korzystajac wylacznie z macierzy odleglosci. Zwraca tablice etykiet grup (dlugosc n)."""
    odleglosci = macierz.to_numpy()
    n = len(odleglosci)
    k = max(1, min(liczba_grup, n))
    medoidy = np.array(random.sample(range(n), k))  # losowe poczatkowe medoidy

    for _ in range(maks_iteracji):
        etykiety = np.argmin(odleglosci[:, medoidy], axis=1)   # przypisanie do najblizszego medoidu
        nowe_medoidy = medoidy.copy()
        for g in range(k):
            czlonkowie = np.where(etykiety == g)[0]
            if len(czlonkowie) == 0:
                continue
            koszty = odleglosci[np.ix_(czlonkowie, czlonkowie)].sum(axis=1)
            nowe_medoidy[g] = czlonkowie[np.argmin(koszty)]    # medoid = miasto najblizsze reszcie grupy
        if np.array_equal(nowe_medoidy, medoidy):
            break
        medoidy = nowe_medoidy

    return np.argmin(odleglosci[:, medoidy], axis=1)


def wspolczynnik_sylwetki(odleglosci, etykiety):
    """Sredni wspolczynnik sylwetki (silhouette) dla macierzy odleglosci.
    Dla miasta i: a = srednia odleglosc do reszty swojej grupy, b = najmniejsza srednia
    odleglosc do innej grupy, s = (b - a) / max(a, b). Wynik w [-1, 1], im wiekszy tym lepiej."""
    n = len(etykiety)
    grupy = np.unique(etykiety)
    if len(grupy) < 2:
        return -1.0
    numer = np.searchsorted(grupy, etykiety)          # numer grupy kazdego miasta
    liczebnosci = np.bincount(numer, minlength=len(grupy))
    srednie = np.empty((n, len(grupy)))
    for j in range(len(grupy)):
        srednie[:, j] = odleglosci[:, numer == j].sum(axis=1) / liczebnosci[j]
    wlasna = liczebnosci[numer]
    a = srednie[np.arange(n), numer] * wlasna / np.maximum(wlasna - 1, 1)  # bez odleglosci do siebie
    srednie[np.arange(n), numer] = np.inf
    b = srednie.min(axis=1)
    mianownik = np.maximum(a, b)
    s = np.where(mianownik > 0, (b - a) / np.where(mianownik > 0, mianownik, 1), 0.0)
    s[wlasna == 1] = 0.0                               # grupy jednoelementowe: s = 0
    return float(s.mean())


def grupuj_dynamicznie(macierz):
    """Wybiera liczbe grup k (2 .. maks_liczba_grup) maksymalizujac wspolczynnik sylwetki.
    Zwraca (etykiety najlepszego podzialu, wybrane k)."""
    odleglosci = macierz.to_numpy()
    najlepsze = (-2.0, None, None)
    for k in range(2, maks_liczba_grup(len(macierz)) + 1):
        etykiety = grupuj_k_medoidow(macierz, k)
        wynik = wspolczynnik_sylwetki(odleglosci, etykiety)
        if wynik > najlepsze[0]:
            najlepsze = (wynik, etykiety, k)
    return najlepsze[1], najlepsze[2]


def nn_z_grupami(macierz, liczba_grup=None, start=None):
    """liczba_grup=None -> k wybierane automatycznie (sylwetka); liczba -> stale k."""
    odleglosci = macierz.to_numpy()
    liczba_miast = len(odleglosci)
    if liczba_grup is None:
        etykiety, _ = grupuj_dynamicznie(macierz)
    else:
        etykiety = grupuj_k_medoidow(macierz, liczba_grup)

    odwiedzone = np.zeros(liczba_miast, dtype=bool)
    if start is None:
        start = random.randrange(liczba_miast)
    trasa = [start]
    odwiedzone[start] = True

    biezace = start
    while len(trasa) < liczba_miast:
        grupa = etykiety[biezace]
        # najpierw rozwiazujemy problem w obrebie grupy biezacego miasta
        wykluczone = odwiedzone | (etykiety != grupa)
        if wykluczone.all():
            # grupa wyczerpana -> idziemy do najblizszego sasiada (z dowolnej grupy)
            wykluczone = odwiedzone
        nastepne = najblizszy_sasiad(odleglosci, biezace, wykluczone)
        trasa.append(nastepne)
        odwiedzone[nastepne] = True
        biezace = nastepne

    return trasa, dlugosc_trasy(macierz, trasa)


# --------------------------------------------------------------------------
# Konsola
# --------------------------------------------------------------------------
def opis_statystyk(nazwa, dlugosci, wygrane):
    """Jedna linia statystyk: minimum, srednia, mediana, odchylenie standardowe, wygrane."""
    tablica = np.array(dlugosci)
    return (f"  {nazwa:22s} | min: {tablica.min():.2f} | srednia: {tablica.mean():.2f} | "
            f"mediana: {np.median(tablica):.2f} | odch.std: {tablica.std():.2f} | "
            f"wygrane: {wygrane}/{len(tablica)}")


def wypisz_statystyki(instancje, nazwy, dlugosci, wygrane, remisy, min_wygrane, min_remisy, serie):
    for plik, macierz in instancje.items():
        liczba = len(dlugosci[plik][nazwy[0]])
        if liczba == 0:
            continue
        n = len(macierz)
        print(f"Instancja {plik} ({n}x{n}) (uruchomien: {liczba}, remisy: {remisy[plik]})")
        for nazwa in nazwy:
            print(opis_statystyk(nazwa, dlugosci[plik][nazwa], wygrane[plik][nazwa]))
        # porownanie minimow: w ilu seriach N uruchomien algorytm mial mniejsze minimum
        czesci = [f"{nazwa}: {min_wygrane[plik][nazwa]}" for nazwa in nazwy]
        print(f"  mniejsze minimum w seriach ({serie[plik]}): " + " | ".join(czesci)
              + f" | remisy: {min_remisy[plik]}")


def main():
    instancje = wczytaj_instancje()
    najmniejszy = min(len(m) for m in instancje.values())
    tekst_k = input(f"Liczba grup k (1..{najmniejszy}, Enter = automatycznie, sylwetka): ").strip()
    k = int(tekst_k) if tekst_k.isdigit() and 1 <= int(tekst_k) <= najmniejszy else None
    nazwa_grup = "NN z grupami (auto)" if k is None else f"NN z grupami k={k}"

    algorytmy = {
        "NN": lambda m, s: nn_podstawowy(m, s),
        nazwa_grup: lambda m, s: nn_z_grupami(m, k, s),
    }
    nazwy = list(algorytmy)

    # statystyki osobno dla kazdej instancji i kazdego algorytmu
    dlugosci = {p: {nazwa: [] for nazwa in nazwy} for p in instancje}
    wygrane = {p: {nazwa: 0 for nazwa in nazwy} for p in instancje}
    remisy = {p: 0 for p in instancje}
    min_wygrane = {p: {nazwa: 0 for nazwa in nazwy} for p in instancje}  # serie z mniejszym minimum
    min_remisy = {p: 0 for p in instancje}
    serie = {p: 0 for p in instancje}                                    # liczba serii N uruchomien

    while True:
        # --- losowanie macierzy wylaczone (instancje z plikow) ---
        # tekst = input(f"\nIle razy losowac macierz dla kazdego rozmiaru ({opis_rozmiarow})? "
        #               "(Enter = koniec): ").strip()
        # ...
        tekst = input("\nIle razy uruchomic algorytmy na kazdej instancji (N)? "
                      "(Enter = koniec): ").strip()
        if not tekst:
            break
        if not tekst.isdigit() or int(tekst) < 1:
            print("Podaj liczbe calkowita >= 1.")
            continue
        liczba_uruchomien = int(tekst)

        for plik, macierz in instancje.items():
            n = len(macierz)
            # macierz = losowa_macierz(rozmiar)                  # (wylaczone) nowa macierz w kazdym losowaniu
            minima = {nazwa: float("inf") for nazwa in nazwy}   # minimum z N uruchomien na tej instancji
            for _ in range(liczba_uruchomien):
                # kazde uruchomienie: kazdy algorytm raz, wspolne miasto startowe
                start = random.randrange(n)
                wyniki = {}
                for nazwa, funkcja in algorytmy.items():
                    _, dlugosc = funkcja(macierz, start)
                    wyniki[nazwa] = dlugosc
                    dlugosci[plik][nazwa].append(dlugosc)
                    minima[nazwa] = min(minima[nazwa], dlugosc)
                minimum = min(wyniki.values())
                zwyciezcy = [nazwa for nazwa, d in wyniki.items() if d <= minimum + 1e-9]
                if len(zwyciezcy) == 1:
                    wygrane[plik][zwyciezcy[0]] += 1
                else:
                    remisy[plik] += 1
            # porownanie minimow obu algorytmow w tej serii
            najmniejsze = min(minima.values())
            lepsze = [nazwa for nazwa, m in minima.items() if m <= najmniejsze + 1e-9]
            serie[plik] += 1
            if len(lepsze) == 1:
                min_wygrane[plik][lepsze[0]] += 1
            else:
                min_remisy[plik] += 1
            print(f"  ... gotowe {plik}")

        print()
        wypisz_statystyki(instancje, nazwy, dlugosci, wygrane, remisy, min_wygrane, min_remisy, serie)

    print("\n=== Wyniki sesji ===")
    wypisz_statystyki(instancje, nazwy, dlugosci, wygrane, remisy, min_wygrane, min_remisy, serie)


if __name__ == "__main__":
    main()
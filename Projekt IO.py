"""TSP - algorytm najblizszego sasiada (NN) w dwoch wersjach:
  1) nn_podstawowy - klasyczny NN, losowe miasto startowe
  2) nn_z_grupami  - jak w analizie danych: najpierw podzial miast na grupy (k-medoidow
                     na macierzy odleglosci; k <= n wybierane automatycznie wspolczynnikiem
                     sylwetki albo podane recznie), potem rozwiazanie problemu w grupie
                     (NN tylko po miastach tej grupy) i przejscie do najblizszego sasiada
                     (najblizsze nieodwiedzone miasto), czyli do kolejnej grupy.

Dane: macierze odleglosci losowane przy kazdym uruchomieniu (rozmiary 20, 50, 70, 100),
statystyki liczone osobno dla kazdego rozmiaru i kazdego algorytmu.
Macierz odleglosci: pandas.DataFrame (n x n). Tablica odwiedzonych: 1D numpy (bool).
"""
import random

import numpy as np
import pandas as pd

ROZMIARY = (20, 50, 70, 100)   # rozmiary losowanych macierzy


# --------------------------------------------------------------------------
# Losowanie danych
# --------------------------------------------------------------------------
def losowa_macierz(liczba_miast, ziarno=None):
    """Symetryczna macierz odleglosci losowych punktow na plaszczyznie."""
    generator = np.random.default_rng(ziarno)
    punkty = generator.random((liczba_miast, 2)) * 100
    odleglosci = np.sqrt(((punkty[:, None, :] - punkty[None, :, :]) ** 2).sum(axis=2))
    return pd.DataFrame(odleglosci)


# --------------------------------------------------------------------------
# Pomocnicze
# --------------------------------------------------------------------------
def dlugosc_trasy(macierz, trasa):
    """Dlugosc trasy zamknietej (z powrotem do miasta startowego)."""
    suma = 0.0
    for a, b in zip(trasa, trasa[1:] + trasa[:1]):
        suma += macierz.iat[a, b]
    return suma


def posortowani_sasiedzi(macierz, biezace, wykluczone):
    """Dozwoleni sasiedzi `biezace` (poza `wykluczone`, tablica bool) posortowani rosnaco
    po odleglosci. Iterujemy po wierszu ramki danych (macierz.iloc[biezace])."""
    wiersz = macierz.iloc[biezace]
    kandydaci = wiersz[~wykluczone]
    return kandydaci.sort_values(kind="stable")  # Series: indeks = miasto, wartosc = odleglosc


# --------------------------------------------------------------------------
# 1) Podstawowy NN
# --------------------------------------------------------------------------
def nn_podstawowy(macierz, start=None):
    liczba_miast = len(macierz)
    odwiedzone = np.zeros(liczba_miast, dtype=bool)  # tablica przebytych (1D)
    if start is None:
        start = random.randrange(liczba_miast)       # losowe miasto poczatkowe
    trasa = [start]
    odwiedzone[start] = True

    biezace = start
    for _ in range(liczba_miast - 1):
        nastepne = posortowani_sasiedzi(macierz, biezace, odwiedzone).index[0]
        trasa.append(int(nastepne))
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
    liczba_miast = len(macierz)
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
        nastepne = int(posortowani_sasiedzi(macierz, biezace, wykluczone).index[0])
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


def wypisz_statystyki(nazwy, dlugosci, wygrane, remisy, min_wygrane, min_remisy, macierze):
    for rozmiar in ROZMIARY:
        liczba = len(dlugosci[rozmiar][nazwy[0]])
        if liczba == 0:
            continue
        print(f"Macierz {rozmiar}x{rozmiar} (uruchomien: {liczba}, remisy: {remisy[rozmiar]})")
        for nazwa in nazwy:
            print(opis_statystyk(nazwa, dlugosci[rozmiar][nazwa], wygrane[rozmiar][nazwa]))
        # porownanie minimow: w ilu macierzach (po wszystkich N uruchomieniach) algorytm mial mniejsze minimum
        czesci = [f"{nazwa}: {min_wygrane[rozmiar][nazwa]}" for nazwa in nazwy]
        print(f"  mniejsze minimum w macierzach ({macierze[rozmiar]}): " + " | ".join(czesci)
              + f" | remisy: {min_remisy[rozmiar]}")


def main():
    najmniejszy = min(ROZMIARY)
    tekst_k = input(f"Liczba grup k (1..{najmniejszy}, Enter = automatycznie, sylwetka): ").strip()
    k = int(tekst_k) if tekst_k.isdigit() and 1 <= int(tekst_k) <= najmniejszy else None
    nazwa_grup = "NN z grupami (auto)" if k is None else f"NN z grupami k={k}"

    algorytmy = {
        "NN": lambda m, s: nn_podstawowy(m, s),
        nazwa_grup: lambda m, s: nn_z_grupami(m, k, s),
    }
    nazwy = list(algorytmy)

    # statystyki osobno dla kazdego rozmiaru macierzy i kazdego algorytmu
    dlugosci = {r: {nazwa: [] for nazwa in nazwy} for r in ROZMIARY}
    wygrane = {r: {nazwa: 0 for nazwa in nazwy} for r in ROZMIARY}
    remisy = {r: 0 for r in ROZMIARY}
    min_wygrane = {r: {nazwa: 0 for nazwa in nazwy} for r in ROZMIARY}  # macierze z mniejszym minimum
    min_remisy = {r: 0 for r in ROZMIARY}
    macierze = {r: 0 for r in ROZMIARY}                                 # liczba wylosowanych macierzy

    opis_rozmiarow = ", ".join(f"{r}x{r}" for r in ROZMIARY)
    while True:
        tekst = input(f"\nIle razy losowac macierz dla kazdego rozmiaru ({opis_rozmiarow})? "
                      "(Enter = koniec): ").strip()
        if not tekst:
            break
        if not tekst.isdigit() or int(tekst) < 1:
            print("Podaj liczbe calkowita >= 1.")
            continue
        liczba_macierzy = int(tekst)

        tekst = input("Ile razy uruchomic algorytmy na kazdej wylosowanej macierzy (N)? "
                      "(Enter = 1): ").strip()
        if not tekst:
            liczba_uruchomien = 1
        elif tekst.isdigit() and int(tekst) >= 1:
            liczba_uruchomien = int(tekst)
        else:
            print("Podaj liczbe calkowita >= 1.")
            continue

        for rozmiar in ROZMIARY:
            for _ in range(liczba_macierzy):
                macierz = losowa_macierz(rozmiar)            # nowa macierz w kazdym losowaniu
                minima = {nazwa: float("inf") for nazwa in nazwy}   # minimum z N uruchomien na tej macierzy
                for _ in range(liczba_uruchomien):
                    # kazde uruchomienie: kazdy algorytm raz, wspolne miasto startowe
                    start = random.randrange(rozmiar)
                    wyniki = {}
                    for nazwa, funkcja in algorytmy.items():
                        _, dlugosc = funkcja(macierz, start)
                        wyniki[nazwa] = dlugosc
                        dlugosci[rozmiar][nazwa].append(dlugosc)
                        minima[nazwa] = min(minima[nazwa], dlugosc)
                    minimum = min(wyniki.values())
                    zwyciezcy = [nazwa for nazwa, d in wyniki.items() if d <= minimum + 1e-9]
                    if len(zwyciezcy) == 1:
                        wygrane[rozmiar][zwyciezcy[0]] += 1
                    else:
                        remisy[rozmiar] += 1
                # porownanie minimow obu algorytmow dla tej macierzy
                najmniejsze = min(minima.values())
                lepsze = [nazwa for nazwa, m in minima.items() if m <= najmniejsze + 1e-9]
                macierze[rozmiar] += 1
                if len(lepsze) == 1:
                    min_wygrane[rozmiar][lepsze[0]] += 1
                else:
                    min_remisy[rozmiar] += 1
            print(f"  ... gotowe {rozmiar}x{rozmiar}")

        print()
        wypisz_statystyki(nazwy, dlugosci, wygrane, remisy, min_wygrane, min_remisy, macierze)

    print("\n=== Wyniki sesji ===")
    wypisz_statystyki(nazwy, dlugosci, wygrane, remisy, min_wygrane, min_remisy, macierze)


if __name__ == "__main__":
    main()
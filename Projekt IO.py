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
Tryb 2 programu bada wplyw parametrow (k = 5/10/20/auto oraz miasto startowe).
Tryb 3 to wariant trybu 2 bez k=auto: k = 5/10/20, a miasto startowe badane przy k=10 (zamiast auto).
Najlepsze trasy sa dopisywane do pliku najlepsze_wyniki.csv obok programu (trwaly dziennik rekordow),
a statystyki (min, srednia, odch. std., czasy, wygrane) sa kumulowane w statystyki.json / statystyki.csv.
Macierz odleglosci: pandas.DataFrame (n x n). Tablica odwiedzonych: 1D numpy (bool).

Na starcie program pyta, ktory algorytm uruchomic:
  1 = NN i NN z grupami (tryby 1/2/3 opisane wyzej)
  2 = wspinaczka z multistartem (iterated hill climbing): wielokrotnie trasa startowa i wspinaczka
      ruchem 2-opt (odwrocenie fragmentu trasy) do lokalnego optimum; wynikiem jest najlepsza z R tras.
      Porownywane sa naraz: wspinaczka klasyczna (losowa trasa startowa) oraz wspinaczka, ktora startuje
      z trasy NN z grupami (k = 5, 10, 20; bez auto) - w kazdym restarcie nowy podzial na grupy.
      Wyniki trafiaja do tych samych plikow (najlepsze_wyniki.csv, statystyki.json / statystyki.csv).
"""
import csv
import json
import os
import random
import time
import math
from datetime import datetime
from io import StringIO

import numpy as np
import pandas as pd

PLIKI = ("Dane_TSP_48.xlsx", "Dane_TSP_76.xlsx", "Dane_TSP_127.xlsx")   # instancje (obok programu)
FOLDER = os.path.dirname(os.path.abspath(__file__))

# ROZMIARY = (20, 50, 70, 100)   # rozmiary losowanych macierzy (wylaczone)

# wartosci parametrow badanych w trybie 2 (po 4 wartosci kazdego)
K_DO_BADANIA = (5, 10, 20, None)      # liczba grup k; None = automatycznie (sylwetka)
K_WSPINACZKA = (5, 10, 20)             # wspinaczka ze startem z NN z grupami: wartosci k (bez auto)
RESTARTY_DOMYSLNIE = 10               # wspinaczka: domyslna liczba restartow R w jednym uruchomieniu
K_TRYB_3 = 10                         # tryb 3: k ustawione na te wartosc przy badaniu miasta startowego
PLIK_REKORDOW = os.path.join(FOLDER, "najlepsze_wyniki.csv")   # trwaly dziennik rekordow (obok programu)
PLIK_STATYSTYK = os.path.join(FOLDER, "statystyki.json")       # kumulowane statystyki (stan programu)
PLIK_STATYSTYK_CSV = os.path.join(FOLDER, "statystyki.csv")    # to samo w czytelnej formie (Excel)
INTERWAL_ZAPISU = 5.0                                          # co ile sekund zapisywac statystyki w trakcie pracy
NAZWA_SA = "Symulowane wyzarzanie"          # wyzarzanie: nazwa do statystyk
SA_ALFA_DOMYSLNIE = 0.99                    # wyzarzanie: alfa - ile obniza sie temperatura po L losowaniach
SA_L_DOMYSLNIE = 200                        # wyzarzanie: L - liczba losowan przed obnizeniem temperatury
SA_TMIN_DOMYSLNIE = 0.001                   # wyzarzanie: minimalna temperatura przy ktorej konczymy algorytm
SA_RUCHY = ("swap", "insert", "invert")     # wyzarzanie: ruchy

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
# 3) Wspinaczka z multistartem (iterated hill climbing, ruch 2-opt)
# --------------------------------------------------------------------------
NAZWA_WSPINACZKI = "Wspinaczka multistart"                 # start: losowa trasa
NAZWA_WSPINACZKI_GRUPY = "Wspinaczka z NN z grupami"       # start: trasa z NN z grupami


def wspinaczka_2opt(odleglosci, trasa, maska):
    """Wspinaczka (najlepsze ulepszenie): w kazdym kroku sprawdza wszystkie ruchy 2-opt (odwrocenie
    fragmentu trasy), wykonuje ten, ktory najbardziej skraca trase, i konczy w lokalnym optimum.
    Zmienia `trasa` (tablica numpy) w miejscu. `maska` - dozwolone pary pozycji (i < j)."""
    while True:
        nastepne = np.roll(trasa, -1)
        a, b = trasa[:, None], nastepne[:, None]        # krawedz (a,b) zaczyna sie na pozycji i
        c, d = trasa[None, :], nastepne[None, :]        # krawedz (c,d) zaczyna sie na pozycji j
        zmiana = odleglosci[a, c] + odleglosci[b, d] - odleglosci[a, b] - odleglosci[c, d]
        zmiana = np.where(maska, zmiana, np.inf)
        i, j = np.unravel_index(zmiana.argmin(), zmiana.shape)
        if zmiana[i, j] >= -1e-9:
            return trasa                                # lokalne optimum
        trasa[i + 1:j + 1] = trasa[i + 1:j + 1][::-1].copy()


def wspinaczka_multistart(macierz, restarty=RESTARTY_DOMYSLNIE, k_start=None):
    """R razy: trasa startowa -> wspinaczka 2-opt do lokalnego optimum. Trasa startowa: losowa
    (k_start=None) albo wyznaczona przez NN z grupami dla k_start grup (w kazdym restarcie nowy podzial
    na grupy i nowe miasto startowe). Zwraca najlepsza z R tras (zaczyna sie od miasta 0, trasa
    zamknieta) i jej dlugosc."""
    odleglosci = macierz.to_numpy()
    n = len(odleglosci)
    if not np.allclose(odleglosci, odleglosci.T):
        raise ValueError("Wspinaczka 2-opt zaklada symetryczna macierz odleglosci.")
    maska = np.triu(np.ones((n, n), dtype=bool), k=1)
    maska[0, n - 1] = False                              # odwrocenie calej trasy nic nie zmienia
    najlepsza, najlepsza_dlugosc = None, np.inf
    for _ in range(restarty):
        if k_start is None:
            trasa = np.array(random.sample(range(n), n))
        else:
            trasa = np.array(nn_z_grupami(macierz, k_start)[0])
        wspinaczka_2opt(odleglosci, trasa, maska)
        dlugosc = dlugosc_trasy(odleglosci, trasa)
        if dlugosc < najlepsza_dlugosc:
            najlepsza, najlepsza_dlugosc = trasa.copy(), dlugosc
    pozycja_zera = int(np.where(najlepsza == 0)[0][0])
    return [int(m) for m in np.roll(najlepsza, -pozycja_zera)], najlepsza_dlugosc


# --------------------------------------------------------------------------
# 4) Ruchy (swap, insert, invert) i Symulowane Wyzarzanie (SA)
# --------------------------------------------------------------------------
def ruch_swap(trasa, i, j):
    """Zwraca nowa trase z zamienionymi elementami na pozycjach i oraz j"""
    nowa = list(trasa)
    nowa[i], nowa[j] = nowa[j], nowa[i]
    return nowa

def ruch_insert(trasa, i, j):
    """Wyjmuje element z pozycji i, wstawia go na pozycje j"""
    nowa = list(trasa)
    miasto = nowa.pop(i)
    nowa.insert(j, miasto)
    return nowa

def ruch_invert(trasa, i, j):
    """Odwraca fragment trasy od pozycji i do j wlacznie (i < j)"""
    nowa = list(trasa)
    nowa[i:j + 1] = nowa[i:j + 1][::-1]
    return nowa

def wykonaj_ruch(trasa, i, j, typ_ruchu):
    """Wspolny interfejs dla ruchow swap, insert, invert"""
    if typ_ruchu == "swap":
        return ruch_swap(trasa, i, j)
    if typ_ruchu == "insert":
        return ruch_insert(trasa, i, j)
    if typ_ruchu == "invert":
        return ruch_invert(trasa, i, j)
    raise ValueError(f"Nieznany typ ruchu: {typ_ruchu}")


def losowy_sasiad(trasa, typ_ruchu, rng):
    """Losuje pare pozycji (i, j) i zwraca (nowa_trasa, i, j).
    Dla swap i invert: 1 <= i < j < n (pozycja 0 to stale miasto startowe).
    Dla insert: 1 <= i != j < n."""
    n = len(trasa)
    a, b = rng.sample(range(1, n), 2)
    if typ_ruchu in ("swap", "invert"):
        i, j = (a, b) if a < b else (b, a)
        # dla invert pomijamy odwrocenie calej trasy za miastem startowym (delta = 0)
        while typ_ruchu == "invert" and i == 1 and j == n - 1:
            a, b = rng.sample(range(1, n), 2)
            i, j = (a, b) if a < b else (b, a)
    else:
        i, j = a, b
    return wykonaj_ruch(trasa, i, j, typ_ruchu), i, j


def dobierz_t0(odleglosci, typ_ruchu="invert", liczba_prob=100, p_pocz=0.8, rng=None):
    """Dobiera temperature poczatkowa T0 tak, aby na starcie przyjmowac ok. p_pocz (domyslnie 80%)
    pogorszen: T0 = -srednia_delta_dodatnia / ln(p_pocz)"""
    if rng is None:
        rng = random.Random()
    n = len(odleglosci)
    pogorszenia = []
    for _ in range(liczba_prob):
        trasa = [0] + rng.sample(range(1, n), n - 1)
        dl_bazowa = dlugosc_trasy(odleglosci, trasa)
        nowa, _, _ = losowy_sasiad(trasa, typ_ruchu, rng)
        delta = dlugosc_trasy(odleglosci, nowa) - dl_bazowa
        if delta > 0:
            pogorszenia.append(delta)
    if not pogorszenia:
        return 1.0
    srednia_delta = sum(pogorszenia) / len(pogorszenia)
    return float(-srednia_delta / math.log(p_pocz))


def symulowane_wyzarzanie(macierz, t0=None, alfa=SA_ALFA_DOMYSLNIE, L=SA_L_DOMYSLNIE,
                          tmin=SA_TMIN_DOMYSLNIE, typ_ruchu="invert", trasa_start=None, ziarno=None):
    """Metaheurystyka symulowanego wyzarzania (SA) dla TSP.
    Zwraca (najlepsza_trasa, najlepsza_dlugosc, uzyte_t0).
    Trasa zawsze zaczyna sie od miasta 0."""
    odleglosci = macierz.to_numpy() if hasattr(macierz, "to_numpy") else macierz
    n = len(odleglosci)
    rng = random.Random(ziarno)

    if trasa_start is None:
        trasa = [0] + rng.sample(range(1, n), n - 1)
    else:
        trasa = list(trasa_start)
        poz_zera = trasa.index(0)
        trasa = trasa[poz_zera:] + trasa[:poz_zera]

    if t0 is None:
        t0 = dobierz_t0(odleglosci, typ_ruchu=typ_ruchu, rng=rng)

    dlugosc = dlugosc_trasy(odleglosci, trasa)
    najlepsza_trasa = list(trasa)
    najlepsza_dlugosc = dlugosc

    T = float(t0)
    while T > tmin:
        for _ in range(L):
            nowa, _, _ = losowy_sasiad(trasa, typ_ruchu, rng)
            nowa_dlugosc = dlugosc_trasy(odleglosci, nowa)
            delta = nowa_dlugosc - dlugosc
            if delta <= 0 or rng.random() < math.exp(-delta / T):
                trasa = nowa
                dlugosc = nowa_dlugosc
                if dlugosc < najlepsza_dlugosc:
                    najlepsza_trasa = list(trasa)
                    najlepsza_dlugosc = dlugosc
        T *= alfa

    return najlepsza_trasa, najlepsza_dlugosc, float(t0)


# --------------------------------------------------------------------------
# Trwaly dziennik rekordow
# --------------------------------------------------------------------------
def ponow_do_skutku(opis, sprobuj):
    """Gdy zapis sie nie udal (np. plik otwarty w Excelu), pozwala zamknac plik i ponowic zapis."""
    while not sprobuj():
        try:
            odpowiedz = input(f"{opis}: zapis sie nie udal (plik zablokowany). Zamknij plik w Excelu i "
                              "nacisnij Enter, aby ponowic (q = pomin): ")
        except EOFError:
            return
        if odpowiedz.strip().lower() == "q":
            return


class DziennikRekordow:
    """Trwaly dziennik najlepszych tras (CSV obok programu). Przy starcie wczytuje dotychczasowe
    rekordy, a dopisuje wiersz tylko wtedy, gdy trasa jest krotsza od najlepszej dla tego samego
    klucza (instancja, algorytm, parametry). Rekordy przezywaja restart programu."""
    NAGLOWEK = ["data", "instancja", "algorytm", "parametry", "dlugosc", "trasa"]

    def __init__(self, sciezka):
        self.sciezka = sciezka
        self.najlepsze = {}        # (instancja, algorytm, parametry) -> najkrotsza znana dlugosc
        self.oczekujace = []       # wiersze, ktorych nie udalo sie zapisac (np. plik otwarty w Excelu)
        self.ostrzezono = False
        self.wczytane = 0
        self.nowe = 0
        if os.path.isfile(sciezka):
            try:
                with open(sciezka, newline="", encoding="utf-8") as plik:
                    for wiersz in csv.DictReader(plik, delimiter=";"):
                        try:
                            klucz = (wiersz["instancja"], wiersz["algorytm"], wiersz["parametry"])
                            dlugosc = float(wiersz["dlugosc"])
                        except (KeyError, TypeError, ValueError):
                            continue
                        self.wczytane += 1
                        if klucz not in self.najlepsze or dlugosc < self.najlepsze[klucz]:
                            self.najlepsze[klucz] = dlugosc
            except OSError:
                print(f"UWAGA: nie mozna odczytac {os.path.basename(sciezka)} - zaczynam bez wczytanych rekordow.")

    def zglos(self, instancja, algorytm, parametry, trasa, dlugosc):
        """Zapisuje trase, jesli jest krotsza od najlepszej znanej dla (instancja, algorytm, parametry)."""
        klucz = (instancja, algorytm, parametry)
        if klucz in self.najlepsze and dlugosc >= self.najlepsze[klucz] - 1e-9:
            return False
        self.najlepsze[klucz] = dlugosc
        self.nowe += 1
        self.oczekujace.append([datetime.now().strftime("%Y-%m-%d %H:%M:%S"), instancja, algorytm, parametry,
                                repr(float(dlugosc)), " ".join(str(int(m) + 1) for m in trasa)])
        self.zapisz()
        return True

    def zapisz(self):
        """Dopisuje oczekujace wiersze do pliku; gdy plik jest zablokowany, zostawia je na pozniej."""
        if not self.oczekujace:
            return True
        try:
            nowy_plik = not os.path.isfile(self.sciezka) or os.path.getsize(self.sciezka) == 0
            with open(self.sciezka, "a", newline="", encoding="utf-8") as plik:
                zapis = csv.writer(plik, delimiter=";")
                if nowy_plik:
                    zapis.writerow(self.NAGLOWEK)
                zapis.writerows(self.oczekujace)
            self.oczekujace = []
            self.ostrzezono = False
            return True
        except OSError:
            if not self.ostrzezono:
                print(f"  UWAGA: nie mozna zapisac do {os.path.basename(self.sciezka)} (zamknij plik w Excelu). "
                      "Rekordy zostana dopisane przy kolejnym udanym zapisie lub na koniec.")
                self.ostrzezono = True
            return False

    def zamknij(self):
        ponow_do_skutku("Dziennik rekordow", self.zapisz)
        print(f"Dziennik rekordow: {self.sciezka} (nowych rekordow w tej sesji: {self.nowe})")


def opis_parametrow(algorytm, k, start="losowy"):
    """Tekst parametrow uzywany jako czesc klucza w dzienniku rekordow."""
    if algorytm == "NN":
        return f"start={start}"
    return f"k={'auto' if k is None else k}, start={start}"


def opis_wspinaczki(restarty, k_start=None):
    """Parametry wspinaczki jako czesc klucza w dzienniku rekordow i statystykach."""
    if k_start is None:
        return f"restarty={restarty}, ruch=2-opt"
    return f"restarty={restarty}, start=NN z grupami k={k_start}, ruch=2-opt"


class Statystyki:
    """Statystyki kumulowane przez wszystkie sesje dla kazdego klucza (instancja, algorytm, parametry):
    liczba uruchomien, minimum, srednia, odchylenie standardowe (aktualizacja Welforda - bez zapamietywania
    pojedynczych wynikow) oraz czasy (najkrotszy, najdluzszy, sredni). Dla "NN z grupami" dodatkowo zlicza
    porownania z NN (wygrane, remisy). Stan trafia do JSON, a czytelna kopia do CSV (przecinki
    dziesietne, pod polski Excel). Zapis: co INTERWAL_ZAPISU sekund, po kazdej serii i na koncu programu."""
    NAGLOWEK_CSV = ["instancja", "algorytm", "parametry", "uruchomien", "min", "srednia", "odch_std",
                    "czas_min_ms", "czas_max_ms", "czas_sr_ms",
                    "porownan_z_NN", "wygrane_grupy", "wygrane_NN", "remisy", "ostatnia_aktualizacja"]

    def __init__(self, sciezka_json, sciezka_csv):
        self.sciezka_json = sciezka_json
        self.sciezka_csv = sciezka_csv
        self.algorytmy = {}      # (instancja, algorytm, parametry) -> liczniki
        self.porownania = {}     # (instancja, parametry grup) -> liczniki porownan z NN
        self.zmienione = set()
        self.brudny = False
        self.ostrzezono = set()
        self.ostatni_zapis = time.monotonic()
        self.wczytane = 0
        self._wczytaj()

    def _wczytaj(self):
        if not os.path.isfile(self.sciezka_json):
            return
        try:
            with open(self.sciezka_json, encoding="utf-8") as plik:
                stan = json.load(plik)
            algorytmy, porownania = {}, {}
            for klucz, wartosc in stan["algorytmy"].items():
                czesci = tuple(klucz.split("|"))
                if len(czesci) != 3 or wartosc["n"] < 1:
                    raise ValueError("zly klucz")
                algorytmy[czesci] = wartosc
            for klucz, wartosc in stan["porownania"].items():
                czesci = tuple(klucz.split("|"))
                if len(czesci) != 2:
                    raise ValueError("zly klucz")
                porownania[czesci] = wartosc
            self.algorytmy, self.porownania = algorytmy, porownania
            self.wczytane = sum(w["n"] for w in algorytmy.values())
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            print(f"UWAGA: nie mozna wczytac {os.path.basename(self.sciezka_json)} - zaczynam od zera "
                  "(stary plik zapisuje jako .bak).")
            try:
                os.replace(self.sciezka_json, self.sciezka_json + ".bak")
            except OSError:
                pass

    # ---- zbieranie danych ----
    def dodaj(self, instancja, algorytm, parametry, dlugosc, czas):
        """Dolicza jedno uruchomienie (dlugosc trasy, czas w sekundach)."""
        klucz = (instancja, algorytm, parametry)
        dlugosc, czas = float(dlugosc), float(czas)
        w = self.algorytmy.get(klucz)
        if w is None:
            w = self.algorytmy[klucz] = {"n": 0, "srednia": 0.0, "m2": 0.0, "min": dlugosc,
                                         "czas_min": czas, "czas_max": czas, "czas_srednia": 0.0, "ostatnio": ""}
        w["n"] += 1
        delta = dlugosc - w["srednia"]
        w["srednia"] += delta / w["n"]
        w["m2"] += delta * (dlugosc - w["srednia"])
        if dlugosc < w["min"]:
            w["min"] = dlugosc
        if czas < w["czas_min"]:
            w["czas_min"] = czas
        if czas > w["czas_max"]:
            w["czas_max"] = czas
        w["czas_srednia"] += (czas - w["czas_srednia"]) / w["n"]
        self.zmienione.add(klucz)
        self.brudny = True
        if time.monotonic() - self.ostatni_zapis >= INTERWAL_ZAPISU:
            self.zapisz()

    def _porownanie(self, instancja, parametry_grup):
        klucz = (instancja, parametry_grup)
        if klucz not in self.porownania:
            self.porownania[klucz] = {"porownan": 0, "wygrane_grupy": 0, "wygrane_nn": 0, "remisy": 0}
        self.zmienione.add((instancja, "NN z grupami", parametry_grup))
        self.brudny = True
        return self.porownania[klucz]

    def porownanie_uruchomienia(self, instancja, parametry_grup, zwyciezca):
        """Jedno uruchomienie obu algorytmow z tym samym startem; zwyciezca: nazwa algorytmu albo None (remis)."""
        p = self._porownanie(instancja, parametry_grup)
        p["porownan"] += 1
        if zwyciezca == "NN z grupami":
            p["wygrane_grupy"] += 1
        elif zwyciezca == "NN":
            p["wygrane_nn"] += 1
        else:
            p["remisy"] += 1

    # ---- zapis ----
    def _kolejnosc(self, klucz):
        return (PLIKI.index(klucz[0]) if klucz[0] in PLIKI else len(PLIKI), klucz[1] != "NN", klucz[2])

    def _csv(self):
        wyjscie = StringIO()
        zapis = csv.writer(wyjscie, delimiter=";", lineterminator="\r\n")
        zapis.writerow(self.NAGLOWEK_CSV)

        def liczba(x, miejsca):
            return f"{x:.{miejsca}f}".replace(".", ",")

        for klucz in sorted(self.algorytmy, key=self._kolejnosc):
            w = self.algorytmy[klucz]
            p = self.porownania.get((klucz[0], klucz[2])) if klucz[1] == "NN z grupami" else None
            porownanie = ([p["porownan"], p["wygrane_grupy"], p["wygrane_nn"], p["remisy"]] if p else [""] * 4)
            zapis.writerow([klucz[0], klucz[1], klucz[2], w["n"], liczba(w["min"], 2), liczba(w["srednia"], 2),
                            liczba((w["m2"] / w["n"]) ** 0.5, 2),
                            liczba(w["czas_min"] * 1000, 3), liczba(w["czas_max"] * 1000, 3),
                            liczba(w["czas_srednia"] * 1000, 3)] + porownanie + [w["ostatnio"]])
        return wyjscie.getvalue()

    def _zapisz_plik(self, sciezka, tresc):
        tymczasowy = sciezka + ".tmp"
        try:
            with open(tymczasowy, "w", encoding="utf-8", newline="") as plik:
                plik.write(tresc)
            os.replace(tymczasowy, sciezka)
            self.ostrzezono.discard(sciezka)
            return True
        except OSError:
            if sciezka not in self.ostrzezono:
                print(f"  UWAGA: nie mozna zapisac {os.path.basename(sciezka)} (zamknij plik w Excelu). "
                      "Zapis zostanie ponowiony.")
                self.ostrzezono.add(sciezka)
            try:
                os.remove(tymczasowy)
            except OSError:
                pass
            return False

    def zapisz(self):
        """Zapisuje stan (JSON) i czytelna kopie (CSV). Zwraca True, gdy nic nie czeka na zapis."""
        self.ostatni_zapis = time.monotonic()
        if not self.brudny:
            return True
        teraz = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        for klucz in self.zmienione:
            if klucz in self.algorytmy:
                self.algorytmy[klucz]["ostatnio"] = teraz
        self.zmienione = set()
        stan = {"algorytmy": {"|".join(k): w for k, w in self.algorytmy.items()},
                "porownania": {"|".join(k): w for k, w in self.porownania.items()}}
        zapisano_json = self._zapisz_plik(self.sciezka_json, json.dumps(stan, indent=1))
        zapisano_csv = self._zapisz_plik(self.sciezka_csv, self._csv())
        self.brudny = not (zapisano_json and zapisano_csv)
        return not self.brudny

    def zamknij(self):
        ponow_do_skutku("Statystyki", self.zapisz)
        lacznie = sum(w["n"] for w in self.algorytmy.values())
        print(f"Statystyki: {self.sciezka_csv} (uruchomien algorytmow lacznie: {lacznie})")


# --------------------------------------------------------------------------
# Konsola
# --------------------------------------------------------------------------
def opis_statystyk(nazwa, dlugosci, wygrane, czasy, szerokosc=22):
    """Dwie linie: statystyki dlugosci tras (min, srednia, odch. std., wygrane)
    oraz czas pojedynczego uruchomienia (najkrotszy, najdluzszy, srednia) w ms."""
    tablica = np.array(dlugosci)
    ms = np.array(czasy) * 1000
    wygrane_tekst = "" if wygrane is None else f" | wygrane: {wygrane}/{len(tablica)}"
    return (f"  {nazwa:{szerokosc}s} | min: {tablica.min():.2f} | srednia: {tablica.mean():.2f} | "
            f"odch.std: {tablica.std():.2f}{wygrane_tekst}\n"
            f"  {'':{szerokosc}s} | czas [ms]: najkrotszy {ms.min():.3f} | najdluzszy {ms.max():.3f} | "
            f"srednia {ms.mean():.3f}")


def wypisz_statystyki(instancje, k_instancji, nazwy, dlugosci, czasy, wygrane, remisy):
    for plik, macierz in instancje.items():
        liczba = len(dlugosci[plik][nazwy[0]])
        if liczba == 0:
            continue
        n = len(macierz)
        opis_k = "auto" if k_instancji[plik] is None else k_instancji[plik]
        print(f"Instancja {plik} ({n}x{n}), k: {opis_k} (uruchomien: {liczba}, remisy: {remisy[plik]})")
        for nazwa in nazwy:
            print(opis_statystyk(nazwa, dlugosci[plik][nazwa], wygrane[plik][nazwa], czasy[plik][nazwa]))


# --------------------------------------------------------------------------
# Tryb 2: badanie wplywu parametrow
# --------------------------------------------------------------------------
def serie_uruchomien(funkcja, macierz, liczba_powtorzen, start=None, zapis=None):
    """Uruchamia funkcja(macierz, start) wielokrotnie; start=None -> losowe miasto w kazdym
    uruchomieniu. zapis = (dziennik, statystyki, instancja, algorytm, parametry) -> wyniki trafiaja do
    dziennika rekordow i do statystyk kumulowanych. Zwraca (dlugosci tras, czasy uruchomien w sekundach)."""
    dlugosci, czasy = [], []
    for _ in range(liczba_powtorzen):
        miasto = start if start is not None else random.randrange(len(macierz))
        t0 = time.perf_counter()
        trasa, dlugosc = funkcja(macierz, miasto)
        czas = time.perf_counter() - t0
        czasy.append(czas)
        dlugosci.append(dlugosc)
        if zapis is not None:
            dziennik, statystyki, instancja, algorytm, parametry = zapis
            dziennik.zglos(instancja, algorytm, parametry, trasa, dlugosc)
            statystyki.dodaj(instancja, algorytm, parametry, dlugosc, czas)
    return dlugosci, czasy


def wypisz_tabele(naglowek, wiersze):
    """wiersze: lista (etykieta, dlugosci, czasy w sekundach)."""
    print(f"\n{naglowek}")
    print(f"  {'wartosc':34s} | {'min':>10s} | {'srednia':>10s} | {'odch.std':>9s} | "
          f"czas [ms]: najkrotszy / najdluzszy / srednia")
    for etykieta, dlugosci, czasy in wiersze:
        d = np.array(dlugosci)
        ms = np.array(czasy) * 1000
        print(f"  {etykieta:34s} | {d.min():10.2f} | {d.mean():10.2f} | {d.std():9.2f} | "
              f"{ms.min():9.3f} / {ms.max():9.3f} / {ms.mean():9.3f}")


def badaj_parametry(instancje, dziennik, statystyki, tryb3=False):
    """Dla kazdej instancji bada liczbe grup k oraz miasto startowe (4 miasta); badany jest jeden
    parametr naraz, drugi ma wartosc domyslna.
    Tryb 2: k = 5, 10, 20, auto; miasto startowe przy k=auto; start losowy przy badaniu k.
    Tryb 3: k = 5, 10, 20 (bez auto); miasto startowe przy k=K_TRYB_3 (10) zamiast auto."""
    tekst = input("Ile powtorzen dla kazdej wartosci parametru (N)? (Enter = 100): ").strip()
    if not tekst:
        liczba = 100
    elif tekst.isdigit() and int(tekst) >= 1:
        liczba = int(tekst)
    else:
        print("Podaj liczbe calkowita >= 1.")
        return
    lista_k = [k for k in K_DO_BADANIA if k is not None] if tryb3 else list(K_DO_BADANIA)
    k_startowe = K_TRYB_3 if tryb3 else None            # k uzywane przy badaniu miasta startowego
    opis_k_startowego = "auto" if k_startowe is None else k_startowe
    wartosci_domyslne = {"k": f"k={opis_k_startowego}", "start": "start losowy"}

    def pozostale(badany):
        """Opis parametrow trzymanych na wartosciach domyslnych (bez badanego)."""
        return "pozostale: " + ", ".join(v for nazwa, v in wartosci_domyslne.items() if nazwa != badany)

    for plik, macierz in instancje.items():
        n = len(macierz)
        print(f"\n##### {plik} ({n}x{n}) #####")

        def zapis(algorytm, k=None, start="losowy"):
            return (dziennik, statystyki, plik, algorytm, opis_parametrow(algorytm, k, start))

        dl, cz = serie_uruchomien(nn_podstawowy, macierz, liczba, zapis=zapis("NN"))
        nn_wiersz = ("NN (odniesienie, start losowy)", dl, cz)

        # 1) liczba grup k
        wiersze = [nn_wiersz]
        for k in lista_k:
            dl, cz = serie_uruchomien(lambda m, s, k=k: nn_z_grupami(m, k, s), macierz, liczba,
                                      zapis=zapis("NN z grupami", k))
            wiersze.append((f"NN z grupami, k={'auto' if k is None else k}", dl, cz))
        wypisz_tabele(f"--- parametr: liczba grup k (powtorzen: {liczba}; {pozostale('k')}) ---", wiersze)

        # 2) miasto startowe (4 stale miasta; NN jest deterministyczny, wiec 1 uruchomienie)
        starty = [0, n // 3, 2 * n // 3, n - 1]
        wiersze = []
        for st in starty:
            dl, cz = serie_uruchomien(nn_podstawowy, macierz, 1, start=st, zapis=zapis("NN", None, st + 1))
            wiersze.append((f"NN, start={st + 1}", dl, cz))
            dl, cz = serie_uruchomien(lambda m, s: nn_z_grupami(m, k_startowe, s), macierz, liczba, start=st,
                                      zapis=zapis("NN z grupami", k_startowe, st + 1))
            wiersze.append((f"NN z grupami ({'auto' if k_startowe is None else 'k=' + str(k_startowe)}), "
                            f"start={st + 1}", dl, cz))
        wypisz_tabele(f"--- parametr: miasto startowe (NN: 1 uruchomienie, grupy: powtorzen {liczba}; "
                      f"{pozostale('start')}) ---", wiersze)
        statystyki.zapisz()

    print("\nKoniec badania parametrow.")


# --------------------------------------------------------------------------
# Tryb 1: uruchomienia algorytmow
# --------------------------------------------------------------------------
def uruchom_sesje(instancje, dziennik, statystyki):
    print("\nTryb: 1 = uruchomienia algorytmow\n"
          "      2 = badanie parametrow (k = 5/10/20/auto, miasto startowe przy k=auto)\n"
          f"      3 = badanie parametrow bez k=auto (k = 5/10/20, miasto startowe przy k={K_TRYB_3})")
    tryb = input("Wybierz tryb (Enter = 1): ").strip()
    if tryb in ("2", "3"):
        badaj_parametry(instancje, dziennik, statystyki, tryb3=(tryb == "3"))
        return

    # liczba grup k ustawiana osobno dla kazdej instancji (Enter = automatycznie, sylwetka)
    k_instancji = {}
    for plik, macierz in instancje.items():
        n = len(macierz)
        tekst_k = input(f"Liczba grup k dla {plik} (1..{n}, Enter = automatycznie, sylwetka): ").strip()
        if tekst_k and not (tekst_k.isdigit() and 1 <= int(tekst_k) <= n):
            print(f"  Niepoprawne k - dla {plik} uzyto trybu automatycznego.")
        k_instancji[plik] = int(tekst_k) if tekst_k.isdigit() and 1 <= int(tekst_k) <= n else None

    algorytmy = {
        "NN": lambda m, s, k: nn_podstawowy(m, s),
        "NN z grupami": lambda m, s, k: nn_z_grupami(m, k, s),
    }
    nazwy = list(algorytmy)

    # statystyki osobno dla kazdej instancji i kazdego algorytmu
    dlugosci = {p: {nazwa: [] for nazwa in nazwy} for p in instancje}
    czasy = {p: {nazwa: [] for nazwa in nazwy} for p in instancje}       # czasy pojedynczych uruchomien [s]
    wygrane = {p: {nazwa: 0 for nazwa in nazwy} for p in instancje}
    remisy = {p: 0 for p in instancje}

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
            parametry_grup = opis_parametrow("NN z grupami", k_instancji[plik])
            # macierz = losowa_macierz(rozmiar)                  # (wylaczone) nowa macierz w kazdym losowaniu
            for _ in range(liczba_uruchomien):
                # kazde uruchomienie: kazdy algorytm raz, wspolne miasto startowe
                start = random.randrange(n)
                wyniki = {}
                for nazwa, funkcja in algorytmy.items():
                    t0 = time.perf_counter()
                    trasa, dlugosc = funkcja(macierz, start, k_instancji[plik])
                    czas = time.perf_counter() - t0
                    czasy[plik][nazwa].append(czas)
                    wyniki[nazwa] = dlugosc
                    dlugosci[plik][nazwa].append(dlugosc)
                    parametry = opis_parametrow(nazwa, k_instancji[plik])
                    dziennik.zglos(plik, nazwa, parametry, trasa, dlugosc)
                    statystyki.dodaj(plik, nazwa, parametry, dlugosc, czas)
                minimum = min(wyniki.values())
                zwyciezcy = [nazwa for nazwa, d in wyniki.items() if d <= minimum + 1e-9]
                if len(zwyciezcy) == 1:
                    wygrane[plik][zwyciezcy[0]] += 1
                else:
                    remisy[plik] += 1
                statystyki.porownanie_uruchomienia(plik, parametry_grup, zwyciezcy[0] if len(zwyciezcy) == 1 else None)
            statystyki.zapisz()
            print(f"  ... gotowe {plik}")

        print()
        wypisz_statystyki(instancje, k_instancji, nazwy, dlugosci, czasy, wygrane, remisy)

    print("\n=== Wyniki sesji ===")
    wypisz_statystyki(instancje, k_instancji, nazwy, dlugosci, czasy, wygrane, remisy)


# --------------------------------------------------------------------------
# Algorytm 2: wspinaczka z multistartem (analogicznie do trybu 1)
# --------------------------------------------------------------------------
def uruchom_wspinaczke(instancje, dziennik, statystyki):
    """Wspinaczka klasyczna (losowa trasa startowa) i wspinaczka ze startem z NN z grupami (k = 5/10/20)
    uruchamiane razem, zeby mozna je bylo porownac (wygrane liczone w obrebie jednego uruchomienia)."""
    # liczba restartow R ustawiana osobno dla kazdej instancji (Enter = domyslnie)
    restarty = {}
    for plik, macierz in instancje.items():
        tekst_r = input(f"Liczba restartow R dla {plik} (Enter = {RESTARTY_DOMYSLNIE}): ").strip()
        if tekst_r and not (tekst_r.isdigit() and int(tekst_r) >= 1):
            print(f"  Niepoprawne R - dla {plik} uzyto {RESTARTY_DOMYSLNIE}.")
        restarty[plik] = int(tekst_r) if tekst_r.isdigit() and int(tekst_r) >= 1 else RESTARTY_DOMYSLNIE

    # warianty: (etykieta w konsoli, nazwa algorytmu w plikach, k startowe lub None)
    warianty = [("Wspinaczka klasyczna", NAZWA_WSPINACZKI, None)]
    warianty += [(f"Wsp. start NN grupy k={k}", NAZWA_WSPINACZKI_GRUPY, k) for k in K_WSPINACZKA]
    etykiety = [w[0] for w in warianty]

    dlugosci = {p: {e: [] for e in etykiety} for p in instancje}
    czasy = {p: {e: [] for e in etykiety} for p in instancje}
    wygrane = {p: {e: 0 for e in etykiety} for p in instancje}
    remisy = {p: 0 for p in instancje}

    def wypisz():
        for plik, macierz in instancje.items():
            liczba = len(dlugosci[plik][etykiety[0]])
            if liczba == 0:
                continue
            n = len(macierz)
            print(f"Instancja {plik} ({n}x{n}), R: {restarty[plik]} (uruchomien: {liczba}, remisy: {remisy[plik]})")
            for e in etykiety:
                print(opis_statystyk(e, dlugosci[plik][e], wygrane[plik][e], czasy[plik][e], szerokosc=26))

    while True:
        tekst = input("\nIle razy uruchomic wspinaczki na kazdej instancji (N)? (Enter = koniec): ").strip()
        if not tekst:
            break
        if not tekst.isdigit() or int(tekst) < 1:
            print("Podaj liczbe calkowita >= 1.")
            continue
        for plik, macierz in instancje.items():
            for _ in range(int(tekst)):
                wyniki = {}
                for etykieta, algorytm, k_start in warianty:
                    t0 = time.perf_counter()
                    trasa, dlugosc = wspinaczka_multistart(macierz, restarty[plik], k_start)
                    czas = time.perf_counter() - t0
                    parametry = opis_wspinaczki(restarty[plik], k_start)
                    czasy[plik][etykieta].append(czas)
                    dlugosci[plik][etykieta].append(dlugosc)
                    wyniki[etykieta] = dlugosc
                    dziennik.zglos(plik, algorytm, parametry, trasa, dlugosc)
                    statystyki.dodaj(plik, algorytm, parametry, dlugosc, czas)
                minimum = min(wyniki.values())
                zwyciezcy = [e for e, d in wyniki.items() if d <= minimum + 1e-9]
                if len(zwyciezcy) == 1:
                    wygrane[plik][zwyciezcy[0]] += 1
                else:
                    remisy[plik] += 1
            statystyki.zapisz()
            print(f"  ... gotowe {plik}")
        print()
        wypisz()

    print("\n=== Wyniki sesji ===")
    wypisz()


# --------------------------------------------------------------------------
# Algorytm 3: symulowane wyzarzanie (SA)
# --------------------------------------------------------------------------
def uruchom_sa(instancje, dziennik, statystyki):
    print("\nTyp ruchu dla SA: 1 = invert (domyslnie), 2 = swap, 3 = insert")
    wybor_ruchu = input("Wybierz ruch (Enter = 1): ").strip()
    mapa_ruchow = {"1": "invert", "2": "swap", "3": "insert"}
    typ_ruchu = mapa_ruchow.get(wybor_ruchu, "invert")

    tekst_t0 = input("Temperatura poczatkowa T0 (Enter = automatycznie z reguly 80%): ").strip()
    t0_reczne = float(tekst_t0.replace(",", ".")) if tekst_t0 else None

    tekst_alfa = input(f"Wspolczynnik chlodzenia alfa (Enter = {SA_ALFA_DOMYSLNIE}): ").strip()
    alfa = float(tekst_alfa.replace(",", ".")) if tekst_alfa else SA_ALFA_DOMYSLNIE

    tekst_L = input(f"Liczba losowan L na poziom temperatury (Enter = {SA_L_DOMYSLNIE}): ").strip()
    L = int(tekst_L) if tekst_L.isdigit() and int(tekst_L) >= 1 else SA_L_DOMYSLNIE

    tekst_tmin = input(f"Temperatura koncowa Tmin (Enter = {SA_TMIN_DOMYSLNIE}): ").strip()
    tmin = float(tekst_tmin.replace(",", ".")) if tekst_tmin else SA_TMIN_DOMYSLNIE

    tekst_ziarno = input("Ziarno generatora dla pierwszego uruchomienia (Enter = losowe): ").strip()
    ziarno_bazowe = int(tekst_ziarno) if tekst_ziarno.isdigit() else None

    dlugosci = {p: [] for p in instancje}
    czasy = {p: [] for p in instancje}

    while True:
        tekst_n = input("\nIle razy uruchomic SA na kazdej instancji (N)? (Enter = koniec): ").strip()
        if not tekst_n:
            break
        if not tekst_n.isdigit() or int(tekst_n) < 1:
            print("Podaj liczbe calkowita >= 1.")
            continue
        liczba = int(tekst_n)

        for plik, macierz in instancje.items():
            for nr in range(liczba):
                ziarno = None if ziarno_bazowe is None else ziarno_bazowe + nr
                t0_czas = time.perf_counter()
                trasa, dlugosc, uzyte_t0 = symulowane_wyzarzanie(
                    macierz, t0=t0_reczne, alfa=alfa, L=L, tmin=tmin,
                    typ_ruchu=typ_ruchu, ziarno=ziarno
                )
                czas = time.perf_counter() - t0_czas
                czasy[plik].append(czas)
                dlugosci[plik].append(dlugosc)
                parametry = opis_sa(typ_ruchu, uzyte_t0, alfa, L, tmin, auto_t0=(t0_reczne is None))
                dziennik.zglos(plik, NAZWA_SA, parametry, trasa, dlugosc)
                statystyki.dodaj(plik, NAZWA_SA, parametry, dlugosc, czas)
            statystyki.zapisz()
            print(f"  ... gotowe {plik}")

        print()
        for plik in instancje:
            if dlugosci[plik]:
                opis_t0_konsola = "auto" if t0_reczne is None else f"{t0_reczne:g}"
                print(f"Instancja {plik}, ruch={typ_ruchu}, T0={opis_t0_konsola}, alfa={alfa}, L={L}, Tmin={tmin} "
                      f"(uruchomien: {len(dlugosci[plik])})")
                print(opis_statystyk(NAZWA_SA, dlugosci[plik], None, czasy[plik], szerokosc=24))


def opis_sa(typ_ruchu, t0, alfa, L, tmin, auto_t0=False):
    """Tekst parametrow SA uzywany jako klucz w dzienniku rekordow i statystykach."""
    opis_t0 = "auto" if auto_t0 else f"{t0:g}"
    return f"ruch={typ_ruchu}, T0={opis_t0}, alfa={alfa}, L={L}, Tmin={tmin}"


# --------------------------------------------------------------------------
# Wybór algorytmu do uruchomienia
# --------------------------------------------------------------------------
def wybierz_i_uruchom(instancje, dziennik, statystyki):
    print("\nAlgorytm: 1 = NN i NN z grupami\n"
          "          2 = wspinaczki z multistartem (2-opt): klasyczna (losowy start) i ze startem z NN z grupami\n"
          f"              (k = {'/'.join(map(str, K_WSPINACZKA))}), porownywane ze soba\n"
          "          3 = symulowane wyzarzanie (SA) z wyborem ruchu (invert / swap / insert)")
    wybor = input("Wybierz algorytm (Enter = 1): ").strip()
    if wybor == "2":
        uruchom_wspinaczke(instancje, dziennik, statystyki)
    elif wybor == "3":
        uruchom_sa(instancje, dziennik, statystyki)
    else:
        uruchom_sesje(instancje, dziennik, statystyki)


def main():
    instancje = wczytaj_instancje()
    dziennik = DziennikRekordow(PLIK_REKORDOW)
    statystyki = Statystyki(PLIK_STATYSTYK, PLIK_STATYSTYK_CSV)
    print(f"Dziennik rekordow: {os.path.basename(PLIK_REKORDOW)} (wczytano wpisow: {dziennik.wczytane})")
    print(f"Statystyki kumulowane: {os.path.basename(PLIK_STATYSTYK_CSV)} (wczytano uruchomien: {statystyki.wczytane})")
    try:
        wybierz_i_uruchom(instancje, dziennik, statystyki)
    finally:
        dziennik.zamknij()          # zapis oczekujacych rekordow takze przy przerwaniu (Ctrl+C)
        statystyki.zamknij()


if __name__ == "__main__":
    main()
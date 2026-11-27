"""Ćwiczenie 2. Sieć Hopfielda jako pamięć skojarzeniowa - wersja TensorFlow.

Uruchomienie:  python cw2_hopfield_tf.py

TensorFlow nie zawiera gotowej sieci Hopfielda, dlatego jest ona zbudowana na tensorach
(klasa SiecHopfielda). Program bada odtwarzanie zaszumionych liter (mode = "noise"),
pojemność pamięci ("capacity"), wpływ podobieństwa liter ("similarity") i fałszywe
atraktory ("attractors"). Wyniki są dopisywane do pliku wyniki_cw2.csv, a wykresy
zapisywane w podkatalogu wykresy/ (obok tego pliku).
"""
import csv
import math
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")       # mniej komunikatów TensorFlow w konsoli

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

tf.get_logger().setLevel("ERROR")                       # bez ostrzeżeń TensorFlow (np. o braku GPU)

# ============================== PARAMETRY ==============================
letters = "ACHY"                       # zapamiętane litery
p_list = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]   # poziomy szumu
n_trials = 100                         # liczba prób na literę i poziom szumu
max_steps = 1000                       # maksymalna liczba kroków symulacji (koniec wcześniej, gdy stany są ustalone)
mode = "noise"                         # tryb: "noise", "capacity", "similarity", "attractors"
K_list = list(range(2, 13))            # tryb capacity: liczby zapamiętywanych liter
n_sets = 20                            # tryb capacity: liczba losowych zestawów dla każdego K
p_cap = 0.1                            # tryb capacity: poziom szumu
similarity_sets = {"podobne": "BEFPR", "różne": "ILOTX"}   # tryb similarity: porównywane zestawy liter
n_random = 1000                        # tryb attractors: liczba losowych stanów początkowych
rule = "projection"                    # reguła wyznaczania wag: "projection" (rzutowa) albo "hebb"
seed = 1                               # ziarno losowe

P_DEMO = 0.20                          # szum w pokazie odtwarzania jednej litery i w tabeli liter
GAIN, DECAY = math.exp(0.15), math.exp(-1.5)   # reguła rzutowa: wzmocnienie i tłumienie jak w newhop
# =======================================================================

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "dane" / "litery5x7.csv"
PLOTS = HERE / "wykresy"
LETTERS = [chr(ord("A") + i) for i in range(26)]
N = 35                                 # liczba neuronów = liczba pikseli obrazu 5x7
CATEGORIES = ["poprawny wzorzec", "inny wzorzec", "negatyw wzorca", "fałszywy atraktor", "brak ustalenia"]


# ------------------------------- dane ---------------------------------
def wczytaj_litery():
    """Macierz 26x35 w kodowaniu bipolarnym: -1 piksel biały, +1 piksel czarny."""
    x = np.loadtxt(DATA, delimiter=",", skiprows=1, usecols=range(1, 36), dtype=np.float32)
    return 2 * x - 1


def zaszum(x, p, rng):
    """Odwraca każdy piksel (zmienia jego znak) niezależnie z prawdopodobieństwem p."""
    return np.where(rng.random(x.shape) < p, -x, x).astype(np.float32)


def hamming(a, b):
    """Odległości Hamminga między wierszami a i wierszami b (obrazy w kodowaniu +-1)."""
    return (a[:, None, :] != b[None, :, :]).sum(axis=2)


# ------------------------------- sieć ---------------------------------
class SiecHopfielda:
    """Sieć Hopfielda na tensorach: 35 neuronów połączonych każdy z każdym, aktualizacja synchroniczna."""

    def __init__(self, wzorce, rule):
        wzorce = tf.constant(wzorce, dtype=tf.float32)         # K x 35, wartości +-1
        if rule == "projection":
            # Reguła rzutowa: P rzutuje dowolny stan na podprzestrzeń rozpiętą przez wzorce.
            # Składowa stanu leżąca w tej podprzestrzeni jest w każdym kroku wzmacniana,
            # a pozostała tłumiona; funkcja satlins ogranicza stan do przedziału [-1, 1].
            P = tf.linalg.pinv(wzorce) @ wzorce
            self.W = GAIN * P + DECAY * (tf.eye(N) - P)
            self.aktywacja = lambda u: tf.clip_by_value(u, -1.0, 1.0)
        elif rule == "hebb":
            # Reguła Hebba z wykładu: w_ij = (1/N) * suma po wzorcach x_i x_j, bez połączeń własnych;
            # funkcja aktywacji: znak (stan neuronu to zawsze -1 albo +1).
            W = tf.transpose(wzorce) @ wzorce / N
            self.W = tf.linalg.set_diag(W, tf.zeros(N))
            self.aktywacja = lambda u: tf.where(u >= 0, 1.0, -1.0)
        else:
            raise ValueError(f"Nieznana reguła: {rule}")

    def krok(self, stan):
        """Jeden krok sieci: wszystkie neurony zmieniają stan jednocześnie."""
        return self.aktywacja(tf.matmul(stan, self.W, transpose_b=True))

    def symuluj(self, stan0, kroki, pokaz=()):
        """Symuluje B sieci jednocześnie (wiersze stan0) przez co najwyżej `kroki` kroków.
        Stan jest ustalony, gdy przestał się zmieniać (dwa kolejne stany są identyczne) - wtedy nie zmieni
        się już nigdy, więc symulacja kończy się wcześniej, gdy ustalone są wszystkie stany.
        Pamiętany jest tylko stan bieżący i poprzedni, a nie cała historia.
        Zwraca słownik: "stan" - stany końcowe (B x 35), "ustalony" - czy stan jest ustalony,
        "kroki" - numer kroku, w którym obraz zmienił się po raz ostatni, "wykonane" - liczba
        wykonanych kroków, "pokaz" - stany w krokach z listy `pokaz` (do wykresu przebiegu)."""
        stan = tf.constant(stan0, dtype=tf.float32)
        ustalony = np.zeros(len(stan), dtype=bool)
        ostatnia_zmiana = np.zeros(len(stan), dtype=int)
        zapamietane = {0: stan.numpy()} if 0 in pokaz else {}
        t = 0
        while t < kroki and not ustalony.all():
            t += 1
            nowy = self.krok(stan)
            ostatnia_zmiana[tf.reduce_any((nowy >= 0) != (stan >= 0), axis=1).numpy()] = t     # obraz zmienił się w kroku t
            ustalony = tf.reduce_all(nowy == stan, axis=1).numpy()                 # w tym kroku nie zmienił się żaden neuron
            stan = nowy
            if t in pokaz:
                zapamietane[t] = stan.numpy()
        return {"stan": stan.numpy(), "ustalony": ustalony, "kroki": ostatnia_zmiana, "wykonane": t,
                "pokaz": zapamietane}


def obraz(stan):
    """Zamienia stan sieci na obraz +-1 funkcją znaku."""
    return np.where(stan >= 0, 1.0, -1.0).astype(np.float32)


def analizuj(wynik, zestaw, cel):
    """Klasyfikuje stany końcowe symulacji (wynik funkcji symuluj). zestaw: zapamiętane wzorce (K x 35);
    cel: numer wzorca, od którego zaczęto (albo -1, gdy stan początkowy był losowy).
    Zwraca: kategorię (0-4, jak w CATEGORIES) i obraz końcowy."""
    koncowy = obraz(wynik["stan"])
    do_wzorca = hamming(koncowy, zestaw)                       # odległości do zapamiętanych liter
    do_negatywu = hamming(koncowy, -zestaw)
    kat = np.full(len(koncowy), 3)                             # domyślnie: fałszywy atraktor
    kat[(do_negatywu == 0).any(axis=1)] = 2
    kat[(do_wzorca == 0).any(axis=1)] = 1
    kat[(cel >= 0) & (do_wzorca[np.arange(len(koncowy)), np.maximum(cel, 0)] == 0)] = 0
    kat[~wynik["ustalony"]] = 4                                # oscylacja albo bardzo wolna zbieżność
    return kat, koncowy


def srednie_kroki(wynik):
    """Średni numer kroku ostatniej zmiany obrazu, liczony dla stanów ustalonych (nan, gdy ich nie ma)."""
    return wynik["kroki"][wynik["ustalony"]].mean() if wynik["ustalony"].any() else float("nan")


def zestaw_liter(wzorce, nazwy):
    return wzorce[[LETTERS.index(c) for c in nazwy]]


# ----------------------- badanie jednego zestawu ----------------------
def test_szumu(zestaw, poziomy, rng):
    """Dla każdego poziomu szumu: n_trials zaszumionych kopii każdej litery -> sieć -> statystyki."""
    siec = SiecHopfielda(zestaw, rule)
    K = len(zestaw)
    cel = np.repeat(np.arange(K), n_trials)
    wiersze = []
    for p in poziomy:
        start = zaszum(zestaw[cel], p, rng)
        wynik = siec.symuluj(start, max_steps)
        kat, koncowy = analizuj(wynik, zestaw, cel)
        wzorzec = hamming(start, zestaw).argmin(axis=1) == cel             # punkt odniesienia
        wiersze.append({
            "p": p, "poprawne": 100 * np.mean(kat == 0), "dopasowanie": 100 * np.mean(wzorzec),
            "bledne_piksele": np.mean((koncowy != zestaw[cel]).sum(axis=1)), "kroki": srednie_kroki(wynik),
            "kategorie": [100 * np.mean(kat == k) for k in range(5)],
            "litery": [100 * np.mean(kat[cel == k] == 0) for k in range(K)],
            "kat": kat, "koncowy": koncowy, "cel": cel})
    return siec, wiersze


def stabilnosc(siec, zestaw):
    """Które zapamiętane litery są stanami stabilnymi sieci."""
    kat, _ = analizuj(siec.symuluj(zestaw, max_steps), zestaw, np.arange(len(zestaw)))
    return kat == 0


def opis_zestawu(zestaw, nazwy):
    d = hamming(zestaw, zestaw)
    print(f"\nOdległości Hamminga między zapamiętanymi literami ({nazwy}):")
    print("    " + " ".join(f"{c:>2}" for c in nazwy))
    for i, c in enumerate(nazwy):
        print(f"  {c} " + " ".join(f"{v:>2}" for v in d[i]))
    poza = d[~np.eye(len(nazwy), dtype=bool)]
    print(f"najmniejsza odległość: {poza.min()}, średnia: {poza.mean():.1f}")
    return poza.min(), poza.mean()


# ------------------------------ wykresy -------------------------------
def zapisz(fig, nazwa):
    PLOTS.mkdir(exist_ok=True)
    fig.savefig(PLOTS / nazwa, dpi=150, bbox_inches="tight")


def rysuj_obraz(ax, stan, tytul):
    ax.imshow(np.asarray(stan).reshape(7, 5), cmap="gray_r", vmin=-1, vmax=1)
    ax.set(xticks=[], yticks=[])
    ax.set_title(tytul, fontsize=8)


def wykres_przebiegu(siec, zestaw, nazwy, rng):
    """Odtwarzanie pierwszej litery zestawu z szumem P_DEMO: stany sieci w wybranych krokach i stan końcowy."""
    start = zaszum(zestaw[:1], P_DEMO, rng)
    wynik = siec.symuluj(start, max_steps, pokaz=(0, 1, 2, 3, 4, 6, 8, 10, 15, 20))
    stany = {**wynik["pokaz"], wynik["wykonane"]: wynik["stan"]}       # zapamiętane kroki i stan końcowy
    kroki = sorted(stany)
    bledy = {t: int((obraz(stany[t][0]) != zestaw[0]).sum()) for t in kroki}
    fig, osie = plt.subplots(1, len(kroki), figsize=(1.3 * len(kroki), 2.3), squeeze=False)
    for ax, t in zip(osie[0], kroki):
        rysuj_obraz(ax, stany[t][0], f"krok {t}\nbłędne: {bledy[t]}")
    fig.suptitle(f"Odtwarzanie litery {nazwy[0]} przy p = {P_DEMO:.2f} (odcień szarości = stan neuronu)", fontsize=10)
    zapisz(fig, "cw2_przebieg.png")
    print(f"\nPrzebieg odtwarzania litery {nazwy[0]} przy p = {P_DEMO:.2f}: błędne piksele w krokach "
          + ", ".join(f"{t}: {bledy[t]}" for t in kroki))
    print(f"Symulacja zakończona po {wynik['wykonane']} krokach: "
          + (f"stan ustalony, ostatnia zmiana obrazu w kroku {wynik['kroki'][0]}" if wynik["ustalony"][0] else "brak ustalenia"))


def wykres_odtwarzania(serie, tytul, nazwa):
    """serie: lista (etykieta, wiersze z test_szumu); sieć linią ciągłą, dopasowanie do wzorca przerywaną."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    znaczniki = "os^Dv"
    for k, (etykieta, wiersze) in enumerate(serie):
        p = [w["p"] for w in wiersze]
        ax.plot(p, [w["poprawne"] for w in wiersze], color=f"C{k}", marker=znaczniki[k % 5], label=f"{etykieta}: sieć Hopfielda")
        ax.plot(p, [w["dopasowanie"] for w in wiersze], color=f"C{k}", ls="--", marker="x",
                label=f"{etykieta}: dopasowanie do wzorca")
    ax.set(xlabel="poziom szumu p", ylabel="litery odtworzone poprawnie [%]", ylim=(0, 102), title=tytul)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")
    zapisz(fig, nazwa)


def wykres_kategorii(wiersze):
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    p = [w["p"] for w in wiersze]
    dol = np.zeros(len(p))
    kreskowanie = ["", "//", "..", "xx", "\\\\"]
    for k, nazwa in enumerate(CATEGORIES):
        udzial = np.array([w["kategorie"][k] for w in wiersze])
        ax.bar(p, udzial, width=0.035, bottom=dol, label=nazwa, hatch=kreskowanie[k], edgecolor="black", linewidth=0.5)
        dol += udzial
    ax.set(xlabel="poziom szumu p", ylabel="udział stanów końcowych [%]", title="Kategorie stanów końcowych")
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
    zapisz(fig, "cw2_kategorie.png")


# ------------------------------ wyniki --------------------------------
def dopisz_csv(naglowek, wiersze):
    plik = HERE / "wyniki_cw2.csv"
    nowy = not plik.exists()
    with open(plik, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if nowy:
            w.writerow(["wersja", "mode", "rule", "seed", "zestaw", "wielkosc"] + naglowek)
        w.writerows(wiersze)


NAGLOWEK = (["p", "poprawne", "dopasowanie", "bledne_piksele", "kroki", "stabilne", "min_hamming"]
            + ["kat_" + c.replace(" ", "_") for c in CATEGORIES])


def wiersz_csv(tryb, nazwy, w, stabilne="", min_hamming=""):
    return (["tensorflow", tryb, rule, seed, nazwy, len(nazwy), w["p"], f"{w['poprawne']:.2f}", f"{w['dopasowanie']:.2f}",
             f"{w['bledne_piksele']:.3f}", f"{w['kroki']:.2f}", stabilne, min_hamming]
            + [f"{v:.2f}" for v in w["kategorie"]])


def wypisz_tabele(wiersze):
    print(f"\n{'p':>5}{'sieć [%]':>10}{'wzorzec [%]':>13}{'błędne piks.':>14}{'kroki':>7}   "
          + "  ".join(f"{c[:14]:>14}" for c in CATEGORIES))
    for w in wiersze:
        print(f"{w['p']:>5.2f}{w['poprawne']:>10.1f}{w['dopasowanie']:>13.1f}{w['bledne_piksele']:>14.2f}{w['kroki']:>7.1f}   "
              + "  ".join(f"{v:>14.1f}" for v in w["kategorie"]))


# ------------------------------- tryby --------------------------------
def tryb_noise(wzorce, rng):
    zestaw = zestaw_liter(wzorce, letters)
    najmniejsza, _ = opis_zestawu(zestaw, letters)
    siec, wiersze = test_szumu(zestaw, p_list, rng)
    stab = stabilnosc(siec, zestaw)
    print("Litery stabilne:", ", ".join(f"{c}: {'tak' if s else 'NIE'}" for c, s in zip(letters, stab)))
    wypisz_tabele(wiersze)
    wykres_przebiegu(siec, zestaw, letters, rng)
    wykres_odtwarzania([(letters, wiersze)], f"Odtwarzanie liter {letters} (reguła: {rule})", "cw2_odtwarzanie.png")
    wykres_kategorii(wiersze)
    dopisz_csv(NAGLOWEK, [wiersz_csv("noise", letters, w, f"{100 * stab.mean():.1f}", najmniejsza) for w in wiersze])


def tryb_capacity(wzorce, rng):
    print(f"\nPojemność: {n_sets} losowych zestawów dla każdego K, szum p = {p_cap}, reguła: {rule}")
    print(f"{'K':>3}{'stabilne [%]':>14}{'odtworzone [%]':>16}{'wzorzec [%]':>13}{'śr. min. odl. Hamminga':>25}")
    wyniki = []
    for K in K_list:
        zbior = []
        for _ in range(n_sets):
            nazwy = "".join(LETTERS[i] for i in sorted(rng.choice(26, K, replace=False)))
            zestaw = zestaw_liter(wzorce, nazwy)
            siec, wiersze = test_szumu(zestaw, [p_cap], rng)
            d = hamming(zestaw, zestaw)
            zbior.append((100 * stabilnosc(siec, zestaw).mean(), wiersze[0]["poprawne"], wiersze[0]["dopasowanie"],
                          d[~np.eye(K, dtype=bool)].min()))
        sr = np.mean(zbior, axis=0)
        wyniki.append((K, *sr))
        print(f"{K:>3}{sr[0]:>14.1f}{sr[1]:>16.1f}{sr[2]:>13.1f}{sr[3]:>25.2f}")
    k, stab, odtw, wz, _ = map(np.array, zip(*wyniki))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(k, stab, "s-", label="litery stabilne")
    ax.plot(k, odtw, "o-", label=f"litery odtworzone z szumu p = {p_cap}")
    ax.plot(k, wz, "kx--", label="dopasowanie do wzorca")
    ax.axvline(0.15 * N, color="gray", ls=":", label="0,15 N (reguła Hebba, wzorce losowe)")
    ax.set(xlabel="liczba zapamiętanych liter K", ylabel="[%]", ylim=(0, 102), title=f"Pojemność pamięci (reguła: {rule})")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")
    zapisz(fig, f"cw2_pojemnosc_{rule}.png")
    dopisz_csv(NAGLOWEK, [["tensorflow", "capacity", rule, seed, f"losowe x{n_sets}", K, p_cap, f"{o:.2f}", f"{w:.2f}", "", "",
                           f"{s:.2f}", f"{h:.2f}"] + [""] * 5 for K, s, o, w, h in wyniki])


def tryb_similarity(wzorce, rng):
    serie = []
    for etykieta, nazwy in similarity_sets.items():
        zestaw = zestaw_liter(wzorce, nazwy)
        print(f"\n=== Zestaw „{etykieta}”: {nazwy} ===")
        najmniejsza, _ = opis_zestawu(zestaw, nazwy)
        siec, wiersze = test_szumu(zestaw, p_list, rng)
        stab = stabilnosc(siec, zestaw)
        print("Litery stabilne:", ", ".join(f"{c}: {'tak' if s else 'NIE'}" for c, s in zip(nazwy, stab)))
        wypisz_tabele(wiersze)
        w = min(wiersze, key=lambda r: abs(r["p"] - P_DEMO))               # szczegóły dla p najbliższego P_DEMO
        print(f"\nOdtwarzanie poszczególnych liter przy p = {w['p']:.2f} i najczęstszy błędny stan końcowy:")
        for k, c in enumerate(nazwy):
            bledne = (w["cel"] == k) & (w["kat"] != 0)
            opis = "brak błędów"
            if bledne.any():
                najblizsza = hamming(w["koncowy"][bledne], zestaw).argmin(axis=1)
                stany = [f"litera {nazwy[j]}" if kat == 1 else CATEGORIES[kat]
                         for kat, j in zip(w["kat"][bledne], najblizsza)]
                najczestszy = max(set(stany), key=stany.count)
                opis = f"{najczestszy} ({100 * stany.count(najczestszy) / len(stany):.0f} % błędów)"
            print(f"  {c}: poprawnie {w['litery'][k]:5.1f} %, najczęstszy błąd: {opis}")
        serie.append((f"{etykieta} ({nazwy})", wiersze))
        dopisz_csv(NAGLOWEK, [wiersz_csv("similarity", nazwy, r, f"{100 * stab.mean():.1f}", najmniejsza) for r in wiersze])
    wykres_odtwarzania(serie, f"Litery podobne i różne (reguła: {rule})", "cw2_podobienstwo.png")


def tryb_attractors(wzorce, rng):
    zestaw = zestaw_liter(wzorce, letters)
    opis_zestawu(zestaw, letters)
    siec = SiecHopfielda(zestaw, rule)
    start = rng.choice([-1.0, 1.0], size=(n_random, N)).astype(np.float32)
    kat, koncowy = analizuj(siec.symuluj(start, max_steps), zestaw, np.full(n_random, -1))
    stany, pierwszy, liczba = np.unique(koncowy[kat != 4], axis=0, return_index=True, return_counts=True)
    kat_stanu = kat[kat != 4][pierwszy]
    print(f"\n{n_random} losowych stanów początkowych, zestaw {letters}, reguła: {rule}")
    wiersze = []
    for k in (1, 2, 3):
        nazwa = "zapamiętana litera" if k == 1 else CATEGORIES[k]
        print(f"  {nazwa:<20} różnych stanów: {np.sum(kat_stanu == k):4d}, udział prób: {100 * np.mean(kat == k):5.1f} %")
        wiersze.append(["tensorflow", "attractors", rule, seed, letters, len(letters), "", "", "", "", "", "", ""]
                       + [f"{nazwa}: {np.sum(kat_stanu == k)} stanów; {100 * np.mean(kat == k):.1f} % prób"] + [""] * 4)
    print(f"  {'brak ustalenia':<20} udział prób: {100 * np.mean(kat == 4):5.1f} %")
    dopisz_csv(NAGLOWEK, wiersze)
    kolejnosc = np.argsort(-liczba)[:12]
    fig, osie = plt.subplots(2, 6, figsize=(9.5, 5.4))
    for ax in osie.ravel():
        ax.axis("off")
    for ax, i in zip(osie.ravel(), kolejnosc):
        d = hamming(stany[i:i + 1], zestaw)[0]
        dn = hamming(stany[i:i + 1], -zestaw)[0]
        if kat_stanu[i] == 1:
            opis = f"litera {letters[d.argmin()]}"
        elif kat_stanu[i] == 2:
            opis = f"negatyw {letters[dn.argmin()]}"
        else:                                                  # w nawiasie odległość Hamminga do najbliższej litery
            opis = f"fałszywy atraktor\nnajbliżej {letters[d.argmin()]} ({d.min()})"
        ax.axis("on")
        rysuj_obraz(ax, stany[i], f"{opis}\n{liczba[i]} razy")
    fig.suptitle(f"Najczęstsze stany końcowe dla losowych stanów początkowych (zestaw {letters})", fontsize=10)
    fig.subplots_adjust(hspace=0.45)
    zapisz(fig, f"cw2_atraktory_{letters}.png")


def main():
    tf.random.set_seed(seed)
    rng = np.random.default_rng(seed)
    wzorce = wczytaj_litery()
    tryby = {"noise": tryb_noise, "capacity": tryb_capacity, "similarity": tryb_similarity, "attractors": tryb_attractors}
    if mode not in tryby:
        raise ValueError(f"Nieznany tryb: {mode}")
    tryby[mode](wzorce, rng)
    print(f"\nWyniki dopisano do {HERE / 'wyniki_cw2.csv'}; wykresy zapisano w {PLOTS}")
    if matplotlib.get_backend().lower() != "agg":
        plt.show()


if __name__ == "__main__":
    main()

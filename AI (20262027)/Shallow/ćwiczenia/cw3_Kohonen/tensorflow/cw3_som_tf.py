"""Ćwiczenie 3. Mapa samoorganizująca Kohonena - wersja TensorFlow.

Uruchomienie:  python cw3_som_tf.py

TensorFlow nie zawiera gotowej mapy Kohonena, dlatego jest ona zbudowana na tensorach
(klasa MapaKohonena): algorytm sekwencyjny z gaussowską funkcją sąsiedztwa oraz
wykładniczo malejącymi współczynnikiem uczenia i promieniem sąsiedztwa.
Program uczy mapę na obrazach liter (bez etykiet), rysuje ją, oblicza miary jakości
i trafność rozpoznawania. Wyniki są dopisywane do pliku wyniki_cw3.csv, a wykresy
zapisywane w podkatalogu wykresy/ (obok tego pliku).
"""
import csv
import math
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")       # mniej komunikatów TensorFlow w konsoli

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf

tf.get_logger().setLevel("ERROR")                       # bez ostrzeżeń TensorFlow (np. o braku GPU)

# ============================== PARAMETRY ==============================
map_size = (4, 10)        # wymiary mapy: (wiersze, kolumny)
topology = "hex"          # siatka: "hex" (heksagonalna) albo "rect" (prostokątna)
epochs = 200              # liczba przejść przez zbiór uczący
sigma0 = 3.0              # początkowy promień sąsiedztwa (funkcja gaussowska)
cover_steps = 100         # liczba epok porządkowania: w tym czasie promień sąsiedztwa maleje do SIGMA_END
lr0 = 0.5                 # początkowy współczynnik uczenia
lr_end = 0.01             # końcowy współczynnik uczenia
p_train = 0.0             # szum w danych uczących; 0 = uczenie na samych wzorcach
n_copies = 20             # liczba zaszumionych kopii każdej litery (gdy p_train > 0)
seed = 1                  # ziarno losowe

# Seria eksperymentów: nazwa badanego parametru i lista jego wartości.
# sweep_param = None oznacza jedną konfigurację, złożoną z parametrów powyżej.
sweep_param = None        # np. "map_size" albo "seed"
sweep_values = []         # np. [(3, 3), (4, 5), (4, 10), (6, 8), (10, 10)] albo [1, 2, 3]

# Ustawienia stałe dla wszystkich eksperymentów (nie zmieniaj ich między uruchomieniami)
SIGMA_END = 0.2           # końcowy promień sąsiedztwa (po fazie porządkowania uczy się już prawie tylko zwycięzca)
P_CAL, N_CAL = 0.1, 20    # zbiór kalibracyjny (etykietowanie neuronów): szum i liczba kopii każdej litery
P_TEST = [0.0, 0.1, 0.2]  # poziomy szumu w zbiorze testowym
N_TEST = 100              # liczba zaszumionych kopii każdej litery na poziom szumu
TEST_SEED = 12345         # ziarno zbiorów kalibracyjnego i testowego: te same zbiory w każdym uruchomieniu
# =======================================================================

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "dane" / "litery5x7.csv"
PLOTS = HERE / "wykresy"
LETTERS = [chr(ord("A") + i) for i in range(26)]


# ------------------------------- dane ---------------------------------
def wczytaj_litery():
    """Zwraca macierz 26x35 (wiersz = litera, piksele 0/1 czytane wierszami obrazu 7x5)."""
    return np.loadtxt(DATA, delimiter=",", skiprows=1, usecols=range(1, 36), dtype=np.float32)


def kopie_z_szumem(wzorce, p, n, rng):
    """n zaszumionych kopii każdej litery (każdy piksel odwracany z prawdopodobieństwem p) i numery liter."""
    x = np.repeat(wzorce, n, axis=0)
    return np.abs(x - (rng.random(x.shape) < p)).astype(np.float32), np.repeat(np.arange(len(wzorce)), n)


def dopasowanie_do_wzorca(x, wzorce):
    """Punkt odniesienia (jak w ćwiczeniu 1): numer wzorca o najmniejszej odległości Hamminga."""
    return np.abs(x[:, None, :] - wzorce[None, :, :]).sum(axis=2).argmin(axis=1)


# ------------------------------- mapa ---------------------------------
def odleglosci(a, b):
    """Odległości euklidesowe między wierszami tensora a i wierszami tensora b."""
    return tf.norm(a[:, None, :] - b[None, :, :], axis=2)


class MapaKohonena:
    """Mapa samoorganizująca na tensorach: neurony na siatce, każdy z wektorem 35 wag."""

    def __init__(self, rows, cols, topology, n_in, seed):
        r, c = np.meshgrid(np.arange(rows), np.arange(cols), indexing="ij")
        r, c = r.flatten().astype(np.float32), c.flatten().astype(np.float32)
        if topology == "hex":                              # co drugi wiersz przesunięty o pół oczka
            pos = np.stack([c + 0.5 * (r % 2), r * math.sqrt(3) / 2], axis=1)
        elif topology == "rect":
            pos = np.stack([c, r], axis=1)
        else:
            raise ValueError(f"Nieznana topologia: {topology}")
        self.pos = tf.constant(pos, dtype=tf.float32)
        self.odl_siatki = odleglosci(self.pos, self.pos)   # odległości neuronów na siatce
        self.W = tf.Variable(tf.random.stateless_uniform((rows * cols, n_in), seed=(seed, 0)))   # losowe wagi z [0, 1]

    def zwyciezcy(self, x, ile=1):
        """Numery `ile` neuronów o wagach najbliższych każdemu obrazowi (pierwszy to neuron zwycięski)."""
        return tf.math.top_k(-odleglosci(tf.constant(x, dtype=tf.float32), self.W), k=ile).indices

    @tf.function
    def epoka(self, x, sigma, wsp):
        """Jedno przejście przez zbiór uczący (obrazy w kolejności podanej w x)."""
        for i in tf.range(tf.shape(x)[0]):
            zwyciezca = tf.argmin(tf.reduce_sum((self.W - x[i]) ** 2, axis=1))            # rywalizacja
            sasiedztwo = tf.exp(-tf.gather(self.odl_siatki, zwyciezca) ** 2 / (2.0 * sigma ** 2))
            self.W.assign_add(wsp * sasiedztwo[:, None] * (x[i] - self.W))               # zbliżenie do obrazu

    def ucz(self, x, cfg, rng):
        for epoka in range(cfg["epochs"]):
            # Promień sąsiedztwa maleje wykładniczo przez cover_steps epok (faza porządkowania),
            # a współczynnik uczenia - przez całe uczenie.
            postep = min(epoka / cfg["cover_steps"], 1.0)
            sigma = cfg["sigma0"] * (SIGMA_END / cfg["sigma0"]) ** postep if cfg["sigma0"] > SIGMA_END else cfg["sigma0"]
            wsp = cfg["lr0"] * (cfg["lr_end"] / cfg["lr0"]) ** (epoka / max(cfg["epochs"] - 1, 1))
            kolejnosc = rng.permutation(len(x))                        # obrazy w losowej kolejności
            self.epoka(tf.constant(x[kolejnosc]), tf.constant(sigma, tf.float32), tf.constant(wsp, tf.float32))


# ------------------------------ miary ---------------------------------
def miary_jakosci(mapa, x_ucz, wzorce):
    najlepsze = mapa.zwyciezcy(x_ucz, 2).numpy()
    qe = float(tf.reduce_mean(tf.reduce_min(odleglosci(tf.constant(x_ucz), mapa.W), axis=1)))   # błąd kwantyzacji
    te = float(np.mean(mapa.odl_siatki.numpy()[najlepsze[:, 0], najlepsze[:, 1]] > 1.01))       # błąd topograficzny
    bmu_liter = mapa.zwyciezcy(wzorce)[:, 0].numpy()
    ile_liter = np.bincount(bmu_liter, minlength=mapa.W.shape[0])
    rozdzielone = int(np.sum(ile_liter[bmu_liter] == 1))               # litery z własnym neuronem
    martwe = mapa.W.shape[0] - len(np.unique(najlepsze[:, 0]))             # neurony bez żadnego obrazu uczącego
    return qe, 100 * te, rozdzielone, martwe, bmu_liter


def etykiety_neuronow(mapa, x_cal, y_cal):
    """Każdy neuron dostaje etykietę litery, która najczęściej go aktywuje (-1: brak trafień)."""
    bmu = mapa.zwyciezcy(x_cal)[:, 0].numpy()
    etykiety = np.full(mapa.W.shape[0], -1)
    for neuron in np.unique(bmu):
        etykiety[neuron] = np.bincount(y_cal[bmu == neuron]).argmax()
    return etykiety


def korelacja_odleglosci(mapa, wzorce, bmu_liter):
    """Dla wszystkich par liter: odległość Hamminga wzorców i odległość ich neuronów na mapie."""
    i, j = np.triu_indices(26, k=1)
    d_hamming = np.abs(wzorce[i] - wzorce[j]).sum(axis=1)
    d_mapa = mapa.odl_siatki.numpy()[bmu_liter[i], bmu_liter[j]]
    return d_hamming, d_mapa, float(np.corrcoef(d_hamming, d_mapa)[0, 1])


# ------------------------------ wykresy -------------------------------
def zapisz(fig, nazwa):
    PLOTS.mkdir(exist_ok=True)
    fig.savefig(PLOTS / nazwa, dpi=150, bbox_inches="tight")
    plt.close(fig) if matplotlib.get_backend().lower() == "agg" else None


def wykres_wag(mapa, bmu_liter, tytul, nazwa):
    """Wagi wszystkich neuronów jako obrazy 5x7 ułożone zgodnie z siatką; pod spodem litery, które wygrywa neuron."""
    pos = mapa.pos.numpy() * np.array([1.0, 1.45])                     # odstęp w pionie na podpisy
    fig, ax = plt.subplots(figsize=(1.0 * (pos[:, 0].max() + 1.6), 1.0 * (pos[:, 1].max() + 1.9)))
    for n, (x, y) in enumerate(pos):
        litery = "".join(LETTERS[k] for k in np.flatnonzero(bmu_liter == n))
        ax.imshow(mapa.W[n].numpy().reshape(7, 5), cmap="gray_r", vmin=0, vmax=1,
                  extent=(x - 0.36, x + 0.36, y + 0.5, y - 0.5), zorder=1)
        ax.add_patch(plt.Rectangle((x - 0.36, y - 0.5), 0.72, 1.0, fill=False, zorder=2,
                                   ec="tab:blue" if litery else "0.6", lw=2.0 if litery else 0.6))
        ax.text(x, y + 0.56, litery, ha="center", va="top", fontsize=10, fontweight="bold")
    ax.set(xlim=(pos[:, 0].min() - 0.6, pos[:, 0].max() + 0.6), ylim=(pos[:, 1].max() + 1.0, pos[:, 1].min() - 0.7),
           aspect="equal", title=tytul)
    ax.axis("off")
    zapisz(fig, nazwa)


def wykres_trafien_i_u(mapa, x_ucz, tytul, nazwa):
    """Mapa trafień (liczba obrazów uczących w neuronie) i macierz U (średnia odległość wag sąsiadów)."""
    pos = mapa.pos.numpy()
    trafienia = np.bincount(mapa.zwyciezcy(x_ucz)[:, 0].numpy(), minlength=mapa.W.shape[0])
    siatka = mapa.odl_siatki.numpy()
    sasiedzi = (siatka < 1.01) & (siatka > 0)
    odl_wag = odleglosci(mapa.W, mapa.W).numpy()
    u = (odl_wag * sasiedzi).sum(axis=1) / sasiedzi.sum(axis=1)
    skala = 0.55                                                       # cale na jedno oczko siatki
    fig, osie = plt.subplots(1, 2, figsize=(2 * skala * (pos[:, 0].max() + 4), skala * (pos[:, 1].max() + 3.5)))
    for ax, wartosci, mapa_kolorow, opis in ((osie[0], trafienia, "Blues", "Mapa trafień (liczba obrazów)"),
                                             (osie[1], u, "gray_r", "Macierz U (odległość wag sąsiadów)")):
        punkty = ax.scatter(pos[:, 0], pos[:, 1], c=wartosci, cmap=mapa_kolorow, s=(skala * 72 * 0.8) ** 2,
                            marker="h", edgecolors="0.4")
        if ax is osie[0]:
            for (x, y), t in zip(pos, trafienia):
                ax.text(x, y, str(t), ha="center", va="center", fontsize=8, color="black" if t < trafienia.max() * 0.6 else "white")
        ax.set(aspect="equal", title=opis, xlim=(pos[:, 0].min() - 0.8, pos[:, 0].max() + 0.8),
               ylim=(pos[:, 1].max() + 0.8, pos[:, 1].min() - 0.8))
        ax.axis("off")
        fig.colorbar(punkty, ax=ax, shrink=0.8)
    fig.suptitle(tytul)
    zapisz(fig, nazwa)


def wykres_rozrzutu(d_hamming, d_mapa, r, tytul, nazwa):
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.scatter(d_hamming, d_mapa, s=14, alpha=0.6)
    ax.set(xlabel="odległość Hamminga między wzorcami liter", ylabel="odległość neuronów zwycięskich na mapie",
           title=f"{tytul}\nwspółczynnik korelacji r = {r:.2f}")
    ax.grid(True, alpha=0.3)
    zapisz(fig, nazwa)


def wypisz_mape(mapa_rozmiar, bmu_liter):
    rows, cols = mapa_rozmiar
    print("Litery wygrywające w neuronach (układ jak na mapie):")
    for r in range(rows):
        print("  " + " ".join(f"[{''.join(LETTERS[k] for k in np.flatnonzero(bmu_liter == r * cols + c)):^4}]"
                              for c in range(cols)))
    wspolne = [g for g in ("".join(LETTERS[k] for k in np.flatnonzero(bmu_liter == n)) for n in range(rows * cols)) if len(g) > 1]
    print("Litery ze wspólnym neuronem:", ", ".join(wspolne) if wspolne else "brak")


# --------------------------- jedno uczenie ----------------------------
def eksperyment(opis, cfg, wzorce, x_cal, y_cal, test, traf_wzorca):
    rows, cols = cfg["map_size"]
    tf.random.set_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    x_ucz = wzorce
    if cfg["p_train"] > 0:                                 # etykiety nie są używane w uczeniu
        x_ucz = np.vstack([wzorce, kopie_z_szumem(wzorce, cfg["p_train"], cfg["n_copies"], rng)[0]])
    mapa = MapaKohonena(rows, cols, cfg["topology"], 35, cfg["seed"])
    start = time.perf_counter()
    mapa.ucz(x_ucz, cfg, rng)
    czas = time.perf_counter() - start

    qe, te, rozdzielone, martwe, bmu_liter = miary_jakosci(mapa, x_ucz, wzorce)
    etykiety = etykiety_neuronow(mapa, x_cal, y_cal)
    traf = [100 * np.mean(etykiety[mapa.zwyciezcy(x)[:, 0].numpy()] == y) for x, y in test]
    d_hamming, d_mapa, r = korelacja_odleglosci(mapa, wzorce, bmu_liter)

    print(f"\n=== {opis}: mapa {rows}x{cols} ({cfg['topology']}), ziarno {cfg['seed']}, czas uczenia {czas:.1f} s ===")
    wypisz_mape(cfg["map_size"], bmu_liter)
    print(f"QE = {qe:.3f}, TE = {te:.1f} %, litery rozdzielone: {rozdzielone}/26, neurony martwe: {martwe}/{rows * cols}, "
          f"korelacja odległości: {r:.2f}")
    print("Trafność rozpoznawania: " + ", ".join(f"p = {p}: {t:.1f} %" for p, t in zip(P_TEST, traf)))
    print("Dopasowanie do wzorca (ten sam zbiór testowy): "
          + ", ".join(f"p = {p}: {t:.1f} %" for p, t in zip(P_TEST, traf_wzorca)))

    znacznik = opis.replace("=", "_").replace(" ", "").replace("(", "").replace(")", "").replace(",", "x")
    tytul = f"Mapa {rows}x{cols} ({cfg['topology']}), {opis}"
    wykres_wag(mapa, bmu_liter, tytul, f"cw3_wagi_{znacznik}.png")
    wykres_trafien_i_u(mapa, x_ucz, tytul, f"cw3_trafienia_U_{znacznik}.png")
    wykres_rozrzutu(d_hamming, d_mapa, r, tytul, f"cw3_rozrzut_{znacznik}.png")

    plik = HERE / "wyniki_cw3.csv"
    nowy = not plik.exists()
    with open(plik, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if nowy:
            w.writerow(["wersja", "opis", "seed", "wiersze", "kolumny", "topology", "epochs", "sigma0", "cover_steps", "lr0",
                        "lr_end", "p_train", "n_copies", "n_ucz", "czas_s", "QE", "TE_proc", "rozdzielone", "martwe"]
                       + [f"traf_p{p:.2f}" for p in P_TEST] + ["korelacja"] + [f"wzorzec_p{p:.2f}" for p in P_TEST])
        w.writerow(["tensorflow", opis, cfg["seed"], rows, cols, cfg["topology"], cfg["epochs"], cfg["sigma0"],
                    cfg["cover_steps"], cfg["lr0"], cfg["lr_end"], cfg["p_train"], cfg["n_copies"], len(x_ucz),
                    f"{czas:.2f}", f"{qe:.4f}", f"{te:.2f}", rozdzielone, martwe] + [f"{t:.2f}" for t in traf] + [f"{r:.3f}"]
                   + [f"{t:.2f}" for t in traf_wzorca])
    return [qe, te, rozdzielone, martwe, *traf, r]


def main():
    wzorce = wczytaj_litery()
    rng = np.random.default_rng(TEST_SEED)
    x_cal, y_cal = kopie_z_szumem(wzorce, P_CAL, N_CAL, rng)
    test = [kopie_z_szumem(wzorce, p, N_TEST, rng) for p in P_TEST]
    traf_wzorca = [100 * np.mean(dopasowanie_do_wzorca(x, wzorce) == y) for x, y in test]   # punkt odniesienia

    bazowa = dict(map_size=map_size, topology=topology, epochs=epochs, sigma0=sigma0, cover_steps=cover_steps,
                  lr0=lr0, lr_end=lr_end, p_train=p_train, n_copies=n_copies, seed=seed)
    if sweep_param is None:
        konfiguracje = [(f"bazowa seed={seed}", bazowa)]
    else:
        konfiguracje = [(f"{sweep_param}={v}", {**bazowa, sweep_param: v}) for v in sweep_values]
    wyniki = [(opis, eksperyment(opis, cfg, wzorce, x_cal, y_cal, test, traf_wzorca)) for opis, cfg in konfiguracje]

    print(f"\n=== Podsumowanie ===\n{'konfiguracja':<26}{'QE':>8}{'TE [%]':>8}{'rozdz.':>8}{'martwe':>8}"
          + "".join(f"{'p=' + str(p):>9}" for p in P_TEST) + f"{'korel.':>8}")
    for opis, w in wyniki:
        print(f"{opis:<26}{w[0]:>8.3f}{w[1]:>8.1f}{w[2]:>8d}{w[3]:>8d}" + "".join(f"{t:>9.1f}" for t in w[4:-1]) + f"{w[-1]:>8.2f}")
    print(f"{'dopasowanie do wzorca':<26}{'-':>8}{'-':>8}{'-':>8}{'-':>8}" + "".join(f"{t:>9.1f}" for t in traf_wzorca) + f"{'-':>8}")
    print(f"\nWyniki dopisano do {HERE / 'wyniki_cw3.csv'}; wykresy zapisano w {PLOTS}")
    if matplotlib.get_backend().lower() != "agg":
        plt.show()


if __name__ == "__main__":
    main()

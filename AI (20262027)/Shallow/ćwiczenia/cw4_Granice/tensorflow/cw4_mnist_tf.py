"""Ćwiczenie 4, część C. MLP na rzeczywistych obrazach: cyfry MNIST - wersja TensorFlow/Keras.

Uruchomienie:  python cw4_mnist_tf.py

Program uczy sieć MLP 784-hidden-10 rozpoznawania odręcznych cyfr, oblicza błąd testowy,
macierz pomyłek i błąd na obrazach przesuniętych. Zbiór MNIST jest wczytywany z pliku
cwiczenia/dane/mnist.npz; jeśli pliku nie ma, pobiera go z internetu funkcja
keras.datasets.mnist.load_data. Wyniki są dopisywane do pliku wyniki_cw4_mnist.csv, a wykresy zapisywane
w podkatalogu wykresy/ (obok tego pliku).
"""
import csv
import os
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")       # mniej komunikatów TensorFlow w konsoli

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import tensorflow as tf
from tensorflow import keras

tf.get_logger().setLevel("ERROR")                       # bez ostrzeżeń TensorFlow (np. o braku GPU)

# ============================== PARAMETRY ==============================
hidden = [100]            # neurony w kolejnych warstwach ukrytych
n_train = 60000           # liczba obrazów uczących (losowy podzbiór); 10 % z nich to zbiór walidacyjny
epochs = 50               # maksymalna liczba epok
patience = 5              # cierpliwość wczesnego zatrzymania; 0 = bez wczesnego zatrzymania
optimizer = "adam"        # algorytm uczenia: "sgd", "sgd_momentum", "rmsprop", "adam"
lr = 0.001                # współczynnik uczenia
batch = 128               # wielkość paczki
test_shift = [0, 1, 2, 3, 4]   # przesunięcia obrazów testowych [piksele]
seeds = [1, 2, 3]         # ziarna losowe; jedno ziarno = jedno uczenie

# Seria eksperymentów: nazwa badanego parametru i lista jego wartości.
# sweep_param = None oznacza jedną konfigurację, złożoną z parametrów powyżej.
sweep_param = None        # np. "hidden" albo "n_train"
sweep_values = []         # np. [[10], [30], [100], [300]] albo [1000, 5000, 20000, 60000]
# =======================================================================

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "dane"
PLOTS = HERE / "wykresy"


# ------------------------------- dane ---------------------------------
def wczytaj_mnist():
    """Zwraca obrazy uczące i testowe (n x 28 x 28, wartości 0-1) oraz etykiety (cyfry 0-9)."""
    plik = DATA / "mnist.npz"
    if plik.exists():                                      # plik przygotowany w katalogu dane/
        with np.load(plik) as d:
            x_ucz, y_ucz, x_test, y_test = d["x_train"], d["y_train"], d["x_test"], d["y_test"]
    else:                                                  # pobranie z internetu (do katalogu ~/.keras/datasets)
        (x_ucz, y_ucz), (x_test, y_test) = keras.datasets.mnist.load_data()
    return (x_ucz.astype(np.float32) / 255, y_ucz.astype(np.int64),
            x_test.astype(np.float32) / 255, y_test.astype(np.int64))


def przesun(x, dy, dx):
    """Przesuwa obrazy o (dy, dx) pikseli; odsłonięty brzeg jest wypełniany zerami (bez zawijania)."""
    wynik = np.zeros_like(x)
    h, w = x.shape[1:]
    wynik[:, max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = \
        x[:, max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
    return wynik


def wektory(x):
    """Obrazy n x 28 x 28 jako tablica n x 784."""
    return x.reshape(len(x), -1)


# ------------------------------- sieć ---------------------------------
def zbuduj_siec(cfg):
    """MLP: 784 wejścia - warstwy ukryte (sigmoid) - 10 wyjść z funkcją softmax."""
    warstwy = [keras.Input(shape=(784,))]
    warstwy += [keras.layers.Dense(n_hid, activation="sigmoid") for n_hid in cfg["hidden"]]
    warstwy.append(keras.layers.Dense(10, activation="softmax"))
    return keras.Sequential(warstwy)


def algorytm_uczenia(cfg):
    wsp = float(cfg["lr"])
    if cfg["optimizer"] == "sgd":
        return keras.optimizers.SGD(learning_rate=wsp)
    if cfg["optimizer"] == "sgd_momentum":
        return keras.optimizers.SGD(learning_rate=wsp, momentum=0.9)
    if cfg["optimizer"] == "rmsprop":
        return keras.optimizers.RMSprop(learning_rate=wsp)
    if cfg["optimizer"] == "adam":
        return keras.optimizers.Adam(learning_rate=wsp)
    raise ValueError(f"Nieznany algorytm uczenia: {cfg['optimizer']}")


def ucz(model, cfg, x_tr, y_tr, x_val, y_val):
    """Uczy sieć z wczesnym zatrzymaniem; zwraca krzywe uczenia (błąd po każdej epoce) i czas."""
    model.compile(optimizer=algorytm_uczenia(cfg), loss="sparse_categorical_crossentropy")
    wywolania = []
    if cfg["patience"] > 0:                                # powrót do wag z epoki o najmniejszym błędzie walidacyjnym
        wywolania.append(keras.callbacks.EarlyStopping(monitor="val_loss", patience=cfg["patience"],
                                                       restore_best_weights=True))
    start = time.perf_counter()
    historia = model.fit(x_tr, y_tr, validation_data=(x_val, y_val), epochs=cfg["epochs"], batch_size=cfg["batch"],
                         callbacks=wywolania, verbose=0)
    czas = time.perf_counter() - start
    # Uwaga: Keras podaje błąd uczący uśredniony w trakcie epoki (wagi zmieniają się po każdej paczce).
    return {"uczacy": historia.history["loss"], "walidacyjny": historia.history["val_loss"]}, czas


def rozpoznaj(model, x):
    return np.argmax(model.predict(wektory(x), batch_size=2048, verbose=0), axis=1)


# --------------------------- jedno uczenie ----------------------------
def eksperyment(cfg, seed, dane):
    x_ucz, y_ucz, x_test, y_test = dane
    keras.utils.set_random_seed(seed)
    wybrane = np.random.default_rng(seed).permutation(len(x_ucz))[:cfg["n_train"]]    # losowy podzbiór
    n_wal = len(wybrane) // 10                                                         # 10 % na walidację
    i_tr, i_wal = wybrane[n_wal:], wybrane[:n_wal]
    model = zbuduj_siec(cfg)
    krzywe, czas = ucz(model, cfg, wektory(x_ucz[i_tr]), y_ucz[i_tr], wektory(x_ucz[i_wal]), y_ucz[i_wal])
    odp = rozpoznaj(model, x_test)
    blad_przes = []
    for s in test_shift:                                   # średni błąd dla 4 kierunków: lewo, prawo, góra, dół
        kierunki = [(0, 0)] if s == 0 else [(0, s), (0, -s), (s, 0), (-s, 0)]
        blad_przes.append(np.mean([100 * np.mean(rozpoznaj(model, przesun(x_test, dy, dx)) != y_test)
                                   for dy, dx in kierunki]))
    pomylki = np.zeros((10, 10), dtype=int)
    np.add.at(pomylki, (y_test, odp), 1)                   # wiersz: cyfra prawdziwa, kolumna: rozpoznana
    return {"model": model, "krzywe": krzywe, "czas": czas, "epoki": len(krzywe["uczacy"]), "n_ucz": len(i_tr),
            "n_wal": n_wal, "n_param": model.count_params(), "odp": odp, "pomylki": pomylki,
            "blad_wal": 100 * np.mean(rozpoznaj(model, x_ucz[i_wal]) != y_ucz[i_wal]),
            "blad_test": 100 * np.mean(odp != y_test), "blad_przes": blad_przes}


# ------------------------------ wykresy -------------------------------
def zapisz(fig, nazwa):
    PLOTS.mkdir(exist_ok=True)
    fig.savefig(PLOTS / nazwa, dpi=150, bbox_inches="tight")


def wykres_krzywych(serie, tytul, nazwa):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for k, (etykieta, krzywe) in enumerate(serie):
        ep = np.arange(1, len(krzywe["uczacy"]) + 1)
        ax.semilogy(ep, krzywe["uczacy"], color=f"C{k}", label=f"{etykieta}: uczący")
        ax.semilogy(ep, krzywe["walidacyjny"], color=f"C{k}", ls="--", label=f"{etykieta}: walidacyjny")
    ax.set(xlabel="epoka", ylabel="błąd (entropia krzyżowa, skala logarytmiczna)", title=tytul)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
    zapisz(fig, nazwa)


def wykres_pomylek(pomylki, tytul, nazwa):
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    bez_przekatnej = pomylki * (1 - np.eye(10, dtype=int))             # kolor pokazuje tylko pomyłki
    obraz = ax.imshow(bez_przekatnej, cmap="Reds")
    for i in range(10):
        for j in range(10):
            ax.text(j, i, pomylki[i, j], ha="center", va="center", fontsize=7,
                    color="white" if bez_przekatnej[i, j] > bez_przekatnej.max() * 0.6 else "black")
    ax.set(xticks=range(10), yticks=range(10), xlabel="cyfra rozpoznana", ylabel="cyfra prawdziwa", title=tytul)
    fig.colorbar(obraz, ax=ax, label="liczba pomyłek")
    zapisz(fig, nazwa)


def wykres_bledow(x, y, odp, tytul, nazwa):
    """16 przykładów błędnie rozpoznanych cyfr z etykietą prawdziwą i rozpoznaną."""
    bledne = np.flatnonzero(odp != y)[:16]
    fig, osie = plt.subplots(2, 8, figsize=(10, 3.2))
    for ax in osie.ravel():
        ax.axis("off")
    for ax, i in zip(osie.ravel(), bledne):
        ax.imshow(x[i], cmap="gray_r")
        ax.set_title(f"{y[i]} → {odp[i]}", fontsize=10)
    fig.suptitle(tytul)
    zapisz(fig, nazwa)


def wykres_przesuniec(serie, tytul, nazwa):
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    znaczniki = "os^Dv<>"
    for k, (etykieta, srednia, odch) in enumerate(serie):
        ax.errorbar(test_shift, srednia, yerr=odch, marker=znaczniki[k % len(znaczniki)], capsize=3, label=etykieta)
    ax.set(xlabel="przesunięcie obrazów testowych [piksele]", ylabel="błąd testowy [%]", xticks=test_shift, title=tytul)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)
    zapisz(fig, nazwa)


def wykres_wag(model, tytul, nazwa, ile=8):
    """Wagi pierwszych neuronów ukrytych jako obrazy 28x28 (czerwone dodatnie, niebieskie ujemne)."""
    wagi = model.layers[0].get_weights()[0].T              # neurony ukryte x 784 piksele
    ile = min(ile, len(wagi))
    fig, osie = plt.subplots(1, ile, figsize=(1.5 * ile, 2.0), squeeze=False)
    for k in range(ile):
        zakres = np.abs(wagi[k]).max()
        osie[0, k].imshow(wagi[k].reshape(28, 28), cmap="bwr", vmin=-zakres, vmax=zakres)
        osie[0, k].set(xticks=[], yticks=[])
        osie[0, k].set_title(f"neuron {k + 1}", fontsize=8)
    fig.suptitle(tytul, fontsize=10)
    zapisz(fig, nazwa)


# ------------------------------ wyniki --------------------------------
def zapisz_wyniki(opis, cfg, seed, w):
    plik = HERE / "wyniki_cw4_mnist.csv"
    nowy = not plik.exists()
    with open(plik, "a", newline="", encoding="utf-8") as f:
        zapis = csv.writer(f)
        if nowy:
            zapis.writerow(["wersja", "opis", "seed", "hidden", "n_train", "epochs", "patience", "optimizer", "lr", "batch",
                            "n_param", "n_ucz", "n_wal", "epoki", "czas_s", "blad_wal_proc", "blad_test_proc"]
                           + [f"blad_przes_{s}" for s in test_shift])
        zapis.writerow(["tensorflow", opis, seed, "-".join(map(str, cfg["hidden"])), cfg["n_train"], cfg["epochs"],
                        cfg["patience"], cfg["optimizer"], cfg["lr"], cfg["batch"], w["n_param"], w["n_ucz"], w["n_wal"],
                        w["epoki"], f"{w['czas']:.1f}", f"{w['blad_wal']:.2f}", f"{w['blad_test']:.2f}"]
                       + [f"{b:.2f}" for b in w["blad_przes"]])


def najczesciej_mylone(pomylki, ile=5):
    razem = np.triu(pomylki + pomylki.T, k=1)
    print("Najczęściej mylone pary cyfr (w obu kierunkach łącznie):")
    for idx in np.argsort(razem, axis=None)[::-1][:ile]:
        i, j = np.unravel_index(idx, razem.shape)
        print(f"  {i}-{j}: {razem[i, j]} pomyłek")


# ------------------------------ program -------------------------------
def main():
    dane = wczytaj_mnist()
    print(f"MNIST: {len(dane[0])} obrazów uczących, {len(dane[2])} testowych, rozmiar {dane[0].shape[1]}x{dane[0].shape[2]}")
    bazowa = dict(hidden=hidden, n_train=n_train, epochs=epochs, patience=patience, optimizer=optimizer, lr=lr, batch=batch)
    if sweep_param is None:
        konfiguracje = [("bazowa", bazowa)]
    else:
        konfiguracje = [(f"{sweep_param}={v}", {**bazowa, sweep_param: v}) for v in sweep_values]

    podsumowanie = []
    for opis, cfg in konfiguracje:
        print(f"\n=== Konfiguracja: {opis} ===")
        wyniki = []
        for seed in seeds:
            w = eksperyment(cfg, seed, dane)
            wyniki.append(w)
            zapisz_wyniki(opis, cfg, seed, w)
            print(f"  ziarno {seed}: uczących {w['n_ucz']}, walidacyjnych {w['n_wal']}, parametrów {w['n_param']}, "
                  f"epoki {w['epoki']}, czas {w['czas']:.1f} s, błąd wal. {w['blad_wal']:.2f} %, błąd testowy {w['blad_test']:.2f} %")
        podsumowanie.append((opis, wyniki))
        if sweep_param is None:                            # wykresy szczegółowe jednej konfiguracji
            w = wyniki[0]
            wykres_krzywych([(f"ziarno {seeds[0]}", w["krzywe"])], "Krzywe uczenia", "cw4_mnist_krzywe.png")
            wykres_pomylek(w["pomylki"], f"Macierz pomyłek (ziarno {seeds[0]}, błąd testowy {w['blad_test']:.2f} %)",
                           "cw4_mnist_macierz_pomylek.png")
            najczesciej_mylone(w["pomylki"])
            wykres_bledow(dane[2], dane[3], w["odp"], "Błędnie rozpoznane cyfry (prawdziwa → rozpoznana)", "cw4_mnist_bledy.png")
            wykres_wag(w["model"], f"Wagi neuronów ukrytych (ziarno {seeds[0]})", "cw4_mnist_wagi.png")

    przes = [(opis, np.mean([w["blad_przes"] for w in wyniki], axis=0), np.std([w["blad_przes"] for w in wyniki], axis=0))
             for opis, wyniki in podsumowanie]
    znacznik = "" if sweep_param is None else f"_seria_{sweep_param}"
    wykres_przesuniec(przes, "Błąd testowy w funkcji przesunięcia (średnia ± odch. std.)", f"cw4_mnist{znacznik}_przesuniecie.png")
    if sweep_param is not None:
        wykres_krzywych([(opis, wyniki[0]["krzywe"]) for opis, wyniki in podsumowanie],
                        f"Krzywe uczenia (ziarno {seeds[0]})", f"cw4_mnist{znacznik}_krzywe.png")

    print("\n=== Podsumowanie (średnia ± odchylenie standardowe z ziaren) ===")
    print(f"{'konfiguracja':<22}{'parametry':>10}{'uczących':>10}{'epoki':>7}{'czas [s]':>10}{'błąd test. [%]':>18}"
          + "".join(f"{'przes. ' + str(s):>10}" for s in test_shift if s > 0))
    for (opis, wyniki), (_, sr, _) in zip(podsumowanie, przes):
        bledy = [w["blad_test"] for w in wyniki]
        print(f"{opis:<22}{wyniki[0]['n_param']:>10}{wyniki[0]['n_ucz']:>10}{np.mean([w['epoki'] for w in wyniki]):>7.0f}"
              f"{np.mean([w['czas'] for w in wyniki]):>10.1f}{np.mean(bledy):>11.2f} ±{np.std(bledy):5.2f}"
              + "".join(f"{b:>10.1f}" for s, b in zip(test_shift, sr) if s > 0))
    print("Literatura (LeCun i in., 1998): klasyfikator liniowy 12 %, k najbliższych sąsiadów 5,0 %, "
          "MLP 300 neuronów 4,7 %, LeNet-5 0,95 %")
    print(f"\nWyniki dopisano do {HERE / 'wyniki_cw4_mnist.csv'}; wykresy zapisano w {PLOTS}")
    if matplotlib.get_backend().lower() != "agg":
        plt.show()


if __name__ == "__main__":
    main()

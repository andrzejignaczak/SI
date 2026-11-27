"""Ćwiczenie 4, część C. MLP na rzeczywistych obrazach: cyfry MNIST - wersja PyTorch.

Uruchomienie:  python cw4_mnist_torch.py

Program uczy sieć MLP 784-hidden-10 rozpoznawania odręcznych cyfr, oblicza błąd testowy,
macierz pomyłek i błąd na obrazach przesuniętych. Zbiór MNIST jest pobierany przez
torchvision przy pierwszym uruchomieniu (potrzebne połączenie z internetem) do katalogu
cwiczenia/dane/. Wyniki są dopisywane do pliku wyniki_cw4_mnist.csv, a wykresy zapisywane
w podkatalogu wykresy/ (obok tego pliku).
"""
import csv
import time
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torchvision import datasets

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
    ucz = datasets.MNIST(DATA, train=True, download=True)
    tst = datasets.MNIST(DATA, train=False, download=True)
    return (ucz.data.numpy().astype(np.float32) / 255, ucz.targets.numpy(),
            tst.data.numpy().astype(np.float32) / 255, tst.targets.numpy())


def przesun(x, dy, dx):
    """Przesuwa obrazy o (dy, dx) pikseli; odsłonięty brzeg jest wypełniany zerami (bez zawijania)."""
    wynik = np.zeros_like(x)
    h, w = x.shape[1:]
    wynik[:, max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = \
        x[:, max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
    return wynik


def wektory(x):
    """Obrazy n x 28 x 28 jako tensor n x 784."""
    return torch.as_tensor(x.reshape(len(x), -1))


# ------------------------------- sieć ---------------------------------
def zbuduj_siec(cfg):
    """MLP: 784 wejścia - warstwy ukryte (sigmoid) - 10 wyjść; softmax jest częścią funkcji błędu."""
    warstwy, n_in = [], 784
    for n_hid in cfg["hidden"]:
        warstwy += [nn.Linear(n_in, n_hid), nn.Sigmoid()]
        n_in = n_hid
    warstwy.append(nn.Linear(n_in, 10))
    return nn.Sequential(*warstwy)


def algorytm_uczenia(model, cfg):
    if cfg["optimizer"] == "sgd":
        return torch.optim.SGD(model.parameters(), lr=cfg["lr"])
    if cfg["optimizer"] == "sgd_momentum":
        return torch.optim.SGD(model.parameters(), lr=cfg["lr"], momentum=0.9)
    if cfg["optimizer"] == "rmsprop":
        return torch.optim.RMSprop(model.parameters(), lr=cfg["lr"])
    if cfg["optimizer"] == "adam":
        return torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    raise ValueError(f"Nieznany algorytm uczenia: {cfg['optimizer']}")


def ucz(model, cfg, x_tr, y_tr, x_val, y_val, seed):
    """Uczy sieć z wczesnym zatrzymaniem; zwraca krzywe uczenia (błąd po każdej epoce) i czas."""
    blad = nn.CrossEntropyLoss()
    opt = algorytm_uczenia(model, cfg)
    gen = torch.Generator().manual_seed(seed)
    krzywe = {"uczacy": [], "walidacyjny": []}
    najlepszy, najlepsze_wagi, bez_poprawy = float("inf"), None, 0
    start = time.perf_counter()
    for _ in range(cfg["epochs"]):
        model.train()
        kolejnosc = torch.randperm(len(x_tr), generator=gen)           # nowa kolejność obrazów w każdej epoce
        for i in range(0, len(x_tr), cfg["batch"]):
            paczka = kolejnosc[i:i + cfg["batch"]]
            opt.zero_grad()
            blad(model(x_tr[paczka]), y_tr[paczka]).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            krzywe["uczacy"].append(blad(model(x_tr), y_tr).item())
            krzywe["walidacyjny"].append(blad(model(x_val), y_val).item())
        if cfg["patience"] > 0:
            if krzywe["walidacyjny"][-1] < najlepszy:
                najlepszy, bez_poprawy = krzywe["walidacyjny"][-1], 0
                najlepsze_wagi = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                bez_poprawy += 1
                if bez_poprawy >= cfg["patience"]:
                    break
    czas = time.perf_counter() - start
    if najlepsze_wagi is not None:
        model.load_state_dict(najlepsze_wagi)              # wagi z epoki o najmniejszym błędzie walidacyjnym
    return krzywe, czas


def rozpoznaj(model, x):
    model.eval()
    with torch.no_grad():
        return model(wektory(x)).argmax(dim=1).numpy()


# --------------------------- jedno uczenie ----------------------------
def eksperyment(cfg, seed, dane):
    x_ucz, y_ucz, x_test, y_test = dane
    torch.manual_seed(seed)
    wybrane = np.random.default_rng(seed).permutation(len(x_ucz))[:cfg["n_train"]]    # losowy podzbiór
    n_wal = len(wybrane) // 10                                                         # 10 % na walidację
    i_tr, i_wal = wybrane[n_wal:], wybrane[:n_wal]
    model = zbuduj_siec(cfg)
    krzywe, czas = ucz(model, cfg, wektory(x_ucz[i_tr]), torch.as_tensor(y_ucz[i_tr]),
                       wektory(x_ucz[i_wal]), torch.as_tensor(y_ucz[i_wal]), seed)
    odp = rozpoznaj(model, x_test)
    blad_przes = []
    for s in test_shift:                                   # średni błąd dla 4 kierunków: lewo, prawo, góra, dół
        kierunki = [(0, 0)] if s == 0 else [(0, s), (0, -s), (s, 0), (-s, 0)]
        blad_przes.append(np.mean([100 * np.mean(rozpoznaj(model, przesun(x_test, dy, dx)) != y_test)
                                   for dy, dx in kierunki]))
    pomylki = np.zeros((10, 10), dtype=int)
    np.add.at(pomylki, (y_test, odp), 1)                   # wiersz: cyfra prawdziwa, kolumna: rozpoznana
    return {"model": model, "krzywe": krzywe, "czas": czas, "epoki": len(krzywe["uczacy"]), "n_ucz": len(i_tr),
            "n_wal": n_wal, "n_param": sum(p.numel() for p in model.parameters()), "odp": odp, "pomylki": pomylki,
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
    wagi = model[0].weight.detach().numpy()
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
        zapis.writerow(["pytorch", opis, seed, "-".join(map(str, cfg["hidden"])), cfg["n_train"], cfg["epochs"],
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

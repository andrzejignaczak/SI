"""Ćwiczenie 1. Perceptron wielowarstwowy (MLP) w rozpoznawaniu zaszumionych liter - wersja PyTorch.

Uruchomienie:  python cw1_mlp_torch.py

Program uczy sieć MLP rozpoznawania 26 liter 5x7, ocenia ją na zaszumionych literach
i porównuje z dopasowaniem do wzorca. Wszystkie parametry są zebrane poniżej.
Wyniki są dopisywane do plików wyniki_cw1.csv i krzywe_cw1.csv, a wykresy zapisywane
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
from torch.utils.data import DataLoader, TensorDataset

# ============================== PARAMETRY ==============================
hidden = [25]             # neurony w kolejnych warstwach ukrytych, np. [25] albo [50, 25]
activation = "sigmoid"    # funkcja aktywacji warstw ukrytych: "sigmoid", "tanh", "relu"
loss = "crossentropy"     # funkcja błędu: "crossentropy" (entropia krzyżowa) albo "mse"
optimizer = "adam"        # algorytm uczenia: "sgd", "sgd_momentum", "rmsprop", "adam"
lr = 0.01                 # współczynnik uczenia
momentum = 0.9            # momentum (używane tylko przez "sgd_momentum")
epochs = 500              # maksymalna liczba epok
batch = 32                # wielkość paczki; 0 = cały zbiór uczący w jednej paczce
patience = 20             # cierpliwość wczesnego zatrzymania; 0 = bez wczesnego zatrzymania
p_train = 0.0             # szum w danych uczących; 0 = uczenie tylko na wzorcach
n_copies = 20             # liczba zaszumionych kopii każdej litery (gdy p_train > 0)
l2 = 0.0                  # współczynnik regularyzacji L2 (weight_decay)
seeds = [1, 2, 3, 4, 5]   # ziarna losowe; jedno ziarno = jedno uczenie

# Seria eksperymentów: nazwa badanego parametru i lista jego wartości.
# sweep_param = None oznacza jedną konfigurację, złożoną z parametrów powyżej.
sweep_param = None        # np. "hidden"
sweep_values = []         # np. [[2], [5], [10], [25], [50], [100]]

# Ustawienia stałe dla wszystkich eksperymentów (nie zmieniaj ich między uruchomieniami)
P_TEST = [0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30]   # poziomy szumu w zbiorze testowym
N_TEST = 100              # liczba zaszumionych kopii każdej litery na poziom szumu
N_VAL = 20                # liczba zaszumionych kopii każdej litery w zbiorze walidacyjnym
P_VAL = 0.10              # szum zbioru walidacyjnego (ten sam we wszystkich konfiguracjach)
TEST_SEED = 12345         # ziarno zbioru testowego: ten sam zbiór w każdym uruchomieniu
P_CONF = 0.20             # poziom szumu, dla którego liczona jest macierz pomyłek
# =======================================================================

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "dane" / "litery5x7.csv"
PLOTS = HERE / "wykresy"
LETTERS = [chr(ord("A") + i) for i in range(26)]


# ------------------------------- dane ---------------------------------
def wczytaj_litery():
    """Zwraca macierz 26x35 (wiersz = litera, piksele 0/1 czytane wierszami obrazu 7x5)."""
    return np.loadtxt(DATA, delimiter=",", skiprows=1, usecols=range(1, 36), dtype=np.float32)


def zaszum(x, p, rng):
    """Odwraca każdy piksel niezależnie z prawdopodobieństwem p."""
    return np.abs(x - (rng.random(x.shape) < p)).astype(np.float32)


def kopie_z_szumem(wzorce, p, n, rng):
    """n zaszumionych kopii każdej litery; zwraca obrazy i numery liter (0-25)."""
    x = zaszum(np.repeat(wzorce, n, axis=0), p, rng)
    return x, np.repeat(np.arange(len(wzorce)), n)


def zbior_uczacy_i_walidacyjny(wzorce, cfg, seed):
    rng = np.random.default_rng(seed)
    x_tr, y_tr = wzorce.copy(), np.arange(26)
    if cfg["p_train"] > 0:
        xn, yn = kopie_z_szumem(wzorce, cfg["p_train"], cfg["n_copies"], rng)
        x_tr, y_tr = np.vstack([x_tr, xn]), np.concatenate([y_tr, yn])
    x_val, y_val = kopie_z_szumem(wzorce, P_VAL, N_VAL, np.random.default_rng(seed + 1000))   # inne ziarno
    return x_tr, y_tr, x_val, y_val


def zbior_testowy(wzorce):
    """Słownik: poziom szumu -> (obrazy, numery liter). Zawsze ten sam zbiór."""
    rng = np.random.default_rng(TEST_SEED)
    return {p: kopie_z_szumem(wzorce, p, N_TEST, rng) for p in P_TEST}


def dopasowanie_do_wzorca(x, wzorce):
    """Punkt odniesienia: numer wzorca o najmniejszej odległości Hamminga."""
    return np.abs(x[:, None, :] - wzorce[None, :, :]).sum(axis=2).argmin(axis=1)


# ------------------------------- sieć ---------------------------------
def zbuduj_siec(cfg):
    """MLP: 35 wejść - warstwy ukryte - 26 wyjść (liniowych; softmax jest częścią funkcji błędu)."""
    aktywacje = {"sigmoid": nn.Sigmoid, "tanh": nn.Tanh, "relu": nn.ReLU}
    warstwy, n_in = [], 35
    for n_hid in cfg["hidden"]:
        warstwy += [nn.Linear(n_in, n_hid), aktywacje[cfg["activation"]]()]
        n_in = n_hid
    warstwy.append(nn.Linear(n_in, 26))
    return nn.Sequential(*warstwy)


def funkcja_bledu(cfg):
    if cfg["loss"] == "crossentropy":
        return nn.CrossEntropyLoss()                       # softmax + entropia krzyżowa
    mse = nn.MSELoss()                                     # błąd średniokwadratowy na wyjściach softmax
    return lambda wyjscie, y: mse(torch.softmax(wyjscie, dim=1), nn.functional.one_hot(y, 26).float())


def algorytm_uczenia(model, cfg):
    par = dict(lr=cfg["lr"], weight_decay=cfg["l2"])
    if cfg["optimizer"] == "sgd":
        return torch.optim.SGD(model.parameters(), **par)
    if cfg["optimizer"] == "sgd_momentum":
        return torch.optim.SGD(model.parameters(), momentum=cfg["momentum"], **par)
    if cfg["optimizer"] == "rmsprop":
        return torch.optim.RMSprop(model.parameters(), **par)
    if cfg["optimizer"] == "adam":
        return torch.optim.Adam(model.parameters(), **par)
    raise ValueError(f"Nieznany algorytm uczenia: {cfg['optimizer']}")


def ucz(model, cfg, x_tr, y_tr, x_val, y_val, seed):
    """Uczy sieć; zwraca krzywe uczenia (błąd uczący i walidacyjny po każdej epoce) i czas uczenia."""
    blad = funkcja_bledu(cfg)
    opt = algorytm_uczenia(model, cfg)
    paczka = len(x_tr) if cfg["batch"] == 0 else cfg["batch"]
    dane = DataLoader(TensorDataset(x_tr, y_tr), batch_size=paczka, shuffle=True,
                      generator=torch.Generator().manual_seed(seed))
    krzywe = {"uczacy": [], "walidacyjny": []}
    najlepszy, najlepsze_wagi, bez_poprawy = float("inf"), None, 0
    start = time.perf_counter()
    for _ in range(cfg["epochs"]):
        model.train()
        for xb, yb in dane:                                # jedna poprawka wag na paczkę
            opt.zero_grad()
            blad(model(xb), yb).backward()
            opt.step()
        model.eval()
        with torch.no_grad():
            b_ucz, b_wal = blad(model(x_tr), y_tr).item(), blad(model(x_val), y_val).item()
        krzywe["uczacy"].append(b_ucz)
        krzywe["walidacyjny"].append(b_wal)
        if not np.isfinite(b_ucz):                         # uczenie rozbieżne
            break
        if cfg["patience"] > 0:                            # wczesne zatrzymanie
            if b_wal < najlepszy:
                najlepszy, bez_poprawy = b_wal, 0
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
        return model(torch.as_tensor(x)).argmax(dim=1).numpy()


# --------------------------- jedno uczenie ----------------------------
def eksperyment(cfg, seed, wzorce, test):
    """Jedno uczenie dla konfiguracji cfg i ziarna seed; zwraca słownik wyników."""
    torch.manual_seed(seed)
    x_tr, y_tr, x_val, y_val = zbior_uczacy_i_walidacyjny(wzorce, cfg, seed)
    model = zbuduj_siec(cfg)
    krzywe, czas = ucz(model, cfg, torch.as_tensor(x_tr), torch.as_tensor(y_tr),
                       torch.as_tensor(x_val), torch.as_tensor(y_val), seed)
    traf = {p: 100.0 * np.mean(rozpoznaj(model, x) == y) for p, (x, y) in test.items()}
    x_c, y_c = test[P_CONF]
    pomylki = np.zeros((26, 26), dtype=int)
    np.add.at(pomylki, (y_c, rozpoznaj(model, x_c)), 1)    # wiersz: litera prawdziwa, kolumna: rozpoznana
    return {"model": model, "krzywe": krzywe, "czas": czas, "epoki": len(krzywe["uczacy"]),
            "n_param": sum(p.numel() for p in model.parameters()), "n_ucz": len(x_tr),
            "traf_wal": 100.0 * np.mean(rozpoznaj(model, x_val) == y_val), "traf": traf, "pomylki": pomylki}


# ------------------------------ wykresy -------------------------------
def zapisz(fig, nazwa):
    PLOTS.mkdir(exist_ok=True)
    fig.savefig(PLOTS / nazwa, dpi=150, bbox_inches="tight")


def wykres_krzywych(serie, tytul, nazwa):
    """serie: lista (etykieta, krzywe); błąd uczący linią ciągłą, walidacyjny przerywaną."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for k, (etykieta, krzywe) in enumerate(serie):
        ep = np.arange(1, len(krzywe["uczacy"]) + 1)
        ax.semilogy(ep, krzywe["uczacy"], color=f"C{k}", label=f"{etykieta}: uczący")
        ax.semilogy(ep, krzywe["walidacyjny"], color=f"C{k}", ls="--", label=f"{etykieta}: walidacyjny")
    ax.set(xlabel="epoka", ylabel="błąd (skala logarytmiczna)", title=tytul)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
    zapisz(fig, nazwa)


def wykres_trafnosci(serie, traf_wzorca, tytul, nazwa):
    """serie: lista (etykieta, średnia, odchylenie) - trafność w funkcji szumu testowego."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    znaczniki = "os^Dv<>pP*"
    for k, (etykieta, srednia, odch) in enumerate(serie):
        ax.errorbar(P_TEST, srednia, yerr=odch, marker=znaczniki[k % len(znaczniki)], capsize=3, label=etykieta)
    ax.plot(P_TEST, traf_wzorca, "k--", marker="x", label="dopasowanie do wzorca")
    ax.set(xlabel="poziom szumu p", ylabel="trafność [%]", ylim=(0, 102), title=tytul)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="lower left")
    zapisz(fig, nazwa)


def wykres_pomylek(pomylki, tytul, nazwa):
    fig, ax = plt.subplots(figsize=(7.5, 6.5))
    obraz = ax.imshow(pomylki, cmap="Blues")
    ax.set(xticks=range(26), yticks=range(26), xticklabels=LETTERS, yticklabels=LETTERS,
           xlabel="litera rozpoznana", ylabel="litera prawdziwa", title=tytul)
    fig.colorbar(obraz, ax=ax, label="liczba obrazów")
    zapisz(fig, nazwa)


def wykres_wag(model, tytul, nazwa, ile=6):
    """Wagi pierwszych neuronów ukrytych jako obrazy 5x7 (czerwone dodatnie, niebieskie ujemne)."""
    wagi = model[0].weight.detach().numpy()
    ile = min(ile, len(wagi))
    fig, osie = plt.subplots(1, ile, figsize=(1.6 * ile, 2.6), squeeze=False)
    for k in range(ile):
        zakres = np.abs(wagi[k]).max()
        osie[0, k].imshow(wagi[k].reshape(7, 5), cmap="bwr", vmin=-zakres, vmax=zakres)
        osie[0, k].set(xticks=[], yticks=[], title=f"neuron {k + 1}")
    fig.suptitle(tytul)
    zapisz(fig, nazwa)


# ------------------------------ wyniki --------------------------------
def dopisz_csv(plik, naglowek, wiersze):
    nowy = not plik.exists()
    with open(plik, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if nowy:
            w.writerow(naglowek)
        w.writerows(wiersze)


def zapisz_wyniki(opis, cfg, seed, wynik, traf_wzorca):
    naglowek = (["wersja", "opis", "seed", "hidden", "activation", "loss", "optimizer", "lr", "momentum", "epochs",
                 "batch", "patience", "p_train", "n_copies", "l2", "n_param", "n_ucz", "epoki", "czas_s",
                 "blad_ucz", "blad_wal", "traf_wal"]
                + [f"traf_p{p:.2f}" for p in P_TEST] + [f"wzorzec_p{p:.2f}" for p in P_TEST])
    k = wynik["krzywe"]
    wiersz = (["pytorch", opis, seed, "-".join(map(str, cfg["hidden"])), cfg["activation"], cfg["loss"],
               cfg["optimizer"], cfg["lr"], cfg["momentum"], cfg["epochs"], cfg["batch"], cfg["patience"],
               cfg["p_train"], cfg["n_copies"], cfg["l2"], wynik["n_param"], wynik["n_ucz"], wynik["epoki"],
               f"{wynik['czas']:.2f}", f"{k['uczacy'][-1]:.6g}", f"{k['walidacyjny'][-1]:.6g}",
               f"{wynik['traf_wal']:.2f}"]
              + [f"{wynik['traf'][p]:.2f}" for p in P_TEST] + [f"{t:.2f}" for t in traf_wzorca])
    dopisz_csv(HERE / "wyniki_cw1.csv", naglowek, [wiersz])
    dopisz_csv(HERE / "krzywe_cw1.csv", ["opis", "seed", "epoka", "blad_uczacy", "blad_walidacyjny"],
               [[opis, seed, e + 1, f"{a:.6g}", f"{b:.6g}"] for e, (a, b) in enumerate(zip(k["uczacy"], k["walidacyjny"]))])


def wypisz_odleglosci(wzorce):
    d = np.abs(wzorce[:, None, :] - wzorce[None, :, :]).sum(axis=2).astype(int)
    print("\nOdległości Hamminga między wzorcami liter:")
    print("    " + " ".join(f"{c:>2}" for c in LETTERS))
    for i, wiersz in enumerate(d):
        print(f"  {LETTERS[i]} " + " ".join(f"{v:>2}" for v in wiersz))
    return d


def najczesciej_mylone(pomylki, odleglosci, ile=5):
    """Pary liter mylonych najczęściej (w obu kierunkach łącznie) i odległość Hamminga ich wzorców."""
    razem = np.triu(pomylki + pomylki.T, k=1)
    print(f"\nNajczęściej mylone pary liter przy p = {P_CONF:.2f}:")
    for idx in np.argsort(razem, axis=None)[::-1][:ile]:
        i, j = np.unravel_index(idx, razem.shape)
        if razem[i, j] > 0:
            print(f"  {LETTERS[i]}-{LETTERS[j]}: {razem[i, j]:4d} pomyłek, odległość Hamminga wzorców: {odleglosci[i, j]}")


# ------------------------------ program -------------------------------
NAZWY = {"activation": ("sigmoid", "tanh", "relu"), "loss": ("crossentropy", "mse"),
         "optimizer": ("sgd", "sgd_momentum", "rmsprop", "adam")}


def sprawdz_nazwy(cfg):
    """Zamienia nazwy funkcji aktywacji, funkcji błędu i algorytmu uczenia na małe litery ("SGD" = "sgd");
    nieznana nazwa kończy program komunikatem z listą dozwolonych wartości."""
    cfg = {**cfg, **{k: str(cfg[k]).lower() for k in NAZWY}}
    for k, dozwolone in NAZWY.items():
        if cfg[k] not in dozwolone:
            raise ValueError(f"Nieznana wartość parametru {k}: {cfg[k]!r}. Dozwolone: {', '.join(dozwolone)}.")
    return cfg


def main():
    wzorce = wczytaj_litery()
    test = zbior_testowy(wzorce)
    traf_wzorca = [100.0 * np.mean(dopasowanie_do_wzorca(x, wzorce) == y) for x, y in test.values()]
    odleglosci = wypisz_odleglosci(wzorce)

    bazowa = dict(hidden=hidden, activation=activation, loss=loss, optimizer=optimizer, lr=lr, momentum=momentum,
                  epochs=epochs, batch=batch, patience=patience, p_train=p_train, n_copies=n_copies, l2=l2)
    if sweep_param is None:
        konfiguracje = [("bazowa", bazowa)]
    else:
        konfiguracje = [(f"{sweep_param}={v}", {**bazowa, sweep_param: v}) for v in sweep_values]
    konfiguracje = [(opis, sprawdz_nazwy(cfg)) for opis, cfg in konfiguracje]

    podsumowanie = []
    for opis, cfg in konfiguracje:
        print(f"\n=== Konfiguracja: {opis} ===")
        wyniki = []
        for seed in seeds:
            w = eksperyment(cfg, seed, wzorce, test)
            wyniki.append(w)
            zapisz_wyniki(opis, cfg, seed, w, traf_wzorca)
            print(f"  ziarno {seed}: epoki {w['epoki']:4d}, czas {w['czas']:6.2f} s, parametry {w['n_param']}, "
                  f"trafność wal. {w['traf_wal']:5.1f} %, test p=0: {w['traf'][0.0]:5.1f} %, "
                  f"p=0,1: {w['traf'][0.1]:5.1f} %, p=0,2: {w['traf'][0.2]:5.1f} %")
        traf = np.array([[w["traf"][p] for p in P_TEST] for w in wyniki])
        podsumowanie.append((opis, wyniki, traf.mean(axis=0), traf.std(axis=0)))

        if sweep_param is None:                            # wykresy szczegółowe jednej konfiguracji
            wykres_krzywych([(f"ziarno {seeds[0]}", wyniki[0]["krzywe"])], "Krzywe uczenia", "cw1_krzywe_uczenia.png")
            wykres_trafnosci([("MLP (średnia ± odch. std.)", traf.mean(axis=0), traf.std(axis=0))], traf_wzorca,
                             "Trafność w funkcji szumu", "cw1_trafnosc.png")
            pomylki = sum(w["pomylki"] for w in wyniki)
            wykres_pomylek(pomylki, f"Macierz pomyłek, p = {P_CONF:.2f} (suma z {len(seeds)} przebiegów uczenia)",
                           "cw1_macierz_pomylek.png")
            najczesciej_mylone(pomylki, odleglosci)
            wykres_wag(wyniki[0]["model"], f"Wagi neuronów ukrytych (ziarno {seeds[0]})", "cw1_wagi.png")

    if sweep_param is not None:                            # wykresy porównawcze serii
        wykres_krzywych([(opis, wyniki[0]["krzywe"]) for opis, wyniki, _, _ in podsumowanie],
                        f"Krzywe uczenia (ziarno {seeds[0]})", f"cw1_seria_{sweep_param}_krzywe.png")
        wykres_trafnosci([(opis, sr, od) for opis, _, sr, od in podsumowanie], traf_wzorca,
                         "Trafność w funkcji szumu (średnia ± odch. std.)", f"cw1_seria_{sweep_param}_trafnosc.png")

    print("\n=== Podsumowanie (średnia ± odchylenie standardowe z ziaren) ===")
    print(f"{'konfiguracja':<28}{'parametry':>10}{'epoki':>8}{'czas [s]':>10}{'p=0':>14}{'p=0,1':>14}{'p=0,2':>14}")
    i0, i1, i2 = P_TEST.index(0.0), P_TEST.index(0.10), P_TEST.index(0.20)
    for opis, wyniki, sr, od in podsumowanie:
        print(f"{opis:<28}{wyniki[0]['n_param']:>10}{np.mean([w['epoki'] for w in wyniki]):>8.0f}"
              f"{np.mean([w['czas'] for w in wyniki]):>10.2f}"
              + "".join(f"{sr[i]:>8.1f} ±{od[i]:4.1f}" for i in (i0, i1, i2)))
    print(f"{'dopasowanie do wzorca':<28}{'-':>10}{'-':>8}{'-':>10}"
          + "".join(f"{traf_wzorca[i]:>8.1f}      " for i in (i0, i1, i2)))
    print(f"\nWyniki dopisano do {HERE / 'wyniki_cw1.csv'}; wykresy zapisano w {PLOTS}")
    if matplotlib.get_backend().lower() != "agg":
        plt.show()


if __name__ == "__main__":
    main()

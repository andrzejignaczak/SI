"""Ćwiczenie 4, części A i B. Przesunięcie obrazu i cechy ręczne - wersja PyTorch.

Uruchomienie:  python cw4_przesuniecie_torch.py

Litery 5x7 są umieszczane na większym polu z marginesem. Program uczy sieć MLP na literach
przesuniętych o wektory z train_shifts i sprawdza ją na literach przesuniętych o 0, 1 i 2
piksele. Wejściem sieci są surowe piksele albo cechy ręczne (parametr features).
Wyniki są dopisywane do pliku wyniki_cw4.csv, a wykresy zapisywane w podkatalogu wykresy/.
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
margin = 2                # szerokość marginesu wokół litery [piksele]; pole ma (7 + 2*margin) x (5 + 2*margin)
train_shifts = [(0, 0)]   # przesunięcia (w pionie, w poziomie) w zbiorze uczącym; liczba całkowita s oznacza
                          # wszystkie przesunięcia o co najwyżej s pikseli (1 -> 9 wektorów, 2 -> 25 wektorów)
features = "pixels"       # wejście sieci: "pixels", "proj", "pixels_c", "proj_c"
hidden = [25]             # neurony w kolejnych warstwach ukrytych
p_train = 0.1             # szum w danych uczących
n_copies = 20             # liczba zaszumionych kopii każdej litery (dla każdego przesunięcia)
optimizer = "adam"        # algorytm uczenia: "sgd", "sgd_momentum", "rmsprop", "adam" (jak w ćwiczeniu 1)
lr = 0.01                 # współczynnik uczenia
epochs = 500              # maksymalna liczba epok
batch = 32                # wielkość paczki; 0 = cały zbiór uczący w jednej paczce
patience = 20             # cierpliwość wczesnego zatrzymania; 0 = bez wczesnego zatrzymania
seeds = [1, 2, 3, 4, 5]   # ziarna losowe; jedno ziarno = jedno uczenie

# Seria eksperymentów: nazwa badanego parametru i lista jego wartości.
# sweep_param = None oznacza jedną konfigurację, złożoną z parametrów powyżej.
sweep_param = None        # np. "features" albo "train_shifts"
sweep_values = []         # np. ["pixels", "proj", "pixels_c", "proj_c"] albo [0, 1, 2]

# Ustawienia stałe dla wszystkich eksperymentów (nie zmieniaj ich między uruchomieniami)
TEST_SHIFTS = [0, 1, 2]   # przesunięcia testowe [piksele], wszystkie kierunki (także ukośne)
P_TEST = [0.0, 0.1]       # poziomy szumu w zbiorach testowych
N_TEST = 100              # liczba obrazów testowych każdej litery dla każdej pary (przesunięcie, szum)
N_VAL = 20                # liczba zaszumionych kopii każdej litery w zbiorze walidacyjnym
P_VAL = 0.10              # szum zbioru walidacyjnego (ten sam we wszystkich konfiguracjach)
TEST_SEED = 12345         # ziarno zbiorów testowych: te same zbiory w każdym uruchomieniu
# =======================================================================

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "dane" / "litery5x7.csv"
PLOTS = HERE / "wykresy"
LETTERS = [chr(ord("A") + i) for i in range(26)]


# ------------------------------- dane ---------------------------------
def wczytaj_litery():
    """Zwraca tablicę 26 x 7 x 5 z obrazami liter (0 - piksel biały, 1 - czarny)."""
    x = np.loadtxt(DATA, delimiter=",", skiprows=1, usecols=range(1, 36), dtype=np.float32)
    return x.reshape(26, 7, 5)


def wektory(s):
    """Wszystkie przesunięcia (dy, dx) o dokładnie s pikseli (największa ze składowych równa s)."""
    return [(dy, dx) for dy in range(-s, s + 1) for dx in range(-s, s + 1) if max(abs(dy), abs(dx)) == s]


def przesuniecia_uczace(v):
    """Rozwija parametr train_shifts: liczba s -> wszystkie przesunięcia o co najwyżej s pikseli."""
    return [w for s in range(v + 1) for w in wektory(s)] if isinstance(v, int) else [tuple(w) for w in v]


def na_polu(litery, dy=0, dx=0):
    """Umieszcza litery na polu z marginesem, przesunięte o (dy, dx) względem środka."""
    n, h, w = litery.shape
    pole = np.zeros((n, h + 2 * margin, w + 2 * margin), dtype=np.float32)
    pole[:, margin + dy:margin + dy + h, margin + dx:margin + dx + w] = litery
    return pole


def zaszum(x, p, rng):
    """Odwraca każdy piksel pola niezależnie z prawdopodobieństwem p."""
    return np.abs(x - (rng.random(x.shape) < p)).astype(np.float32)


def losowo_przesuniete(litery, wektory_przes, n, p, rng):
    """n obrazów każdej litery: losowy wektor z listy, potem szum p. Zwraca obrazy pola i numery liter."""
    y = np.repeat(np.arange(len(litery)), n)
    wybor = rng.integers(len(wektory_przes), size=len(y))
    x = np.stack([na_polu(litery[k:k + 1], *wektory_przes[w])[0] for k, w in zip(y, wybor)])
    return zaszum(x, p, rng), y


def zbior_uczacy_i_walidacyjny(litery, cfg, seed):
    rng = np.random.default_rng(seed)
    przes = przesuniecia_uczace(cfg["train_shifts"])
    x, y = [], []
    for dy, dx in przes:                                   # dla każdego przesunięcia: wzorce i ich zaszumione kopie
        pole = na_polu(litery, dy, dx)
        x += [pole, zaszum(np.repeat(pole, cfg["n_copies"], axis=0), cfg["p_train"], rng)]
        y += [np.arange(26), np.repeat(np.arange(26), cfg["n_copies"])]
    x_val, y_val = losowo_przesuniete(litery, przes, N_VAL, P_VAL, np.random.default_rng(seed + 1000))   # inne ziarno
    return np.concatenate(x), np.concatenate(y), x_val, y_val


def zbiory_testowe(litery):
    """Słownik: (przesunięcie, szum) -> (obrazy pola, numery liter). Zawsze te same zbiory."""
    rng = np.random.default_rng(TEST_SEED)
    return {(s, p): losowo_przesuniete(litery, wektory(s), N_TEST, p, rng)
            for s in TEST_SHIFTS if s <= margin for p in P_TEST}


# ------------------------------- cechy --------------------------------
def wysrodkuj(x):
    """Przesuwa każdy obraz tak, aby środek masy czarnych pikseli znalazł się w środku pola."""
    wynik = np.zeros_like(x)
    h, w = x.shape[1:]
    for k, obraz in enumerate(x):
        wiersze, kolumny = np.nonzero(obraz)
        if len(wiersze) == 0:
            continue
        dy = int(np.floor((h - 1) / 2 - wiersze.mean() + 0.5))     # zaokrąglenie do najbliższej liczby całkowitej
        dx = int(np.floor((w - 1) / 2 - kolumny.mean() + 0.5))
        nowe_w, nowe_k = wiersze + dy, kolumny + dx
        w_polu = (nowe_w >= 0) & (nowe_w < h) & (nowe_k >= 0) & (nowe_k < w)       # piksele poza polem przepadają
        wynik[k, nowe_w[w_polu], nowe_k[w_polu]] = 1.0
    return wynik


def cechy(x, rodzaj):
    """Zamienia obrazy pola (n x H x W) na wejście sieci."""
    if rodzaj.endswith("_c"):
        x = wysrodkuj(x)
    if rodzaj.startswith("pixels"):                        # surowe piksele pola
        return x.reshape(len(x), -1)
    if rodzaj.startswith("proj"):                          # rzuty: liczba czarnych pikseli w wierszach i kolumnach
        return np.concatenate([x.sum(axis=2), x.sum(axis=1)], axis=1).astype(np.float32)
    raise ValueError(f"Nieznany rodzaj wejścia: {rodzaj}")


def dopasowanie_do_wzorca(x, wzorce_pola):
    """Punkt odniesienia: najbliższy (w sensie Hamminga) wzorzec wyśrodkowany, na surowych pikselach."""
    a, b = x.reshape(len(x), -1), wzorce_pola.reshape(len(wzorce_pola), -1)
    return np.abs(a[:, None, :] - b[None, :, :]).sum(axis=2).argmin(axis=1)


# ------------------------------- sieć ---------------------------------
def zbuduj_siec(n_wejsc, cfg):
    """MLP: wejścia - warstwy ukryte (sigmoid) - 26 wyjść; softmax jest częścią funkcji błędu."""
    warstwy, n_in = [], n_wejsc
    for n_hid in cfg["hidden"]:
        warstwy += [nn.Linear(n_in, n_hid), nn.Sigmoid()]
        n_in = n_hid
    warstwy.append(nn.Linear(n_in, 26))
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
    """Uczy sieć z wczesnym zatrzymaniem; zwraca liczbę wykonanych epok i czas uczenia."""
    blad = nn.CrossEntropyLoss()
    opt = algorytm_uczenia(model, cfg)
    paczka = len(x_tr) if cfg["batch"] == 0 else cfg["batch"]
    dane = DataLoader(TensorDataset(x_tr, y_tr), batch_size=paczka, shuffle=True,
                      generator=torch.Generator().manual_seed(seed))
    najlepszy, najlepsze_wagi, bez_poprawy, epoki = float("inf"), None, 0, 0
    start = time.perf_counter()
    for _ in range(cfg["epochs"]):
        model.train()
        for xb, yb in dane:
            opt.zero_grad()
            blad(model(xb), yb).backward()
            opt.step()
        epoki += 1
        model.eval()
        with torch.no_grad():
            b_wal = blad(model(x_val), y_val).item()
        if cfg["patience"] > 0:
            if b_wal < najlepszy:
                najlepszy, bez_poprawy = b_wal, 0
                najlepsze_wagi = {k: v.clone() for k, v in model.state_dict().items()}
            else:
                bez_poprawy += 1
                if bez_poprawy >= cfg["patience"]:
                    break
    if najlepsze_wagi is not None:
        model.load_state_dict(najlepsze_wagi)
    return epoki, time.perf_counter() - start


def rozpoznaj(model, x):
    model.eval()
    with torch.no_grad():
        return model(torch.as_tensor(x)).argmax(dim=1).numpy()


# --------------------------- jedno uczenie ----------------------------
def eksperyment(cfg, seed, litery, test):
    torch.manual_seed(seed)
    x_tr, y_tr, x_val, y_val = zbior_uczacy_i_walidacyjny(litery, cfg, seed)
    c_tr, c_val = cechy(x_tr, cfg["features"]), cechy(x_val, cfg["features"])
    model = zbuduj_siec(c_tr.shape[1], cfg)
    epoki, czas = ucz(model, cfg, torch.as_tensor(c_tr), torch.as_tensor(y_tr),
                      torch.as_tensor(c_val), torch.as_tensor(y_val), seed)
    odp = {klucz: rozpoznaj(model, cechy(x, cfg["features"])) for klucz, (x, y) in test.items()}
    return {"model": model, "epoki": epoki, "czas": czas, "n_ucz": len(x_tr), "n_wejsc": c_tr.shape[1],
            "n_param": sum(p.numel() for p in model.parameters()), "odp": odp,
            "traf": {klucz: 100.0 * np.mean(odp[klucz] == test[klucz][1]) for klucz in test}}


# ------------------------------ wykresy -------------------------------
def zapisz(fig, nazwa):
    PLOTS.mkdir(exist_ok=True)
    fig.savefig(PLOTS / nazwa, dpi=150, bbox_inches="tight")


def wykres_trafnosci(serie, traf_wzorca, tytul, nazwa):
    """serie: lista (etykieta, średnie, odchylenia) - słowniki z kluczem (przesunięcie, szum)."""
    przes = [s for s in TEST_SHIFTS if s <= margin]
    fig, osie = plt.subplots(1, len(P_TEST), figsize=(5.2 * len(P_TEST), 4.2), sharey=True)
    znaczniki = "os^Dv<>"
    for ax, p in zip(osie, P_TEST):
        for k, (etykieta, sr, od) in enumerate(serie):
            ax.errorbar(przes, [sr[(s, p)] for s in przes], yerr=[od[(s, p)] for s in przes],
                        marker=znaczniki[k % len(znaczniki)], capsize=3, label=etykieta)
        ax.plot(przes, [traf_wzorca[(s, p)] for s in przes], "k--", marker="x", label="dopasowanie do wzorca")
        ax.set(xlabel="przesunięcie testowe [piksele]", title=f"szum p = {p}", xticks=przes, ylim=(0, 102))
        ax.grid(True, alpha=0.3)
    osie[0].set_ylabel("trafność [%]")
    osie[-1].legend(fontsize=8, loc="center left", bbox_to_anchor=(1.02, 0.5))
    fig.suptitle(tytul)
    zapisz(fig, nazwa)


def wykres_wag(model, ksztalt, tytul, nazwa, ile=6):
    """Wagi pierwszych neuronów ukrytych jako obrazy pola (czerwone dodatnie, niebieskie ujemne)."""
    wagi = model[0].weight.detach().numpy()
    ile = min(ile, len(wagi))
    fig, osie = plt.subplots(1, ile, figsize=(1.7 * ile, 2.8), squeeze=False)
    for k in range(ile):
        zakres = np.abs(wagi[k]).max()
        osie[0, k].imshow(wagi[k].reshape(ksztalt), cmap="bwr", vmin=-zakres, vmax=zakres)
        osie[0, k].set(xticks=[], yticks=[], title=f"neuron {k + 1}")
    fig.suptitle(tytul)
    zapisz(fig, nazwa)


def wykres_bledow(x, y, odp, tytul, nazwa, ile=8):
    """Przykłady błędnie rozpoznanych liter (po jednym dla różnych liter): obraz pola, litera prawdziwa i rozpoznana."""
    wszystkie = np.flatnonzero(odp != y)
    if len(wszystkie) == 0:
        return
    _, pierwsze = np.unique(y[wszystkie], return_index=True)       # pierwszy błąd każdej litery
    bledne = wszystkie[pierwsze][:ile]
    fig, osie = plt.subplots(1, ile, figsize=(1.5 * ile, 2.6), squeeze=False)
    for ax in osie[0]:
        ax.axis("off")
    for ax, i in zip(osie[0], bledne):
        ax.axis("on")
        ax.imshow(x[i], cmap="gray_r", vmin=0, vmax=1)
        ax.set(xticks=[], yticks=[], title=f"{LETTERS[y[i]]} → {LETTERS[odp[i]]}")
    fig.suptitle(tytul)
    zapisz(fig, nazwa)


# ------------------------------ analizy -------------------------------
def odleglosci_po_przesunieciu(litery):
    """Średnia odległość Hamminga przesuniętej litery od własnego wzorca i od najbliższego wzorca innej litery."""
    wzorce = na_polu(litery).reshape(26, -1)
    print("\nOdległości Hamminga liter przesuniętych (bez szumu) od wzorców wyśrodkowanych:")
    for s in [s for s in TEST_SHIFTS if 0 < s <= margin]:
        wlasny, inny = [], []
        for dy, dx in wektory(s):
            d = np.abs(na_polu(litery, dy, dx).reshape(26, 1, -1) - wzorce[None]).sum(axis=2)
            wlasny.append(np.diag(d).mean())
            inny.append((d + 1e9 * np.eye(26)).min(axis=1).mean())
        print(f"  przesunięcie o {s}: od własnego wzorca średnio {np.mean(wlasny):.1f} piksela, "
              f"od najbliższego wzorca innej litery {np.mean(inny):.1f}")
    # Te same wielkości liczone tak jak na slajdzie wykładu: 4 kierunki (bez ukośnych) i litery wyśrodkowane
    if margin >= 1:
        wlasny4 = [np.abs(na_polu(litery, dy, dx).reshape(26, -1) - wzorce).sum(axis=1).mean()
                   for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1))]
        print(f"  przesunięcie o 1 tylko w pionie lub w poziomie (4 kierunki, jak na slajdzie): "
              f"od własnego wzorca średnio {np.mean(wlasny4):.1f} piksela")
    d0 = np.abs(wzorce[:, None, :] - wzorce[None]).sum(axis=2)
    print(f"  bez przesunięcia: od najbardziej podobnej innej litery średnio {(d0 + 1e9 * np.eye(26)).min(axis=1).mean():.1f} piksela")


def identyczne_rzuty(litery):
    rzuty = cechy(na_polu(litery), "proj")
    pary = [f"{LETTERS[i]}-{LETTERS[j]}" for i in range(26) for j in range(i + 1, 26) if np.array_equal(rzuty[i], rzuty[j])]
    print("Pary liter o identycznych rzutach:", ", ".join(pary) if pary else "brak")


def zapisz_wyniki(opis, cfg, seed, w, traf_wzorca):
    klucze = sorted(w["traf"])
    plik = HERE / "wyniki_cw4.csv"
    nowy = not plik.exists()
    with open(plik, "a", newline="", encoding="utf-8") as f:
        zapis = csv.writer(f)
        if nowy:
            zapis.writerow(["wersja", "opis", "seed", "margin", "train_shifts", "features", "hidden", "p_train", "n_copies",
                            "optimizer", "lr", "epochs", "batch", "patience", "n_wejsc", "n_param", "n_ucz", "epoki", "czas_s"]
                           + [f"traf_s{s}_p{p:.2f}" for s, p in klucze] + [f"wzorzec_s{s}_p{p:.2f}" for s, p in klucze])
        zapis.writerow(["pytorch", opis, seed, margin, len(przesuniecia_uczace(cfg["train_shifts"])), cfg["features"],
                        "-".join(map(str, cfg["hidden"])), cfg["p_train"], cfg["n_copies"], cfg["optimizer"], cfg["lr"],
                        cfg["epochs"], cfg["batch"], cfg["patience"], w["n_wejsc"], w["n_param"], w["n_ucz"], w["epoki"],
                        f"{w['czas']:.2f}"] + [f"{w['traf'][k]:.2f}" for k in klucze] + [f"{traf_wzorca[k]:.2f}" for k in klucze])


# ------------------------------ program -------------------------------
def main():
    litery = wczytaj_litery()
    test = zbiory_testowe(litery)
    wzorce_pola = na_polu(litery)
    traf_wzorca = {k: 100.0 * np.mean(dopasowanie_do_wzorca(x, wzorce_pola) == y) for k, (x, y) in test.items()}
    print(f"Pole: {wzorce_pola.shape[1]} x {wzorce_pola.shape[2]} pikseli ({wzorce_pola[0].size} wejść przy surowych pikselach)")
    odleglosci_po_przesunieciu(litery)
    identyczne_rzuty(litery)

    bazowa = dict(train_shifts=train_shifts, features=features, hidden=hidden, p_train=p_train, n_copies=n_copies,
                  optimizer=optimizer, lr=lr, epochs=epochs, batch=batch, patience=patience)
    if sweep_param is None:
        konfiguracje = [("bazowa", bazowa)]
    else:
        konfiguracje = [(f"{sweep_param}={v}", {**bazowa, sweep_param: v}) for v in sweep_values]

    podsumowanie = []
    for opis, cfg in konfiguracje:
        print(f"\n=== Konfiguracja: {opis} (wejście: {cfg['features']}, "
              f"przesunięć uczących: {len(przesuniecia_uczace(cfg['train_shifts']))}) ===")
        wyniki = []
        for seed in seeds:
            w = eksperyment(cfg, seed, litery, test)
            wyniki.append(w)
            zapisz_wyniki(opis, cfg, seed, w, traf_wzorca)
            print(f"  ziarno {seed}: przykładów uczących {w['n_ucz']}, wejść {w['n_wejsc']}, parametrów {w['n_param']}, "
                  f"epoki {w['epoki']}, czas {w['czas']:.1f} s")
        sr = {k: np.mean([w["traf"][k] for w in wyniki]) for k in test}
        od = {k: np.std([w["traf"][k] for w in wyniki]) for k in test}
        podsumowanie.append((opis, sr, od))
        print(f"  {'przesunięcie':<14}" + "".join(f"{'MLP, p=' + str(p):>18}{'wzorzec, p=' + str(p):>18}" for p in P_TEST))
        for s in [s for s in TEST_SHIFTS if s <= margin]:
            print(f"  {s:<14}" + "".join(f"{sr[(s, p)]:>11.1f} ±{od[(s, p)]:4.1f}{traf_wzorca[(s, p)]:>18.1f}" for p in P_TEST))

        if sweep_param is None:                            # wykresy szczegółowe jednej konfiguracji
            if cfg["features"].startswith("pixels"):
                wykres_wag(wyniki[0]["model"], wzorce_pola.shape[1:], f"Wagi neuronów ukrytych (ziarno {seeds[0]})", "cw4_wagi.png")
            klucz = (1, 0.0) if 1 <= margin else (0, 0.0)
            wykres_bledow(test[klucz][0], test[klucz][1], wyniki[0]["odp"][klucz],
                          f"Błędnie rozpoznane litery: przesunięcie {klucz[0]}, bez szumu (prawdziwa → rozpoznana)", "cw4_bledy.png")

    nazwa = "cw4_trafnosc.png" if sweep_param is None else f"cw4_seria_{sweep_param}_trafnosc.png"
    wykres_trafnosci([(f"MLP: {opis}", sr, od) for opis, sr, od in podsumowanie], traf_wzorca,
                     "Trafność w funkcji przesunięcia testowego (średnia ± odch. std.)", nazwa)
    print(f"\nWyniki dopisano do {HERE / 'wyniki_cw4.csv'}; wykresy zapisano w {PLOTS}")
    if matplotlib.get_backend().lower() != "agg":
        plt.show()


if __name__ == "__main__":
    main()

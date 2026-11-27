"""Tworzy pliki danych do cwiczen: litery5x7.csv, mnist.npz i mnist.mat.

Uruchomienie:  python przygotuj_dane.py
Wymaga pakietow numpy i scipy. Plik mnist.npz (11 MB) jest pobierany z serwera
zbiorow danych biblioteki Keras, jesli nie ma go w tym katalogu.

litery5x7.csv  - 26 wierszy: litera i 35 pikseli (0/1) czytanych wierszami obrazu 7x5;
                 wzorce sa takie same jak w wykladzie (Shalow/scripts/letters.py)
mnist.npz      - zbior MNIST w formacie biblioteki Keras (wersja TensorFlow cwiczenia 4)
mnist.mat      - ten sam zbior dla wersji MATLAB: XTrain (60000x784 uint8), YTrain (60000x1 uint8,
                 cyfry 0-9), XTest (10000x784 uint8), YTest (10000x1 uint8);
                 wiersz to obraz 28x28 zapisany wierszami
Wersja PyTorch pobiera MNIST sama (torchvision) do podkatalogu MNIST/.
"""
import sys
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
MNIST_URL = "https://storage.googleapis.com/tensorflow/tf-keras-datasets/mnist.npz"


def litery_csv():
    sys.path.insert(0, str(HERE.parent.parent / "scripts"))      # wzorce liter z wykladu
    from letters import NAMES, alphabet
    x = alphabet().astype(int)
    assert x.shape == (26, 35)
    lines = ["litera," + ",".join(f"p{i}" for i in range(1, 36))]
    lines += [name + "," + ",".join(str(v) for v in row) for name, row in zip(NAMES, x)]
    (HERE / "litery5x7.csv").write_text("\n".join(lines) + "\n", encoding="ascii")
    print("zapisano litery5x7.csv:", x.shape, "zapalonych pikseli:", int(x.sum()))


def mnist_mat():
    from scipy.io import savemat
    npz = HERE / "mnist.npz"
    if not npz.exists():
        print("pobieranie", MNIST_URL)
        urllib.request.urlretrieve(MNIST_URL, npz)
    with np.load(npz) as d:
        x_train, y_train, x_test, y_test = d["x_train"], d["y_train"], d["x_test"], d["y_test"]
    assert x_train.shape == (60000, 28, 28) and x_test.shape == (10000, 28, 28)
    savemat(HERE / "mnist.mat",
            {"XTrain": x_train.reshape(60000, 784), "YTrain": y_train.reshape(-1, 1).astype(np.uint8),
             "XTest": x_test.reshape(10000, 784), "YTest": y_test.reshape(-1, 1).astype(np.uint8)},
            do_compression=True)
    print("zapisano mnist.mat:", x_train.shape, x_test.shape,
          "liczba przykladow na cyfre (uczace):", np.bincount(y_train).tolist())


if __name__ == "__main__":
    litery_csv()
    mnist_mat()

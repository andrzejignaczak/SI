function cw4_mnist()
%CW4_MNIST Ćwiczenie 4, część C: MLP na rzeczywistych obrazach (cyfry MNIST) - wersja MATLAB.
%   Program uczy sieć MLP 784-hidden-10 (patternnet) rozpoznawania odręcznych cyfr, oblicza błąd
%   testowy, macierz pomyłek i błąd na obrazach przesuniętych. Dane są wczytywane z pliku
%   cwiczenia/dane/mnist.mat. Wyniki są dopisywane do pliku wyniki_cw4_mnist.csv, a wykresy
%   zapisywane w podkatalogu wykresy (obok tego pliku).
%
%   Uruchomienie: cw4_mnist        (albo przycisk Run)

%% ============================== PARAMETRY ==============================
hidden = 100;                % neurony w kolejnych warstwach ukrytych
n_train = 60000;             % liczba obrazów uczących (losowy podzbiór); 10 % z nich to zbiór walidacyjny
epochs = 300;                % maksymalna liczba epok (trainscg poprawia wagi raz na epokę, więc potrzebuje
                             % ich więcej niż Adam w wersjach Python, który robi to po każdej paczce)
patience = 5;                % cierpliwość wczesnego zatrzymania (max_fail); 0 = bez wczesnego zatrzymania
optimizer = "trainscg";      % algorytm uczenia (trainlm jest tu niepraktyczny: pamięć i czas)
test_shift = 0:4;            % przesunięcia obrazów testowych [piksele]
seeds = 1:3;                 % ziarna losowe; jedno ziarno = jedno uczenie

% Seria eksperymentów: nazwa badanego parametru i lista jego wartości.
% sweep_param = "" oznacza jedną konfigurację, złożoną z parametrów powyżej.
sweep_param = "";            % np. "hidden" albo "n_train"
sweep_values = {};           % np. {10, 30, 100, 300} albo {1000, 5000, 20000, 60000}
%% =======================================================================

S.testShift = test_shift;
S.folder = fileparts(mfilename("fullpath"));
S.plots = fullfile(S.folder, "wykresy");
dane = load(fullfile(S.folder, "..", "..", "dane", "mnist.mat"));
D.Xucz = double(dane.XTrain')/255;                % 784 x 60000, wartości 0-1; kolumna = obraz zapisany wierszami
D.yucz = double(dane.YTrain');                    % cyfry 0-9
D.Xtest = double(dane.XTest')/255;
D.ytest = double(dane.YTest');
fprintf("MNIST: %d obrazów uczących, %d testowych, rozmiar 28x28\n", size(D.Xucz, 2), size(D.Xtest, 2));

bazowa = struct(hidden=hidden, n_train=n_train, epochs=epochs, patience=patience, optimizer=optimizer);
if strlength(sweep_param) == 0
    opisy = "bazowa";
    konfiguracje = {bazowa};
else
    opisy = strings(1, numel(sweep_values));
    konfiguracje = cell(1, numel(sweep_values));
    for k = 1:numel(sweep_values)
        konfiguracje{k} = bazowa;
        konfiguracje{k}.(sweep_param) = sweep_values{k};
        opisy(k) = sweep_param + "=" + strjoin(string(sweep_values{k}), "-");
    end
end

nK = numel(konfiguracje);
nS = numel(seeds);
wyniki = cell(nK, nS);
for k = 1:nK
    fprintf("\n=== Konfiguracja: %s ===\n", opisy(k));
    for s = 1:nS
        w = eksperyment(konfiguracje{k}, seeds(s), D, S);
        wyniki{k, s} = w;
        zapiszWyniki(opisy(k), konfiguracje{k}, seeds(s), w, S);
        fprintf("  ziarno %d: uczących %d, walidacyjnych %d, parametrów %d, epoki %d, czas %.1f s, " + ...
            "błąd wal. %.2f %%, błąd testowy %.2f %%\n", seeds(s), w.nUcz, w.nWal, w.nParam, w.epoki, w.czas, ...
            w.bladWal, w.bladTest);
    end
    if strlength(sweep_param) == 0                % wykresy szczegółowe jednej konfiguracji
        w = wyniki{1, 1};
        wykresKrzywych("ziarno " + seeds(1), wyniki(1, 1), "Krzywe uczenia", "cw4_mnist_krzywe.png", S);
        wykresPomylek(w.pomylki, sprintf("Macierz pomyłek (ziarno %d, błąd testowy %.2f %%)", seeds(1), w.bladTest), S);
        najczesciejMylone(w.pomylki);
        wykresBledow(D, w.odp, S);
        wykresWag(w.net, "Wagi neuronów ukrytych (ziarno " + seeds(1) + ")", S);
    end
end

wyniki = cell2mat(wyniki);
if strlength(sweep_param) == 0
    znacznik = "";
else
    znacznik = "_seria_" + sweep_param;
    wykresKrzywych(opisy, num2cell(wyniki(:, 1))', "Krzywe uczenia (ziarno " + seeds(1) + ")", ...
        "cw4_mnist" + znacznik + "_krzywe.png", S);
end
wykresPrzesuniec(opisy, wyniki, "cw4_mnist" + znacznik + "_przesuniecie.png", S);

fprintf("\n=== Podsumowanie (średnia ± odchylenie standardowe z ziaren) ===\n");
fprintf("%-22s%10s%10s%7s%10s%18s", "konfiguracja", "parametry", "uczących", "epoki", "czas [s]", "błąd test. [%]");
fprintf("%10s", "przes. " + test_shift(test_shift > 0));
fprintf("\n");
for k = 1:nK
    w = wyniki(k, :);
    przes = mean(vertcat(w.bladPrzes), 1);
    fprintf("%-22s%10d%10d%7.0f%10.1f%11.2f ±%5.2f", opisy(k), w(1).nParam, w(1).nUcz, mean([w.epoki]), ...
        mean([w.czas]), mean([w.bladTest]), std([w.bladTest], 1));
    fprintf("%10.1f", przes(test_shift > 0));
    fprintf("\n");
end
fprintf("Literatura (LeCun i in., 1998): klasyfikator liniowy 12 %%, k najbliższych sąsiadów 5,0 %%, " + ...
    "MLP 300 neuronów 4,7 %%, LeNet-5 0,95 %%\n");
fprintf("\nWyniki dopisano do %s; wykresy zapisano w %s\n", fullfile(S.folder, "wyniki_cw4_mnist.csv"), S.plots);
end

%% ------------------------------- dane ---------------------------------
function X = przesun(X, dy, dx)
% Przesuwa obrazy (kolumny X) o (dy, dx) pikseli; odsłonięty brzeg jest wypełniany zerami (bez zawijania).
n = size(X, 2);
obrazy = permute(reshape(X, 28, 28, n), [2 1 3]);            % wiersze x kolumny x n
wynik = zeros(28, 28, n);
wynik(max(1 + dy, 1):min(28 + dy, 28), max(1 + dx, 1):min(28 + dx, 28), :) = ...
    obrazy(max(1 - dy, 1):min(28 - dy, 28), max(1 - dx, 1):min(28 - dx, 28), :);
X = reshape(permute(wynik, [2 1 3]), 784, n);
end

%% --------------------------- jedno uczenie ----------------------------
function w = eksperyment(cfg, seed, D, S)
rng(seed);
wybrane = randperm(size(D.Xucz, 2), cfg.n_train);            % losowy podzbiór
nWal = floor(cfg.n_train/10);                                % 10 % na walidację
iWal = wybrane(1:nWal);
iTr = wybrane(nWal + 1:end);
cele = eye(10);                                              % kodowanie "1 z 10": cyfra c -> kolumna c + 1

% Sieć: 784 wejścia - warstwy ukryte (logsig) - 10 wyjść (softmax), entropia krzyżowa
net = patternnet(cfg.hidden, cfg.optimizer, "crossentropy");
net.inputs{1}.processFcns = {};                              % piksele już w zakresie 0-1; wagi widać jako obrazy 28x28
net.outputs{net.numLayers}.processFcns = {};
for k = 1:numel(cfg.hidden)
    net.layers{k}.transferFcn = "logsig";
end
net.trainParam.epochs = cfg.epochs;
net.trainParam.min_grad = 0;
net.trainParam.showWindow = false;
net.divideFcn = "divideind";
net.divideParam.trainInd = 1:numel(iTr);
if cfg.patience > 0                                          % zbiór walidacyjny zatrzymuje uczenie
    net.divideParam.valInd = numel(iTr) + (1:nWal);
    net.divideParam.testInd = [];
    net.trainParam.max_fail = cfg.patience;
else                                                         % błąd walidacyjny tylko śledzony
    net.divideParam.valInd = [];
    net.divideParam.testInd = numel(iTr) + (1:nWal);
end
tic;
[net, tr] = train(net, D.Xucz(:, [iTr iWal]), cele(:, D.yucz([iTr iWal]) + 1));
w.czas = toc;
w.krzywaUcz = tr.perf(2:end);
if cfg.patience > 0
    w.krzywaWal = tr.vperf(2:end);
else
    w.krzywaWal = tr.tperf(2:end);
end
w.epoki = tr.num_epochs;
w.nUcz = numel(iTr);
w.nWal = nWal;
w.nParam = net.numWeightElements;
w.net = net;

w.odp = rozpoznaj(net, D.Xtest);
w.bladWal = 100*mean(rozpoznaj(net, D.Xucz(:, iWal)) ~= D.yucz(iWal));
w.bladTest = 100*mean(w.odp ~= D.ytest);
w.bladPrzes = zeros(1, numel(S.testShift));
for k = 1:numel(S.testShift)                                 % średni błąd dla 4 kierunków: lewo, prawo, góra, dół
    s = S.testShift(k);
    if s == 0
        kierunki = [0 0];
    else
        kierunki = [0 s; 0 -s; s 0; -s 0];
    end
    bledy = zeros(1, size(kierunki, 1));
    for j = 1:size(kierunki, 1)
        bledy(j) = 100*mean(rozpoznaj(net, przesun(D.Xtest, kierunki(j, 1), kierunki(j, 2))) ~= D.ytest);
    end
    w.bladPrzes(k) = mean(bledy);
end
w.pomylki = accumarray([D.ytest' w.odp'] + 1, 1, [10 10]);    % wiersz: cyfra prawdziwa, kolumna: rozpoznana
end

function y = rozpoznaj(net, X)
% Rozpoznana cyfra (0-9) to numer wyjścia o największej wartości, pomniejszony o 1.
[~, y] = max(net(X), [], 1);
y = y - 1;
end

%% ------------------------------ wykresy -------------------------------
function zapiszWykres(fig, nazwa, S)
if ~isfolder(S.plots)
    mkdir(S.plots);
end
exportgraphics(fig, fullfile(S.plots, nazwa), Resolution=150);
end

function wykresKrzywych(etykiety, wyniki, tytul, nazwa, S)
fig = figure(Name=tytul);
kolory = lines(numel(wyniki));
for k = 1:numel(wyniki)
    semilogy(wyniki{k}.krzywaUcz, "-", Color=kolory(k, :), LineWidth=1.2, DisplayName=etykiety(k) + ": uczący");
    hold on;
    semilogy(wyniki{k}.krzywaWal, "--", Color=kolory(k, :), LineWidth=1.2, DisplayName=etykiety(k) + ": walidacyjny");
end
hold off;
grid on;
xlabel("epoka");
ylabel("błąd (entropia krzyżowa, skala logarytmiczna)");
title(tytul);
legend(Location="eastoutside", Interpreter="none");
zapiszWykres(fig, nazwa, S);
end

function wykresPomylek(pomylki, tytul, S)
fig = figure(Name="Macierz pomyłek");
bezPrzekatnej = pomylki.*(1 - eye(10));           % kolor pokazuje tylko pomyłki
imagesc(0:9, 0:9, bezPrzekatnej);
axis image;
colormap(fig, flipud(gray));
cb = colorbar;
cb.Label.String = "liczba pomyłek";
[kol, wie] = meshgrid(0:9, 0:9);
text(kol(:), wie(:), string(pomylki(:)), HorizontalAlignment="center", FontSize=7, Color=[0.85 0.33 0.1]);
set(gca, XTick=0:9, YTick=0:9);
xlabel("cyfra rozpoznana");
ylabel("cyfra prawdziwa");
title(tytul);
zapiszWykres(fig, "cw4_mnist_macierz_pomylek.png", S);
end

function wykresBledow(D, odp, S)
% 16 przykładów błędnie rozpoznanych cyfr z etykietą prawdziwą i rozpoznaną.
bledne = find(odp ~= D.ytest, 16);
fig = figure(Name="Błędnie rozpoznane cyfry", Position=[100 100 1000 320]);
uklad = tiledlayout(fig, 2, 8, TileSpacing="compact");
for i = bledne
    nexttile(uklad);
    imagesc(reshape(D.Xtest(:, i), 28, 28)', [0 1]);
    axis image off;
    title(D.ytest(i) + " → " + odp(i));
end
colormap(fig, flipud(gray));
title(uklad, "Błędnie rozpoznane cyfry (prawdziwa → rozpoznana)");
zapiszWykres(fig, "cw4_mnist_bledy.png", S);
end

function wykresPrzesuniec(etykiety, wyniki, nazwa, S)
fig = figure(Name="Błąd a przesunięcie");
znaczniki = ["o" "s" "^" "d" "v" "<" ">"];
for k = 1:size(wyniki, 1)
    przes = vertcat(wyniki(k, :).bladPrzes);
    errorbar(S.testShift, mean(przes, 1), std(przes, 1, 1), "-" + znaczniki(mod(k - 1, 7) + 1), LineWidth=1.2, ...
        DisplayName=etykiety(k));
    hold on;
end
hold off;
grid on;
xticks(S.testShift);
xlabel("przesunięcie obrazów testowych [piksele]");
ylabel("błąd testowy [%]");
title("Błąd testowy w funkcji przesunięcia (średnia ± odch. std.)");
legend(Location="northwest", Interpreter="none");
zapiszWykres(fig, nazwa, S);
end

function wykresWag(net, tytul, S)
% Wagi pierwszych neuronów ukrytych jako obrazy 28x28 (czerwone dodatnie, niebieskie ujemne).
wagi = net.IW{1, 1};
ile = min(8, size(wagi, 1));
fig = figure(Name="Wagi neuronów ukrytych", Position=[100 100 150*ile 210]);
uklad = tiledlayout(fig, 1, ile, TileSpacing="compact");
for k = 1:ile
    nexttile(uklad);
    zakres = max(abs(wagi(k, :)));
    imagesc(reshape(wagi(k, :), 28, 28)', [-zakres zakres]);
    axis image off;
    title("neuron " + k, FontSize=8);
end
t = linspace(0, 1, 128)';
colormap(fig, [t t ones(128, 1); ones(128, 1) flipud(t) flipud(t)]);
title(uklad, tytul, FontSize=10);
zapiszWykres(fig, "cw4_mnist_wagi.png", S);
end

%% ------------------------------ wyniki --------------------------------
function zapiszWyniki(opis, cfg, seed, w, S)
plik = fullfile(S.folder, "wyniki_cw4_mnist.csv");
nowy = ~isfile(plik);
fid = fopen(plik, "a", "n", "UTF-8");
if nowy
    fprintf(fid, "wersja,opis,seed,hidden,n_train,epochs,patience,optimizer,lr,batch,n_param,n_ucz,n_wal,epoki,czas_s," + ...
        "blad_wal_proc,blad_test_proc");
    fprintf(fid, ",blad_przes_%d", S.testShift);
    fprintf(fid, "\n");
end
fprintf(fid, "matlab,%s,%d,%s,%d,%d,%d,%s,,caly_zbior,%d,%d,%d,%d,%.1f,%.2f,%.2f", opis, seed, ...
    strjoin(string(cfg.hidden), "-"), cfg.n_train, cfg.epochs, cfg.patience, cfg.optimizer, w.nParam, w.nUcz, w.nWal, ...
    w.epoki, w.czas, w.bladWal, w.bladTest);
fprintf(fid, ",%.2f", w.bladPrzes);
fprintf(fid, "\n");
fclose(fid);
end

function najczesciejMylone(pomylki)
razem = triu(pomylki + pomylki', 1);
[liczby, kolejnosc] = sort(razem(:), "descend");
fprintf("Najczęściej mylone pary cyfr (w obu kierunkach łącznie):\n");
for k = 1:5
    [i, j] = ind2sub(size(razem), kolejnosc(k));
    fprintf("  %d-%d: %d pomyłek\n", i - 1, j - 1, liczby(k));
end
end

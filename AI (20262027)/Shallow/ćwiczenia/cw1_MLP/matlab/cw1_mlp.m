function wyniki = cw1_mlp()
%   CW1_MLP Ćwiczenie 1: perceptron wielowarstwowy (MLP) w rozpoznawaniu zaszumionych liter.
%   Program uczy sieć MLP (patternnet) rozpoznawania 26 liter 5x7, ocenia ją na zaszumionych
%   literach i porównuje z dopasowaniem do wzorca. Wszystkie parametry są zebrane poniżej.
%   Wyniki są dopisywane do plików wyniki_cw1.csv i krzywe_cw1.csv, a wykresy zapisywane
%   w podkatalogu wykresy.
%
%   Uruchomienie: cw1_mlp          (albo przycisk Run)
%                 w = cw1_mlp;     (wyniki wszystkich przebiegów uczenia w tablicy struktur w)

%% ============================== PARAMETRY ==============================
hidden = 25;                 % neurony w kolejnych warstwach ukrytych, np. 25 albo [50 25]
activation = "logsig";       % funkcja aktywacji warstw ukrytych: "logsig" (sigmoid), "tansig", "poslin" (ReLU)
loss = "crossentropy";       % funkcja błędu: "crossentropy" (entropia krzyżowa) albo "mse"
optimizer = "trainscg";      % algorytm uczenia: "traingd", "traingdm", "traingdx", "trainscg", "trainlm"
lr = 10;                     % współczynnik uczenia (tylko traingd, traingdm, traingdx); 
momentum = 0.9;              % momentum (tylko traingdm, traingdx)
epochs = 500;                % maksymalna liczba epok
patience = 20;               % wczasne zatrzymanie (max_fail); 0 = bez wczesnego zatrzymania
p_train = 0;                 % szum w danych uczących; 0 = uczenie tylko na wzorcach
n_copies = 20;               % liczba zaszumionych kopii każdej litery (gdy p_train > 0)
l2 = 0;                      % regularyzacja (performParam.regularization, zakres 0-1)
seeds = 1:5;                 % ziarna losowe generatora; jedno ziarno = jedno uczenie

% Seria eksperymentów: nazwa badanego parametru i lista jego wartości.
% sweep_param = "" oznacza jedną konfigurację, złożoną z parametrów powyżej.
sweep_param = "";            % np. "hidden"
sweep_values = {};           % np. {2, 5, 10, 25, 50, 100} albo {[25 25], [50 25]}

% Ustawienia stałe dla wszystkich eksperymentów (nie zmieniaj ich między uruchomieniami)
S.pTest = 0:0.05:0.30;       % poziomy szumu w zbiorze testowym
S.nTest = 100;               % liczba zaszumionych kopii każdej litery na poziom szumu
S.nVal = 20;                 % liczba zaszumionych kopii każdej litery w zbiorze walidacyjnym
S.pVal = 0.10;               % szum zbioru walidacyjnego (ten sam we wszystkich konfiguracjach)
S.testSeed = 12345;          % ziarno zbioru testowego: ten sam zbiór w każdym uruchomieniu
S.pConf = 0.20;              % poziom szumu, dla którego liczona jest macierz pomyłek
%% =======================================================================

S.folder = fileparts(mfilename("fullpath"));
S.plots = fullfile(S.folder, "wykresy");
[wzorce, S.letters] = wczytajLitery(fullfile(S.folder, "..", "..", "dane", "litery5x7.csv"));

% Zbiór testowy i punkt odniesienia (dopasowanie do wzorca)
rng(S.testSeed);
nP = numel(S.pTest);
test = cell(1, nP);
trafWzorca = zeros(1, nP);
for k = 1:nP
    [test{k}.X, test{k}.y] = kopieZSzumem(wzorce, S.pTest(k), S.nTest);
    trafWzorca(k) = 100*mean(dopasowanieDoWzorca(test{k}.X, wzorce) == test{k}.y);
end
odleglosci = wypiszOdleglosci(wzorce, S.letters);

bazowa = struct(hidden=hidden, activation=activation, loss=loss, optimizer=optimizer, lr=lr, ...
    momentum=momentum, epochs=epochs, patience=patience, p_train=p_train, n_copies=n_copies, l2=l2);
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
srednia = zeros(nK, nP);
odchylenie = zeros(nK, nP);
for k = 1:nK
    fprintf("\n=== Konfiguracja: %s ===\n", opisy(k));
    traf = zeros(nS, nP);
    for s = 1:nS
        w = eksperyment(konfiguracje{k}, seeds(s), wzorce, test, S);
        wyniki{k, s} = w;
        traf(s, :) = w.traf;
        zapiszWyniki(opisy(k), konfiguracje{k}, seeds(s), w, trafWzorca, S);
        fprintf("  ziarno generatora %d: epoki %4d, czas %6.2f s, parametry %d, trafność wal. %5.1f %%, " + ...
            "test p=0: %5.1f %%, p=0,1: %5.1f %%, p=0,2: %5.1f %%  (%s)\n", seeds(s), w.epoki, w.czas, ...
            w.nParam, w.trafWal, w.traf(1), w.traf(3), w.traf(5), w.stop);
    end
    srednia(k, :) = mean(traf, 1);
    odchylenie(k, :) = std(traf, 1, 1);

    if strlength(sweep_param) == 0                % wykresy szczegółowe jednej konfiguracji
        wykresKrzywych("ziarno generatora " + seeds(1), wyniki(1, 1), "Krzywe uczenia", "cw1_krzywe_uczenia.png", S);
        wykresTrafnosci("MLP (średnia ± odch. std.)", srednia, odchylenie, trafWzorca, ...
            "Trafność w funkcji szumu", "cw1_trafnosc.png", S);
        pomylki = zeros(26);
        for s = 1:nS
            pomylki = pomylki + wyniki{1, s}.pomylki;
        end
        wykresPomylek(pomylki, sprintf("Macierz pomyłek, p = %.2f (suma z %d przebiegów uczenia)", S.pConf, nS), ...
            "cw1_macierz_pomylek.png", S);
        najczesciejMylone(pomylki, odleglosci, S);
        wykresWag(wyniki{1, 1}.net, "Wagi neuronów ukrytych (ziarno generatora " + seeds(1) + ")", "cw1_wagi.png", S);
    end
end

if strlength(sweep_param) > 0                     % wykresy porównawcze serii
    wykresKrzywych(opisy, wyniki(:, 1)', "Krzywe uczenia (ziarno generatora" + seeds(1) + ")", ...
        "cw1_seria_" + sweep_param + "_krzywe.png", S);
    wykresTrafnosci(opisy, srednia, odchylenie, trafWzorca, ...
        "Trafność w funkcji szumu (średnia ± odch. std.)", "cw1_seria_" + sweep_param + "_trafnosc.png", S);
end

fprintf("\n=== Podsumowanie (średnia ± odchylenie standardowe z ziaren) ===\n");
fprintf("%-28s%10s%8s%10s%14s%14s%14s\n", "konfiguracja", "parametry", "epoki", "czas [s]", "p=0", "p=0,1", "p=0,2");
for k = 1:nK
    w = [wyniki{k, :}];
    fprintf("%-28s%10d%8.0f%10.2f", opisy(k), w(1).nParam, mean([w.epoki]), mean([w.czas]));
    fprintf("%8.1f ±%4.1f", [srednia(k, [1 3 5]); odchylenie(k, [1 3 5])]);
    fprintf("\n");
end
fprintf("%-28s%10s%8s%10s%8.1f      %8.1f      %8.1f\n", "dopasowanie do wzorca", "-", "-", "-", trafWzorca([1 3 5]));
fprintf("\nWyniki dopisano do %s; wykresy zapisano w %s\n", fullfile(S.folder, "wyniki_cw1.csv"), S.plots);
wyniki = cell2mat(wyniki);
end

%% ------------------------------- dane ---------------------------------
function [X, litery] = wczytajLitery(plik)
% Zwraca macierz 35x26 (kolumna = litera, piksele 0/1 czytane wierszami obrazu 7x5) i nazwy liter.
tabela = readtable(plik);
X = table2array(tabela(:, 2:end))';
litery = string(tabela.litera)';
end

function Xn = zaszum(X, p)
% Odwraca każdy piksel niezależnie z prawdopodobieństwem p.
Xn = abs(X - (rand(size(X)) < p));
end

function [X, y] = kopieZSzumem(wzorce, p, n)
% n zaszumionych kopii każdej litery; zwraca obrazy (kolumny) i numery liter (1-26).
X = zaszum(repmat(wzorce, 1, n), p);
y = repmat(1:size(wzorce, 2), 1, n);
end

function y = dopasowanieDoWzorca(X, wzorce)
% Punkt odniesienia: numer wzorca o najmniejszej odległości Hamminga.
odl = X'*(1 - wzorce) + (1 - X')*wzorce;          % obrazy x wzorce
[~, y] = min(odl, [], 2);
y = y';
end

%% --------------------------- jedno uczenie ----------------------------
function w = eksperyment(cfg, seed, wzorce, test, S)
% Jedno uczenie dla konfiguracji cfg i ziarna seed; zwraca strukturę wyników.

% Zbiór uczący: wzorce i (gdy p_train > 0) ich zaszumione kopie
rng(seed);
Xtr = wzorce;
ytr = 1:26;
if cfg.p_train > 0
    [Xn, yn] = kopieZSzumem(wzorce, cfg.p_train, cfg.n_copies);
    Xtr = [Xtr Xn];
    ytr = [ytr yn];
end
% Zbiór walidacyjny: zaszumione kopie generowane z innym ziarnem
rng(seed + 1000);
pVal = S.pVal;
[Xval, yval] = kopieZSzumem(wzorce, pVal, S.nVal);
cele = eye(26);                                   % kodowanie "1 z 26"

% Sieć: 35 wejść - warstwy ukryte - 26 wyjść (softmax)
rng(seed);
funkcjaBledu = cfg.loss;
if cfg.optimizer == "trainlm" && funkcjaBledu == "crossentropy"
    funkcjaBledu = "mse";                         % trainlm działa tylko z błędem średniokwadratowym
end
net = patternnet(cfg.hidden, cfg.optimizer, funkcjaBledu);
net.inputs{1}.processFcns = {};                   % piksele bez skalowania: wagi można pokazać jako obrazy 5x7
net.outputs{net.numLayers}.processFcns = {};
for k = 1:numel(cfg.hidden)
    net.layers{k}.transferFcn = cfg.activation;
end
net.performParam.regularization = cfg.l2;
net.trainParam.epochs = cfg.epochs;
net.trainParam.showWindow = false;
if cfg.optimizer ~= "trainlm"
    % O końcu uczenia decydują tylko liczba epok i wczesne zatrzymanie. Wyjątek: trainlm zachowuje
    % domyślne kryterium minimalnego gradientu.
    net.trainParam.min_grad = 0;
end
if isfield(net.trainParam, "lr")
    net.trainParam.lr = cfg.lr;
end
if isfield(net.trainParam, "mc")
    net.trainParam.mc = cfg.momentum;
end

% Podział danych według numerów próbek
nTr = size(Xtr, 2);
nVal = size(Xval, 2);
net.divideFcn = "divideind";
net.divideParam.trainInd = 1:nTr;
if cfg.patience > 0                               % zbiór walidacyjny zatrzymuje uczenie
    net.divideParam.valInd = nTr + (1:nVal);
    net.divideParam.testInd = [];
    net.trainParam.max_fail = cfg.patience;
else                                              % błąd walidacyjny tylko śledzony, bez wpływu na uczenie
    net.divideParam.valInd = [];
    net.divideParam.testInd = nTr + (1:nVal);
end

tic;
[net, tr] = train(net, [Xtr Xval], [cele(:, ytr) cele(:, yval)]);
w.czas = toc;

% Krzywe uczenia: błąd po każdej epoce (pierwszy element to stan przed uczeniem)
w.krzywaUcz = tr.perf(2:end);
if cfg.patience > 0
    w.krzywaWal = tr.vperf(2:end);
else
    w.krzywaWal = tr.tperf(2:end);
end
w.epoki = tr.num_epochs;
w.stop = string(tr.stop);
w.nParam = net.numWeightElements;
w.nUcz = nTr;
w.net = net;

% Ocena: zbiór walidacyjny, zbiór testowy, macierz pomyłek
w.trafWal = 100*mean(rozpoznaj(net, Xval) == yval);
w.traf = zeros(1, numel(test));
for k = 1:numel(test)
    w.traf(k) = 100*mean(rozpoznaj(net, test{k}.X) == test{k}.y);
end
[~, kConf] = min(abs(S.pTest - S.pConf));
w.pomylki = accumarray([test{kConf}.y' rozpoznaj(net, test{kConf}.X)'], 1, [26 26]);   % wiersz: prawdziwa
end

function y = rozpoznaj(net, X)
% Rozpoznana litera to numer wyjścia o największej wartości.
[~, y] = max(net(X), [], 1);
end

%% ------------------------------ wykresy -------------------------------
function zapiszWykres(fig, nazwa, S)
if ~isfolder(S.plots)
    mkdir(S.plots);
end
exportgraphics(fig, fullfile(S.plots, nazwa), Resolution=150);
end

function wykresKrzywych(etykiety, wyniki, tytul, nazwa, S)
% Błąd uczący linią ciągłą, walidacyjny przerywaną; oś błędu w skali logarytmicznej.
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
ylabel("błąd (skala logarytmiczna)");
title(tytul);
legend(Location="eastoutside", Interpreter="none");
zapiszWykres(fig, nazwa, S);
end

function wykresTrafnosci(etykiety, srednia, odchylenie, trafWzorca, tytul, nazwa, S)
% Trafność w funkcji szumu testowego: średnia ze słupkami błędu i dopasowanie do wzorca.
fig = figure(Name=tytul);
znaczniki = ["o" "s" "^" "d" "v" "<" ">" "p" "h" "*"];
for k = 1:size(srednia, 1)
    errorbar(S.pTest, srednia(k, :), odchylenie(k, :), "-" + znaczniki(mod(k - 1, numel(znaczniki)) + 1), ...
        LineWidth=1.2, DisplayName=etykiety(k));
    hold on;
end
plot(S.pTest, trafWzorca, "k--x", LineWidth=1.2, DisplayName="dopasowanie do wzorca");
hold off;
grid on;
ylim([0 102]);
xlabel("poziom szumu p");
ylabel("trafność [%]");
title(tytul);
legend(Location="southwest", Interpreter="none");
zapiszWykres(fig, nazwa, S);
end

function wykresPomylek(pomylki, tytul, nazwa, S)
fig = figure(Name="Macierz pomyłek");
imagesc(pomylki);
axis image;
colormap(fig, flipud(gray));
cb = colorbar;
cb.Label.String = "liczba obrazów";
set(gca, XTick=1:26, XTickLabel=S.letters, YTick=1:26, YTickLabel=S.letters, XTickLabelRotation=0);
xlabel("litera rozpoznana");
ylabel("litera prawdziwa");
title(tytul);
zapiszWykres(fig, nazwa, S);
end

function wykresWag(net, tytul, nazwa, S)
% Wagi pierwszych neuronów ukrytych jako obrazy 5x7 (czerwone dodatnie, niebieskie ujemne).
wagi = net.IW{1, 1};                              % neurony ukryte x 35 pikseli
ile = min(6, size(wagi, 1));
fig = figure(Name="Wagi neuronów ukrytych", Position=[100 100 150*ile 260]);
uklad = tiledlayout(fig, 1, ile, TileSpacing="compact");
for k = 1:ile
    nexttile(uklad);
    zakres = max(abs(wagi(k, :)));
    imagesc(reshape(wagi(k, :), 5, 7)', [-zakres zakres]);
    axis image off;
    title("neuron " + k);
end
colormap(fig, niebieskoCzerwona());
title(uklad, tytul);
zapiszWykres(fig, nazwa, S);
end

function mapa = niebieskoCzerwona()
% Mapa kolorów: niebieski (ujemne) - biały (zero) - czerwony (dodatnie).
t = linspace(0, 1, 128)';
mapa = [t t ones(128, 1); ones(128, 1) flipud(t) flipud(t)];
end

%% ------------------------------ wyniki --------------------------------
function zapiszWyniki(opis, cfg, seed, w, trafWzorca, S)
plik = fullfile(S.folder, "wyniki_cw1.csv");
nowy = ~isfile(plik);
fid = fopen(plik, "a", "n", "UTF-8");
if nowy
    fprintf(fid, "wersja,opis,seed,hidden,activation,loss,optimizer,lr,momentum,epochs,batch,patience," + ...
        "p_train,n_copies,l2,n_param,n_ucz,epoki,czas_s,blad_ucz,blad_wal,traf_wal");
    fprintf(fid, ",traf_p%.2f", S.pTest);
    fprintf(fid, ",wzorzec_p%.2f", S.pTest);
    fprintf(fid, "\n");
end
fprintf(fid, "matlab,%s,%d,%s,%s,%s,%s,%g,%g,%d,caly_zbior,%d,%g,%d,%g,%d,%d,%d,%.2f,%.6g,%.6g,%.2f", ...
    opis, seed, strjoin(string(cfg.hidden), "-"), cfg.activation, cfg.loss, cfg.optimizer, cfg.lr, ...
    cfg.momentum, cfg.epochs, cfg.patience, cfg.p_train, cfg.n_copies, cfg.l2, w.nParam, w.nUcz, w.epoki, ...
    w.czas, w.krzywaUcz(end), w.krzywaWal(end), w.trafWal);
fprintf(fid, ",%.2f", w.traf);
fprintf(fid, ",%.2f", trafWzorca);
fprintf(fid, "\n");
fclose(fid);

plik = fullfile(S.folder, "krzywe_cw1.csv");
nowy = ~isfile(plik);
fid = fopen(plik, "a", "n", "UTF-8");
if nowy
    fprintf(fid, "opis,seed,epoka,blad_uczacy,blad_walidacyjny\n");
end
for e = 1:numel(w.krzywaUcz)
    fprintf(fid, "%s,%d,%d,%.6g,%.6g\n", opis, seed, e, w.krzywaUcz(e), w.krzywaWal(e));
end
fclose(fid);
end

function odl = wypiszOdleglosci(wzorce, litery)
odl = wzorce'*(1 - wzorce) + (1 - wzorce')*wzorce;
fprintf("\nOdległości Hamminga między wzorcami liter:\n   ");
fprintf(" %2s", litery);
fprintf("\n");
for k = 1:26
    fprintf("  %s", litery(k));
    fprintf(" %2d", odl(k, :));
    fprintf("\n");
end
end

function najczesciejMylone(pomylki, odleglosci, S)
% Pary liter mylonych najczęściej (w obu kierunkach łącznie) i odległość Hamminga ich wzorców.
razem = triu(pomylki + pomylki', 1);
[liczby, kolejnosc] = sort(razem(:), "descend");
fprintf("\nNajczęściej mylone pary liter przy p = %.2f:\n", S.pConf);
for k = 1:5
    if liczby(k) > 0
        [i, j] = ind2sub(size(razem), kolejnosc(k));
        fprintf("  %s-%s: %4d pomyłek, odległość Hamminga wzorców: %d\n", S.letters(i), S.letters(j), ...
            liczby(k), odleglosci(i, j));
    end
end
end

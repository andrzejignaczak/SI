function cw3_som()
%CW3_SOM Ćwiczenie 3: mapa samoorganizująca Kohonena - wersja MATLAB.
%   Mapa jest tworzona funkcją selforgmap i uczona funkcją train (wsadowy algorytm SOM).
%   Program uczy mapę na obrazach liter (bez etykiet), rysuje ją, oblicza miary jakości
%   i trafność rozpoznawania. Wyniki są dopisywane do pliku wyniki_cw3.csv, a wykresy
%   zapisywane w podkatalogu wykresy (obok tego pliku).
%
%   Uruchomienie: cw3_som          (albo przycisk Run)

%% ============================== PARAMETRY ==============================
map_size = [4 10];           % wymiary mapy: [wiersze kolumny]
topology = "hextop";         % siatka: "hextop" (heksagonalna) albo "gridtop" (prostokątna)
epochs = 200;                % liczba epok uczenia
init_neighbor = 3;           % początkowe sąsiedztwo (liczba kroków na siatce)
cover_steps = 100;           % liczba kroków porządkowania (zmniejszania sąsiedztwa)
p_train = 0;                 % szum w danych uczących; 0 = uczenie na samych wzorcach
n_copies = 20;               % liczba zaszumionych kopii każdej litery (gdy p_train > 0)
seed = 1;                    % ziarno losowe

% Seria eksperymentów: nazwa badanego parametru i lista jego wartości.
% sweep_param = "" oznacza jedną konfigurację, złożoną z parametrów powyżej.
sweep_param = "";            % np. "map_size" albo "seed"
sweep_values = {};           % np. {[3 3], [4 5], [4 10], [6 8], [10 10]} albo {1, 2, 3}

% Ustawienia stałe dla wszystkich eksperymentów (nie zmieniaj ich między uruchomieniami)
S.pCal = 0.1;                % zbiór kalibracyjny (etykietowanie neuronów): poziom szumu
S.nCal = 20;                 % zbiór kalibracyjny: liczba kopii każdej litery
S.pTest = [0 0.1 0.2];       % poziomy szumu w zbiorze testowym
S.nTest = 100;               % liczba zaszumionych kopii każdej litery na poziom szumu
S.testSeed = 12345;          % ziarno zbiorów kalibracyjnego i testowego: te same zbiory w każdym uruchomieniu
%% =======================================================================

S.folder = fileparts(mfilename("fullpath"));
S.plots = fullfile(S.folder, "wykresy");
[wzorce, S.letters] = wczytajLitery(fullfile(S.folder, "..", "..", "dane", "litery5x7.csv"));

rng(S.testSeed);
[cal.X, cal.y] = kopieZSzumem(wzorce, S.pCal, S.nCal);
test = cell(1, numel(S.pTest));
trafWzorca = zeros(1, numel(S.pTest));            % punkt odniesienia: dopasowanie do wzorca
for k = 1:numel(S.pTest)
    [test{k}.X, test{k}.y] = kopieZSzumem(wzorce, S.pTest(k), S.nTest);
    trafWzorca(k) = 100*mean(dopasowanieDoWzorca(test{k}.X, wzorce) == test{k}.y);
end

bazowa = struct(map_size=map_size, topology=topology, epochs=epochs, init_neighbor=init_neighbor, ...
    cover_steps=cover_steps, p_train=p_train, n_copies=n_copies, seed=seed);
if strlength(sweep_param) == 0
    opisy = "bazowa seed=" + seed;
    konfiguracje = {bazowa};
else
    opisy = strings(1, numel(sweep_values));
    konfiguracje = cell(1, numel(sweep_values));
    for k = 1:numel(sweep_values)
        konfiguracje{k} = bazowa;
        konfiguracje{k}.(sweep_param) = sweep_values{k};
        opisy(k) = sweep_param + "=" + strjoin(string(sweep_values{k}), "x");
    end
end

wyniki = zeros(numel(konfiguracje), 5 + numel(S.pTest));
for k = 1:numel(konfiguracje)
    wyniki(k, :) = eksperyment(opisy(k), konfiguracje{k}, wzorce, cal, test, trafWzorca, S);
end

fprintf("\n=== Podsumowanie ===\n%-26s%8s%8s%8s%8s", "konfiguracja", "QE", "TE [%]", "rozdz.", "martwe");
fprintf("%9s", "p=" + S.pTest);
fprintf("%8s\n", "korel.");
for k = 1:numel(konfiguracje)
    fprintf("%-26s%8.3f%8.1f%8d%8d", opisy(k), wyniki(k, 1:4));
    fprintf("%9.1f", wyniki(k, 5:end-1));
    fprintf("%8.2f\n", wyniki(k, end));
end
fprintf("%-26s%8s%8s%8s%8s", "dopasowanie do wzorca", "-", "-", "-", "-");
fprintf("%9.1f", trafWzorca);
fprintf("%8s\n", "-");
fprintf("\nWyniki dopisano do %s; wykresy zapisano w %s\n", fullfile(S.folder, "wyniki_cw3.csv"), S.plots);
end

%% ------------------------------- dane ---------------------------------
function [X, litery] = wczytajLitery(plik)
% Zwraca macierz 35x26 (kolumna = litera, piksele 0/1 czytane wierszami obrazu 7x5) i nazwy liter.
tabela = readtable(plik);
X = table2array(tabela(:, 2:end))';
litery = string(tabela.litera)';
end

function [X, y] = kopieZSzumem(wzorce, p, n)
% n zaszumionych kopii każdej litery (każdy piksel odwracany z prawdopodobieństwem p) i numery liter.
X = repmat(wzorce, 1, n);
X = abs(X - (rand(size(X)) < p));
y = repmat(1:size(wzorce, 2), 1, n);
end

function y = dopasowanieDoWzorca(X, wzorce)
% Punkt odniesienia (jak w ćwiczeniu 1): numer wzorca o najmniejszej odległości Hamminga.
odl = X'*(1 - wzorce) + (1 - X')*wzorce;          % obrazy x wzorce
[~, y] = min(odl, [], 2);
y = y';
end

%% --------------------------- jedno uczenie ----------------------------
function wiersz = eksperyment(opis, cfg, wzorce, cal, test, trafWzorca, S)
rng(cfg.seed);
Xucz = wzorce;
if cfg.p_train > 0                                % etykiety nie są używane w uczeniu
    Xucz = [wzorce kopieZSzumem(wzorce, cfg.p_train, cfg.n_copies)];
end

% Mapa: neurony na siatce, każdy z wektorem 35 wag
net = selforgmap(cfg.map_size, cfg.cover_steps, cfg.init_neighbor, cfg.topology, "linkdist");
net.trainParam.epochs = cfg.epochs;
net.trainParam.showWindow = false;
tic;
net = train(net, Xucz);                           % uczenie bez nauczyciela: tylko obrazy, bez etykiet
czas = toc;

M.W = net.IW{1, 1};                               % wagi: neurony x 35
M.pos = net.layers{1}.positions';                 % położenia neuronów na siatce
M.siatka = net.layers{1}.distances;               % odległości neuronów (liczba kroków na siatce)
M.rozmiar = cfg.map_size;
nNeur = size(M.W, 1);

% Miary jakości
D = dist(M.W, Xucz);                              % odległości wag od obrazów: neurony x obrazy
[posortowane, kolejnosc] = sort(D, 1);
qe = mean(posortowane(1, :));                                                % błąd kwantyzacji
te = 100*mean(M.siatka(sub2ind(size(M.siatka), kolejnosc(1, :), kolejnosc(2, :))) > 1);   % błąd topograficzny
bmuLiter = zwyciezcy(M, wzorce);
ileLiter = accumarray(bmuLiter', 1, [nNeur 1]);
rozdzielone = sum(ileLiter(bmuLiter) == 1);                                  % litery z własnym neuronem
martwe = nNeur - numel(unique(kolejnosc(1, :)));                             % neurony bez żadnego obrazu uczącego

% Etykiety neuronów ze zbioru kalibracyjnego (0: brak trafień) i trafność rozpoznawania
bmuCal = zwyciezcy(M, cal.X);
etykiety = zeros(1, nNeur);
for n = unique(bmuCal)
    etykiety(n) = mode(cal.y(bmuCal == n));
end
traf = zeros(1, numel(test));
for k = 1:numel(test)
    traf(k) = 100*mean(etykiety(zwyciezcy(M, test{k}.X)) == test{k}.y);
end

% Odległość Hamminga par liter a odległość ich neuronów zwycięskich na mapie
[i, j] = find(triu(true(26), 1));
dHamming = sum(abs(wzorce(:, i) - wzorce(:, j)), 1)';
dMapa = vecnorm(M.pos(bmuLiter(i), :) - M.pos(bmuLiter(j), :), 2, 2);
r = corrcoef(dHamming, dMapa);
r = r(1, 2);

fprintf("\n=== %s: mapa %dx%d (%s), ziarno %d, czas uczenia %.1f s ===\n", opis, cfg.map_size, cfg.topology, cfg.seed, czas);
wypiszMape(M, bmuLiter, S);
fprintf("QE = %.3f, TE = %.1f %%, litery rozdzielone: %d/26, neurony martwe: %d/%d, korelacja odległości: %.2f\n", ...
    qe, te, rozdzielone, martwe, nNeur, r);
fprintf("Trafność rozpoznawania:");
fprintf(" p = %g: %.1f %%,", [S.pTest; traf]);
fprintf("\nDopasowanie do wzorca (ten sam zbiór testowy):");
fprintf(" p = %g: %.1f %%,", [S.pTest; trafWzorca]);
fprintf("\n");

znacznik = regexprep(opis, "[^\w]+", "_");
tytul = sprintf("Mapa %dx%d (%s), %s", cfg.map_size, cfg.topology, opis);
wykresWag(M, bmuLiter, tytul, "cw3_wagi_" + znacznik + ".png", S);
wykresTrafienIU(M, kolejnosc(1, :), tytul, "cw3_trafienia_U_" + znacznik + ".png", S);
wykresRozrzutu(dHamming, dMapa, r, tytul, "cw3_rozrzut_" + znacznik + ".png", S);

plik = fullfile(S.folder, "wyniki_cw3.csv");
nowy = ~isfile(plik);
fid = fopen(plik, "a", "n", "UTF-8");
if nowy
    fprintf(fid, "wersja,opis,seed,wiersze,kolumny,topology,epochs,sigma0,cover_steps,lr0,lr_end,p_train,n_copies," + ...
        "n_ucz,czas_s,QE,TE_proc,rozdzielone,martwe");
    fprintf(fid, ",traf_p%.2f", S.pTest);
    fprintf(fid, ",korelacja");
    fprintf(fid, ",wzorzec_p%.2f", S.pTest);
    fprintf(fid, "\n");
end
fprintf(fid, "matlab,%s,%d,%d,%d,%s,%d,%g,%d,,,%g,%d,%d,%.2f,%.4f,%.2f,%d,%d", opis, cfg.seed, cfg.map_size, ...
    cfg.topology, cfg.epochs, cfg.init_neighbor, cfg.cover_steps, cfg.p_train, cfg.n_copies, size(Xucz, 2), czas, ...
    qe, te, rozdzielone, martwe);
fprintf(fid, ",%.2f", traf);
fprintf(fid, ",%.3f", r);
fprintf(fid, ",%.2f", trafWzorca);
fprintf(fid, "\n");
fclose(fid);
wiersz = [qe te rozdzielone martwe traf r];
end

function bmu = zwyciezcy(M, X)
% Numer neuronu zwycięskiego (o wagach najbliższych obrazowi) dla każdej kolumny X.
[~, bmu] = min(dist(M.W, X), [], 1);
end

function wypiszMape(M, bmuLiter, S)
% Neurony są numerowane kolumnami siatki: numer = wiersz + (kolumna - 1) * liczba wierszy.
fprintf("Litery wygrywające w neuronach (układ jak na mapie):\n");
wspolne = strings(1, 0);
for w = 1:M.rozmiar(1)
    fprintf(" ");
    for k = 1:M.rozmiar(2)
        litery = strjoin(S.letters(bmuLiter == w + (k - 1)*M.rozmiar(1)), "");
        fprintf(" [%4s]", litery);
        if strlength(litery) > 1
            wspolne(end + 1) = litery; %#ok<AGROW>
        end
    end
    fprintf("\n");
end
if isempty(wspolne)
    wspolne = "brak";
end
fprintf("Litery ze wspólnym neuronem: %s\n", strjoin(wspolne, ", "));
end

%% ------------------------------ wykresy -------------------------------
function zapiszWykres(fig, nazwa, S)
if ~isfolder(S.plots)
    mkdir(S.plots);
end
exportgraphics(fig, fullfile(S.plots, nazwa), Resolution=150);
end

function [x, y] = polozenia(M)
% Współrzędne rysunku: kolumny mapy poziomo, wiersze pionowo.
x = M.pos(:, 2);
y = M.pos(:, 1);
end

function wykresWag(M, bmuLiter, tytul, nazwa, S)
% Wagi wszystkich neuronów jako obrazy 5x7 ułożone zgodnie z siatką; pod spodem litery, które wygrywa neuron.
[x, y] = polozenia(M);
y = 1.45*y;                                       % odstęp w pionie na podpisy
fig = figure(Name="Wagi neuronów", Position=[100 100 90*(max(x) + 1.6) 90*(max(y) + 1.9)]);
hold on;
for n = 1:size(M.W, 1)
    litery = strjoin(S.letters(bmuLiter == n), "");
    image([x(n) - 0.29, x(n) + 0.29], [y(n) - 0.43, y(n) + 0.43], reshape(M.W(n, :), 5, 7)', CDataMapping="scaled");
    if strlength(litery) > 0
        rectangle(Position=[x(n) - 0.36, y(n) - 0.5, 0.72, 1.0], EdgeColor=[0.12 0.47 0.71], LineWidth=2);
    else
        rectangle(Position=[x(n) - 0.36, y(n) - 0.5, 0.72, 1.0], EdgeColor=[0.6 0.6 0.6], LineWidth=0.5);
    end
    text(x(n), y(n) + 0.56, litery, HorizontalAlignment="center", VerticalAlignment="top", FontWeight="bold");
end
hold off;
colormap(fig, flipud(gray));
clim([0 1]);
axis equal ij off;
xlim([min(x) - 0.6, max(x) + 0.6]);
ylim([min(y) - 0.7, max(y) + 1.0]);
title(tytul, Interpreter="none");
zapiszWykres(fig, nazwa, S);
end

function wykresTrafienIU(M, bmuUcz, tytul, nazwa, S)
% Mapa trafień (liczba obrazów uczących w neuronie) i macierz U (średnia odległość wag sąsiadów).
[x, y] = polozenia(M);
nNeur = size(M.W, 1);
trafienia = accumarray(bmuUcz', 1, [nNeur 1]);
sasiedzi = M.siatka == 1;
odlWag = dist(M.W, M.W');
u = sum(odlWag.*sasiedzi, 2)./sum(sasiedzi, 2);
fig = figure(Name="Trafienia i macierz U", Position=[100 100 2*55*(max(x) + 4) 55*(max(y) + 3.5)]);
uklad = tiledlayout(fig, 1, 2, TileSpacing="compact");
nexttile(uklad);
scatter(x, y, 700, trafienia, "filled", "o", MarkerEdgeColor=[0.4 0.4 0.4]);
text(x, y, string(trafienia), HorizontalAlignment="center", FontSize=8, Color=[0.85 0.33 0.1], FontWeight="bold");
axis equal ij off;
xlim([min(x) - 0.8, max(x) + 0.8]);
ylim([min(y) - 0.8, max(y) + 0.8]);
colormap(gca, flipud(gray));
colorbar;
title("Mapa trafień (liczba obrazów)");
nexttile(uklad);
scatter(x, y, 700, u, "filled", "o", MarkerEdgeColor=[0.4 0.4 0.4]);
axis equal ij off;
xlim([min(x) - 0.8, max(x) + 0.8]);
ylim([min(y) - 0.8, max(y) + 0.8]);
colormap(gca, flipud(gray));
colorbar;
title("Macierz U (odległość wag sąsiadów)");
title(uklad, tytul, Interpreter="none");
zapiszWykres(fig, nazwa, S);
end

function wykresRozrzutu(dHamming, dMapa, r, tytul, nazwa, S)
fig = figure(Name="Odległości liter");
scatter(dHamming, dMapa, 14, "filled", MarkerFaceAlpha=0.6);
grid on;
xlabel("odległość Hamminga między wzorcami liter");
ylabel("odległość neuronów zwycięskich na mapie");
title({tytul, sprintf("współczynnik korelacji r = %.2f", r)}, Interpreter="none");
zapiszWykres(fig, nazwa, S);
end

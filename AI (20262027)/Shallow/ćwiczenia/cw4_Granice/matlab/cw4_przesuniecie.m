function cw4_przesuniecie()
%CW4_PRZESUNIECIE Ćwiczenie 4, części A i B: przesunięcie obrazu i cechy ręczne - wersja MATLAB.
%   Litery 5x7 są umieszczane na większym polu z marginesem. Program uczy sieć MLP (patternnet)
%   na literach przesuniętych o wektory z train_shifts i sprawdza ją na literach przesuniętych
%   o 0, 1 i 2 piksele. Wejściem sieci są surowe piksele albo cechy ręczne (parametr features).
%   Wyniki są dopisywane do pliku wyniki_cw4.csv, a wykresy zapisywane w podkatalogu wykresy.
%
%   Uruchomienie: cw4_przesuniecie     (albo przycisk Run)

%% ============================== PARAMETRY ==============================
margin = 2;                  % szerokość marginesu wokół litery [piksele]; pole ma (7 + 2*margin) x (5 + 2*margin)
train_shifts = [0 0];        % przesunięcia [w pionie, w poziomie] w zbiorze uczącym (wiersze macierzy);
                             % liczba s oznacza wszystkie przesunięcia o co najwyżej s pikseli (1 -> 9, 2 -> 25)
features = "pixels";         % wejście sieci: "pixels", "proj", "pixels_c", "proj_c"
hidden = 25;                 % neurony w kolejnych warstwach ukrytych
p_train = 0.1;               % szum w danych uczących
n_copies = 20;               % liczba zaszumionych kopii każdej litery (dla każdego przesunięcia)
optimizer = "trainscg";      % algorytm uczenia (jak w ćwiczeniu 1)
lr = 10;                     % współczynnik uczenia (tylko traingd, traingdm, traingdx), jak w ćwiczeniu 1
epochs = 500;                % maksymalna liczba epok
patience = 20;               % cierpliwość wczesnego zatrzymania (max_fail); 0 = bez wczesnego zatrzymania
seeds = 1:5;                 % ziarna losowe; jedno ziarno = jedno uczenie

% Seria eksperymentów: nazwa badanego parametru i lista jego wartości.
% sweep_param = "" oznacza jedną konfigurację, złożoną z parametrów powyżej.
sweep_param = "";            % np. "features" albo "train_shifts"
sweep_values = {};           % np. {"pixels", "proj", "pixels_c", "proj_c"} albo {0, 1, 2}

% Ustawienia stałe dla wszystkich eksperymentów (nie zmieniaj ich między uruchomieniami)
S.testShifts = [0 1 2];      % przesunięcia testowe [piksele], wszystkie kierunki (także ukośne)
S.pTest = [0 0.1];           % poziomy szumu w zbiorach testowych
S.nTest = 100;               % liczba obrazów testowych każdej litery dla każdej pary (przesunięcie, szum)
S.nVal = 20;                 % liczba zaszumionych kopii każdej litery w zbiorze walidacyjnym
S.pVal = 0.10;               % szum zbioru walidacyjnego (ten sam we wszystkich konfiguracjach)
S.testSeed = 12345;          % ziarno zbiorów testowych: te same zbiory w każdym uruchomieniu
%% =======================================================================

S.margin = margin;
S.testShifts = S.testShifts(S.testShifts <= margin);
S.folder = fileparts(mfilename("fullpath"));
S.plots = fullfile(S.folder, "wykresy");
[litery, S.letters] = wczytajLitery(fullfile(S.folder, "..", "..", "dane", "litery5x7.csv"));
wzorcePola = naPolu(litery, 0, 0, margin);
nS = numel(S.testShifts);
nP = numel(S.pTest);

% Zbiory testowe i punkt odniesienia (dopasowanie do wyśrodkowanych wzorców)
rng(S.testSeed);
test = cell(nS, nP);
trafWzorca = zeros(nS, nP);
for i = 1:nS
    for j = 1:nP
        [test{i, j}.X, test{i, j}.y] = losowoPrzesuniete(litery, wektory(S.testShifts(i)), S.nTest, S.pTest(j), margin);
        trafWzorca(i, j) = 100*mean(dopasowanieDoWzorca(test{i, j}.X, wzorcePola) == test{i, j}.y);
    end
end
fprintf("Pole: %d x %d pikseli (%d wejść przy surowych pikselach)\n", size(wzorcePola, 1), size(wzorcePola, 2), ...
    size(wzorcePola, 1)*size(wzorcePola, 2));
odleglosciPoPrzesunieciu(litery, S);
identyczneRzuty(wzorcePola, S);

bazowa = struct(train_shifts=train_shifts, features=features, hidden=hidden, p_train=p_train, n_copies=n_copies, ...
    optimizer=optimizer, lr=lr, epochs=epochs, patience=patience);
if strlength(sweep_param) == 0
    opisy = "bazowa";
    konfiguracje = {bazowa};
else
    opisy = strings(1, numel(sweep_values));
    konfiguracje = cell(1, numel(sweep_values));
    for k = 1:numel(sweep_values)
        konfiguracje{k} = bazowa;
        konfiguracje{k}.(sweep_param) = sweep_values{k};
        opisy(k) = sweep_param + "=" + strjoin(string(sweep_values{k}(:)'), "_");
    end
end

nK = numel(konfiguracje);
srednia = zeros(nS, nP, nK);
odchylenie = zeros(nS, nP, nK);
for k = 1:nK
    cfg = konfiguracje{k};
    fprintf("\n=== Konfiguracja: %s (wejście: %s, przesunięć uczących: %d) ===\n", opisy(k), cfg.features, ...
        size(przesunieciaUczace(cfg.train_shifts), 1));
    traf = zeros(nS, nP, numel(seeds));
    for s = 1:numel(seeds)
        w = eksperyment(cfg, seeds(s), litery, test, S);
        traf(:, :, s) = w.traf;
        zapiszWyniki(opisy(k), cfg, seeds(s), w, trafWzorca, S);
        fprintf("  ziarno %d: przykładów uczących %d, wejść %d, parametrów %d, epoki %d, czas %.1f s\n", seeds(s), ...
            w.nUcz, w.nWejsc, w.nParam, w.epoki, w.czas);
        if s == 1
            pierwszy = w;
        end
    end
    srednia(:, :, k) = mean(traf, 3);
    odchylenie(:, :, k) = std(traf, 1, 3);
    fprintf("  %-14s", "przesunięcie");
    fprintf("%18s%18s", [("MLP, p=" + S.pTest); ("wzorzec, p=" + S.pTest)]);
    fprintf("\n");
    for i = 1:nS
        fprintf("  %-14d", S.testShifts(i));
        fprintf("%11.1f ±%4.1f%18.1f", [srednia(i, :, k); odchylenie(i, :, k); trafWzorca(i, :)]);
        fprintf("\n");
    end

    if strlength(sweep_param) == 0                % wykresy szczegółowe jednej konfiguracji
        if startsWith(cfg.features, "pixels")
            wykresWag(pierwszy.net, size(wzorcePola, [1 2]), "Wagi neuronów ukrytych (ziarno " + seeds(1) + ")", ...
                "cw4_wagi.png", S);
        end
        i = min(2, nS);                           % przesunięcie o 1 piksel (jeśli margines na to pozwala)
        wykresBledow(test{i, 1}, pierwszy.odp{i, 1}, sprintf("Błędnie rozpoznane litery: przesunięcie %d, " + ...
            "bez szumu (prawdziwa → rozpoznana)", S.testShifts(i)), "cw4_bledy.png", S);
    end
end

if strlength(sweep_param) == 0
    nazwa = "cw4_trafnosc.png";
else
    nazwa = "cw4_seria_" + sweep_param + "_trafnosc.png";
end
wykresTrafnosci("MLP: " + opisy, srednia, odchylenie, trafWzorca, nazwa, S);
fprintf("\nWyniki dopisano do %s; wykresy zapisano w %s\n", fullfile(S.folder, "wyniki_cw4.csv"), S.plots);
end

%% ------------------------------- dane ---------------------------------
function [litery, nazwy] = wczytajLitery(plik)
% Zwraca tablicę 7 x 5 x 26 z obrazami liter (0 - piksel biały, 1 - czarny) i nazwy liter.
tabela = readtable(plik);
X = table2array(tabela(:, 2:end))';               % 35 x 26, piksele czytane wierszami obrazu
litery = permute(reshape(X, 5, 7, []), [2 1 3]);
nazwy = string(tabela.litera)';
end

function v = wektory(s)
% Wszystkie przesunięcia [dy dx] o dokładnie s pikseli (największa ze składowych równa s).
[dx, dy] = meshgrid(-s:s, -s:s);
v = [dy(:) dx(:)];
v = v(max(abs(v), [], 2) == s, :);
end

function v = przesunieciaUczace(v)
% Rozwija parametr train_shifts: liczba s -> wszystkie przesunięcia o co najwyżej s pikseli.
if isscalar(v)
    lista = arrayfun(@wektory, (0:v)', UniformOutput=false);
    v = vertcat(lista{:});
end
end

function pole = naPolu(litery, dy, dx, margin)
% Umieszcza litery na polu z marginesem, przesunięte o (dy, dx) względem środka.
[h, w, n] = size(litery);
pole = zeros(h + 2*margin, w + 2*margin, n);
pole(margin + dy + (1:h), margin + dx + (1:w), :) = litery;
end

function X = zaszum(X, p)
% Odwraca każdy piksel pola niezależnie z prawdopodobieństwem p.
X = abs(X - (rand(size(X)) < p));
end

function [X, y] = losowoPrzesuniete(litery, wekt, n, p, margin)
% n obrazów każdej litery: losowy wektor z listy, potem szum p. Zwraca obrazy pola i numery liter.
y = repmat(1:size(litery, 3), 1, n);
wybor = randi(size(wekt, 1), 1, numel(y));
X = zeros(size(litery, 1) + 2*margin, size(litery, 2) + 2*margin, numel(y));
for k = 1:numel(y)
    X(:, :, k) = naPolu(litery(:, :, y(k)), wekt(wybor(k), 1), wekt(wybor(k), 2), margin);
end
X = zaszum(X, p);
end

%% ------------------------------- cechy --------------------------------
function X = wysrodkuj(X)
% Przesuwa każdy obraz tak, aby środek masy czarnych pikseli znalazł się w środku pola.
[h, w, n] = size(X);
for k = 1:n
    [wiersze, kolumny] = find(X(:, :, k));
    if ~isempty(wiersze)
        dy = floor((h + 1)/2 - mean(wiersze) + 0.5);       % zaokrąglenie do najbliższej liczby całkowitej
        dx = floor((w + 1)/2 - mean(kolumny) + 0.5);
        noweW = wiersze + dy;
        noweK = kolumny + dx;
        wPolu = noweW >= 1 & noweW <= h & noweK >= 1 & noweK <= w;     % piksele poza polem przepadają
        obraz = zeros(h, w);
        obraz(sub2ind([h w], noweW(wPolu), noweK(wPolu))) = 1;
        X(:, :, k) = obraz;
    end
end
end

function C = cechy(X, rodzaj)
% Zamienia obrazy pola (H x W x n) na wejście sieci: macierz o n kolumnach.
if endsWith(rodzaj, "_c")
    X = wysrodkuj(X);
end
n = size(X, 3);
if startsWith(rodzaj, "pixels")                   % surowe piksele pola, czytane wierszami
    C = reshape(permute(X, [2 1 3]), [], n);
elseif startsWith(rodzaj, "proj")                 % rzuty: liczba czarnych pikseli w wierszach i kolumnach
    C = [reshape(sum(X, 2), [], n); reshape(sum(X, 1), [], n)];
else
    error("Nieznany rodzaj wejścia: %s. Dozwolone: pixels, proj, pixels_c, proj_c.", rodzaj);
end
end

function y = dopasowanieDoWzorca(X, wzorcePola)
% Punkt odniesienia: najbliższy (w sensie Hamminga) wzorzec wyśrodkowany, na surowych pikselach.
A = cechy(X, "pixels");
B = cechy(wzorcePola, "pixels");
[~, y] = min(A'*(1 - B) + (1 - A')*B, [], 2);
y = y';
end

%% --------------------------- jedno uczenie ----------------------------
function w = eksperyment(cfg, seed, litery, test, S)
przes = przesunieciaUczace(cfg.train_shifts);

% Zbiór uczący: dla każdego przesunięcia wzorce i ich zaszumione kopie
rng(seed);
Xtr = cell(1, size(przes, 1));
for k = 1:size(przes, 1)
    pole = naPolu(litery, przes(k, 1), przes(k, 2), S.margin);
    Xtr{k} = cat(3, pole, zaszum(repmat(pole, 1, 1, cfg.n_copies), cfg.p_train));
end
Xtr = cat(3, Xtr{:});
ytr = repmat(1:26, 1, (1 + cfg.n_copies)*size(przes, 1));
% Zbiór walidacyjny: zaszumione litery z tymi samymi przesunięciami, inne ziarno
rng(seed + 1000);
[Xval, yval] = losowoPrzesuniete(litery, przes, S.nVal, S.pVal, S.margin);

Ctr = cechy(Xtr, cfg.features);
Cval = cechy(Xval, cfg.features);
cele = eye(26);

% Sieć MLP jak w ćwiczeniu 1: warstwy ukryte logsig, wyjście softmax, entropia krzyżowa
rng(seed);
net = patternnet(cfg.hidden, cfg.optimizer, "crossentropy");
net.inputs{1}.processFcns = {};
net.outputs{net.numLayers}.processFcns = {};
for k = 1:numel(cfg.hidden)
    net.layers{k}.transferFcn = "logsig";
end
net.trainParam.epochs = cfg.epochs;
net.trainParam.min_grad = 0;
net.trainParam.showWindow = false;
if isfield(net.trainParam, "lr")
    net.trainParam.lr = cfg.lr;
end
nTr = size(Ctr, 2);
net.divideFcn = "divideind";
net.divideParam.trainInd = 1:nTr;
net.divideParam.testInd = [];
if cfg.patience > 0
    net.divideParam.valInd = nTr + (1:size(Cval, 2));
    net.trainParam.max_fail = cfg.patience;
else
    net.divideParam.valInd = [];
end
tic;
[net, tr] = train(net, [Ctr Cval], [cele(:, ytr) cele(:, yval)]);
w.czas = toc;
w.epoki = tr.num_epochs;
w.nUcz = nTr;
w.nWejsc = size(Ctr, 1);
w.nParam = net.numWeightElements;
w.net = net;

w.traf = zeros(size(test));
w.odp = cell(size(test));
for k = 1:numel(test)
    [~, w.odp{k}] = max(net(cechy(test{k}.X, cfg.features)), [], 1);
    w.traf(k) = 100*mean(w.odp{k} == test{k}.y);
end
end

%% ------------------------------ wykresy -------------------------------
function zapiszWykres(fig, nazwa, S)
if ~isfolder(S.plots)
    mkdir(S.plots);
end
exportgraphics(fig, fullfile(S.plots, nazwa), Resolution=150);
end

function wykresTrafnosci(etykiety, srednia, odchylenie, trafWzorca, nazwa, S)
% Trafność w funkcji przesunięcia testowego; osobny wykres dla każdego poziomu szumu.
fig = figure(Name="Trafność", Position=[100 100 1100 420]);
uklad = tiledlayout(fig, 1, numel(S.pTest), TileSpacing="compact");
znaczniki = ["o" "s" "^" "d" "v" "<" ">"];
for j = 1:numel(S.pTest)
    nexttile(uklad);
    for k = 1:size(srednia, 3)
        errorbar(S.testShifts, srednia(:, j, k), odchylenie(:, j, k), "-" + znaczniki(mod(k - 1, 7) + 1), ...
            LineWidth=1.2, DisplayName=etykiety(k));
        hold on;
    end
    plot(S.testShifts, trafWzorca(:, j), "k--x", LineWidth=1.2, DisplayName="dopasowanie do wzorca");
    hold off;
    grid on;
    ylim([0 102]);
    xticks(S.testShifts);
    xlabel("przesunięcie testowe [piksele]");
    ylabel("trafność [%]");
    title("szum p = " + S.pTest(j));
end
legend(Location="eastoutside", Interpreter="none");
title(uklad, "Trafność w funkcji przesunięcia testowego (średnia ± odch. std.)");
zapiszWykres(fig, nazwa, S);
end

function wykresWag(net, ksztalt, tytul, nazwa, S)
% Wagi pierwszych neuronów ukrytych jako obrazy pola (czerwone dodatnie, niebieskie ujemne).
wagi = net.IW{1, 1};
ile = min(6, size(wagi, 1));
fig = figure(Name="Wagi neuronów ukrytych", Position=[100 100 160*ile 280]);
uklad = tiledlayout(fig, 1, ile, TileSpacing="compact");
for k = 1:ile
    nexttile(uklad);
    zakres = max(abs(wagi(k, :)));
    imagesc(reshape(wagi(k, :), ksztalt(2), ksztalt(1))', [-zakres zakres]);
    axis image off;
    title("neuron " + k);
end
t = linspace(0, 1, 128)';
colormap(fig, [t t ones(128, 1); ones(128, 1) flipud(t) flipud(t)]);
title(uklad, tytul);
zapiszWykres(fig, nazwa, S);
end

function wykresBledow(zbior, odp, tytul, nazwa, S)
% Przykłady błędnie rozpoznanych liter (po jednym dla różnych liter): obraz pola, litera prawdziwa i rozpoznana.
wszystkie = find(odp ~= zbior.y);
if isempty(wszystkie)
    return
end
[~, pierwsze] = unique(zbior.y(wszystkie));       % pierwszy błąd każdej litery
bledne = wszystkie(pierwsze);
bledne = bledne(1:min(8, numel(bledne)));
fig = figure(Name="Błędne rozpoznania", Position=[100 100 150*8 260]);
uklad = tiledlayout(fig, 1, 8, TileSpacing="compact");
for i = bledne
    nexttile(uklad);
    imagesc(zbior.X(:, :, i), [0 1]);
    axis image;
    set(gca, XTick=[], YTick=[]);
    title(S.letters(zbior.y(i)) + " → " + S.letters(odp(i)));
end
colormap(fig, flipud(gray));
title(uklad, tytul);
zapiszWykres(fig, nazwa, S);
end

%% ------------------------------ analizy -------------------------------
function odleglosciPoPrzesunieciu(litery, S)
% Średnia odległość Hamminga przesuniętej litery od własnego wzorca i od najbliższego wzorca innej litery.
B = cechy(naPolu(litery, 0, 0, S.margin), "pixels");
fprintf("\nOdległości Hamminga liter przesuniętych (bez szumu) od wzorców wyśrodkowanych:\n");
for s = S.testShifts(S.testShifts > 0)
    v = wektory(s);
    wlasny = zeros(1, size(v, 1));
    inny = zeros(1, size(v, 1));
    for k = 1:size(v, 1)
        A = cechy(naPolu(litery, v(k, 1), v(k, 2), S.margin), "pixels");
        d = A'*(1 - B) + (1 - A')*B;
        wlasny(k) = mean(diag(d));
        inny(k) = mean(min(d + 1e9*eye(26), [], 2));
    end
    fprintf("  przesunięcie o %d: od własnego wzorca średnio %.1f piksela, od najbliższego wzorca innej litery %.1f\n", ...
        s, mean(wlasny), mean(inny));
end
% Te same wielkości liczone tak jak na slajdzie wykładu: 4 kierunki (bez ukośnych) i litery wyśrodkowane
if S.margin >= 1
    v = [-1 0; 1 0; 0 -1; 0 1];
    wlasny4 = zeros(1, 4);
    for k = 1:4
        A = cechy(naPolu(litery, v(k, 1), v(k, 2), S.margin), "pixels");
        wlasny4(k) = mean(sum(abs(A - B), 1));
    end
    fprintf("  przesunięcie o 1 tylko w pionie lub w poziomie (4 kierunki, jak na slajdzie): " + ...
        "od własnego wzorca średnio %.1f piksela\n", mean(wlasny4));
end
d0 = B'*(1 - B) + (1 - B')*B;
fprintf("  bez przesunięcia: od najbardziej podobnej innej litery średnio %.1f piksela\n", mean(min(d0 + 1e9*eye(26), [], 2)));
end

function identyczneRzuty(wzorcePola, S)
rzuty = cechy(wzorcePola, "proj");
pary = strings(1, 0);
for i = 1:26
    for j = i + 1:26
        if isequal(rzuty(:, i), rzuty(:, j))
            pary(end + 1) = S.letters(i) + "-" + S.letters(j); %#ok<AGROW>
        end
    end
end
if isempty(pary)
    pary = "brak";
end
fprintf("Pary liter o identycznych rzutach: %s\n", strjoin(pary, ", "));
end

function zapiszWyniki(opis, cfg, seed, w, trafWzorca, S)
plik = fullfile(S.folder, "wyniki_cw4.csv");
nowy = ~isfile(plik);
fid = fopen(plik, "a", "n", "UTF-8");
[P, Sh] = meshgrid(S.pTest, S.testShifts);        % kolejność kolumn: jak elementy macierzy trafności
if nowy
    fprintf(fid, "wersja,opis,seed,margin,train_shifts,features,hidden,p_train,n_copies,optimizer,lr,epochs,batch," + ...
        "patience,n_wejsc,n_param,n_ucz,epoki,czas_s");
    fprintf(fid, ",traf_s%d_p%.2f", [Sh(:)'; P(:)']);
    fprintf(fid, ",wzorzec_s%d_p%.2f", [Sh(:)'; P(:)']);
    fprintf(fid, "\n");
end
fprintf(fid, "matlab,%s,%d,%d,%d,%s,%s,%g,%d,%s,%g,%d,caly_zbior,%d,%d,%d,%d,%d,%.2f", opis, seed, S.margin, ...
    size(przesunieciaUczace(cfg.train_shifts), 1), cfg.features, strjoin(string(cfg.hidden), "-"), cfg.p_train, ...
    cfg.n_copies, cfg.optimizer, cfg.lr, cfg.epochs, cfg.patience, w.nWejsc, w.nParam, w.nUcz, w.epoki, w.czas);
fprintf(fid, ",%.2f", w.traf(:));
fprintf(fid, ",%.2f", trafWzorca(:));
fprintf(fid, "\n");
fclose(fid);
end

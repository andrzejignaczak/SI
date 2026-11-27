function cw2_hopfield()
%CW2_HOPFIELD Ćwiczenie 2: sieć Hopfielda jako pamięć skojarzeniowa - wersja MATLAB.
%   Sieć jest tworzona funkcją newhop (Deep Learning Toolbox). Program bada odtwarzanie
%   zaszumionych liter (mode = "noise"), pojemność pamięci ("capacity"), wpływ podobieństwa
%   liter ("similarity") i fałszywe atraktory ("attractors"). Wyniki są dopisywane do pliku
%   wyniki_cw2.csv, a wykresy zapisywane w podkatalogu wykresy (obok tego pliku).
%
%   Uruchomienie: cw2_hopfield     (albo przycisk Run)

%% ============================== PARAMETRY ==============================
letters = "ACHY";                    % zapamiętane litery
p_list = 0:0.05:0.50;                % poziomy szumu w teście odtwarzania
n_trials = 100;                      % liczba prób na literę i poziom szumu
max_steps = 1000;                    % maksymalna liczba kroków symulacji (koniec wcześniej, gdy stany są ustalone)
mode = "noise";                      % tryb: "noise", "capacity", "similarity", "attractors"
K_list = 2:12;                       % tryb capacity: liczby zapamiętywanych liter
n_sets = 20;                         % tryb capacity: liczba losowych zestawów dla każdego K
p_cap = 0.1;                         % tryb capacity: poziom szumu
similarity_sets = ["BEFPR" "ILOTX"]; % tryb similarity: porównywane zestawy liter
similarity_names = ["podobne" "różne"];
n_random = 1000;                     % tryb attractors: liczba losowych stanów początkowych
seed = 1;                            % ziarno losowe

S.pDemo = 0.20;                      % szum w pokazie odtwarzania jednej litery i w tabeli liter
S.porcja = 50;                       % symulacja porcjami po tyle kroków; po każdej porcji sprawdzane jest ustalenie stanów
%% =======================================================================

S.nTrials = n_trials;
S.maxSteps = max_steps;
S.seed = seed;
S.folder = fileparts(mfilename("fullpath"));
S.plots = fullfile(S.folder, "wykresy");
S.kategorie = ["poprawny wzorzec" "inny wzorzec" "negatyw wzorca" "fałszywy atraktor" "brak ustalenia"];
[wzorce, S.letters] = wczytajLitery(fullfile(S.folder, "..", "..", "dane", "litery5x7.csv"));
rng(seed);

switch mode
    case "noise"
        trybNoise(wzorce, letters, p_list, S);
    case "capacity"
        trybCapacity(wzorce, K_list, n_sets, p_cap, S);
    case "similarity"
        trybSimilarity(wzorce, similarity_sets, similarity_names, p_list, S);
    case "attractors"
        trybAttractors(wzorce, letters, n_random, S);
    otherwise
        error("Nieznany tryb: %s. Dozwolone: noise, capacity, similarity, attractors.", mode);
end
fprintf("\nWyniki dopisano do %s; wykresy zapisano w %s\n", fullfile(S.folder, "wyniki_cw2.csv"), S.plots);
end

%% ------------------------------- dane ---------------------------------
function [X, litery] = wczytajLitery(plik)
% Macierz 35x26 w kodowaniu bipolarnym (-1 piksel biały, +1 czarny); kolumna = litera.
tabela = readtable(plik);
X = 2*table2array(tabela(:, 2:end))' - 1;
litery = string(tabela.litera)';
end

function Xn = zaszum(X, p)
% Odwraca każdy piksel (zmienia jego znak) niezależnie z prawdopodobieństwem p.
Xn = X;
odwroc = rand(size(X)) < p;
Xn(odwroc) = -Xn(odwroc);
end

function d = hamming(A, B)
% Odległości Hamminga między kolumnami A i kolumnami B (obrazy w kodowaniu +-1).
d = (size(A, 1) - A'*B)/2;
end

function zestaw = zestawLiter(wzorce, nazwy, S)
[~, numery] = ismember(char(nazwy), char(strjoin(S.letters, "")));
zestaw = wzorce(:, numery);
end

%% ------------------------------- sieć ---------------------------------
function w = symuluj(net, X0, S, pokaz)
% Symuluje sieć dla Q stanów początkowych (kolumny X0) przez co najwyżej S.maxSteps kroków,
% porcjami po S.porcja kroków. Stan jest ustalony, gdy przestał się zmieniać (dwa kolejne stany są
% identyczne) - wtedy nie zmieni się już nigdy, więc symulacja kończy się wcześniej, gdy ustalone są
% wszystkie stany. Pamiętane są tylko stany bieżącej porcji, a nie cała historia.
% Zwraca strukturę: stan - stany końcowe (35 x Q), ustalony - czy stan jest ustalony, kroki - numer
% kroku, w którym obraz zmienił się po raz ostatni, wykonane - liczba wykonanych kroków,
% pokazKroki i pokazStany - stany w krokach z listy pokaz (do wykresu przebiegu).
arguments
    net
    X0
    S
    pokaz = []
end
Q = size(X0, 2);
w.stan = X0;
w.ustalony = false(1, Q);
w.kroki = zeros(1, Q);
w.wykonane = 0;
w.pokazKroki = pokaz(pokaz == 0);
w.pokazStany = repmat(X0, 1, 1, numel(w.pokazKroki));
while w.wykonane < S.maxSteps && ~all(w.ustalony)
    n = min(S.porcja, S.maxSteps - w.wykonane);
    Y = net({Q n}, {}, {w.stan});                 % komórki 1 x n, każda o rozmiarze 35 x Q
    H = cat(3, w.stan, Y{:});                     % stany w tej porcji: 35 x Q x (n + 1)
    obrazy = obraz(H);
    zmiana = reshape(any(obrazy(:, :, 2:end) ~= obrazy(:, :, 1:end-1), 1), Q, n);
    [~, odKonca] = max(fliplr(zmiana), [], 2);
    byla = any(zmiana, 2)';                       % obraz zmienił się w tej porcji
    ostatnia = w.wykonane + n + 1 - odKonca';     % numer kroku ostatniej zmiany obrazu
    w.kroki(byla) = ostatnia(byla);
    wPorcji = pokaz(pokaz > w.wykonane & pokaz <= w.wykonane + n);
    w.pokazKroki = [w.pokazKroki wPorcji];
    w.pokazStany = cat(3, w.pokazStany, H(:, :, wPorcji - w.wykonane + 1));
    w.ustalony = all(H(:, :, end) == H(:, :, end-1), 1);       % w ostatnim kroku nie zmienił się żaden neuron
    w.stan = H(:, :, end);
    w.wykonane = w.wykonane + n;
end
end

function o = obraz(stan)
% Zamienia stan sieci na obraz +-1 funkcją znaku.
o = sign(stan);
o(o == 0) = 1;
end

function [kat, koncowy] = analizuj(w, zestaw, cel)
% Klasyfikuje stany końcowe symulacji (wynik funkcji symuluj). zestaw: zapamiętane wzorce (35 x K);
% cel: numery wzorców, od których zaczęto (0, gdy stan początkowy był losowy).
% Zwraca kategorię (1-5, jak w S.kategorie) i obraz końcowy.
koncowy = obraz(w.stan);
[N, Q] = size(koncowy);
doWzorca = hamming(koncowy, zestaw);              % Q x K
doNegatywu = N - doWzorca;
kat = 4*ones(1, Q);                               % domyślnie: fałszywy atraktor
kat(any(doNegatywu == 0, 2)) = 3;
kat(any(doWzorca == 0, 2)) = 2;
zCelem = find(cel > 0);
trafione = doWzorca(sub2ind(size(doWzorca), zCelem, cel(zCelem))) == 0;
kat(zCelem(trafione)) = 1;
kat(~w.ustalony) = 5;                             % oscylacja albo bardzo wolna zbieżność
end

function k = srednieKroki(w)
% Średni numer kroku ostatniej zmiany obrazu, liczony dla stanów ustalonych (NaN, gdy ich nie ma).
k = mean(w.kroki(w.ustalony));
end

%% ----------------------- badanie jednego zestawu ----------------------
function [net, w] = testSzumu(zestaw, poziomy, S)
% Dla każdego poziomu szumu: nTrials zaszumionych kopii każdej litery -> sieć -> statystyki.
net = newhop(zestaw);                             % projekt sieci: wagi i progi wyznaczone ze wzorców
K = size(zestaw, 2);
cel = repmat(1:K, 1, S.nTrials);
w = struct(p=num2cell(poziomy), poprawne=0, dopasowanie=0, bledne=0, kroki=0, kategorie=zeros(1, 5), ...
    litery=zeros(1, K), kat=[], koncowy=[], cel=cel);
for k = 1:numel(poziomy)
    start = zaszum(zestaw(:, cel), poziomy(k));
    wynik = symuluj(net, start, S);
    [kat, koncowy] = analizuj(wynik, zestaw, cel);
    [~, najblizszy] = min(hamming(start, zestaw), [], 2);          % punkt odniesienia
    w(k).poprawne = 100*mean(kat == 1);
    w(k).dopasowanie = 100*mean(najblizszy' == cel);
    w(k).bledne = mean(sum(koncowy ~= zestaw(:, cel), 1));
    w(k).kroki = srednieKroki(wynik);
    w(k).kategorie = 100*mean(kat' == 1:5, 1);
    for j = 1:K
        w(k).litery(j) = 100*mean(kat(cel == j) == 1);
    end
    w(k).kat = kat;
    w(k).koncowy = koncowy;
end
end

function stab = stabilnosc(net, zestaw, S)
% Które zapamiętane litery są stanami stabilnymi sieci.
K = size(zestaw, 2);
kat = analizuj(symuluj(net, zestaw, S), zestaw, 1:K);
stab = kat == 1;
end

function [najmniejsza, srednia] = opisZestawu(zestaw, nazwy)
d = hamming(zestaw, zestaw);
znaki = char(nazwy);
fprintf("\nOdległości Hamminga między zapamiętanymi literami (%s):\n   ", nazwy);
fprintf(" %2c", znaki);
fprintf("\n");
for k = 1:numel(znaki)
    fprintf("  %s", znaki(k));
    fprintf(" %2d", d(k, :));
    fprintf("\n");
end
poza = d(~eye(numel(znaki)));
najmniejsza = min(poza);
srednia = mean(poza);
fprintf("najmniejsza odległość: %d, średnia: %.1f\n", najmniejsza, srednia);
end

function wypiszStabilnosc(stab, nazwy)
znaki = char(nazwy);
opis = strings(1, numel(znaki));
for k = 1:numel(znaki)
    if stab(k)
        opis(k) = znaki(k) + ": tak";
    else
        opis(k) = znaki(k) + ": NIE";
    end
end
fprintf("Litery stabilne: %s\n", strjoin(opis, ", "));
end

function wypiszTabele(w, S)
fprintf("\n%5s%10s%13s%14s%7s  ", "p", "sieć [%]", "wzorzec [%]", "błędne piks.", "kroki");
fprintf("%19s", S.kategorie);
fprintf("\n");
for k = 1:numel(w)
    fprintf("%5.2f%10.1f%13.1f%14.2f%7.1f  ", w(k).p, w(k).poprawne, w(k).dopasowanie, w(k).bledne, w(k).kroki);
    fprintf("%19.1f", w(k).kategorie);
    fprintf("\n");
end
end

%% ------------------------------ wykresy -------------------------------
function zapiszWykres(fig, nazwa, S)
if ~isfolder(S.plots)
    mkdir(S.plots);
end
exportgraphics(fig, fullfile(S.plots, nazwa), Resolution=150);
end

function rysujObraz(stan, tytul)
imagesc(reshape(stan, 5, 7)', [-1 1]);
axis image;
set(gca, XTick=[], YTick=[]);
title(tytul, FontSize=8, FontWeight="normal");
end

function wykresPrzebiegu(net, zestaw, nazwy, S)
% Odtwarzanie pierwszej litery zestawu z szumem pDemo: stany sieci w wybranych krokach i stan końcowy.
znaki = char(nazwy);
w = symuluj(net, zaszum(zestaw(:, 1), S.pDemo), S, [0 1 2 3 4 6 8 10 15 20]);
kroki = w.pokazKroki;
stany = squeeze(w.pokazStany);                    % 35 x liczba zapamiętanych kroków
if kroki(end) < w.wykonane                        % na końcu stan końcowy
    kroki = [kroki w.wykonane];
    stany = [stany w.stan];
end
bledy = sum(obraz(stany) ~= zestaw(:, 1), 1);
fig = figure(Name="Przebieg odtwarzania", Position=[100 100 130*numel(kroki) 260]);
uklad = tiledlayout(fig, 1, numel(kroki), TileSpacing="compact");
for k = 1:numel(kroki)
    nexttile(uklad);
    rysujObraz(stany(:, k), sprintf("krok %d\nbłędne: %d", kroki(k), bledy(k)));
end
colormap(fig, flipud(gray));
title(uklad, sprintf("Odtwarzanie litery %s przy p = %.2f (odcień szarości = stan neuronu)", znaki(1), S.pDemo), ...
    FontSize=10);
zapiszWykres(fig, "cw2_przebieg.png", S);
fprintf("\nPrzebieg odtwarzania litery %s przy p = %.2f: błędne piksele w krokach", znaki(1), S.pDemo);
fprintf(" %d: %d,", [kroki; bledy]);
if w.ustalony
    fprintf("\nSymulacja zakończona po %d krokach: stan ustalony, ostatnia zmiana obrazu w kroku %d\n", w.wykonane, w.kroki);
else
    fprintf("\nSymulacja zakończona po %d krokach: brak ustalenia\n", w.wykonane);
end
end

function wykresOdtwarzania(etykiety, serie, tytul, nazwa, S)
% Sieć linią ciągłą, dopasowanie do wzorca przerywaną.
fig = figure(Name=tytul);
kolory = lines(numel(serie));
znaczniki = ["o" "s" "^" "d" "v"];
for k = 1:numel(serie)
    w = serie{k};
    plot([w.p], [w.poprawne], "-" + znaczniki(k), Color=kolory(k, :), LineWidth=1.2, ...
        DisplayName=etykiety(k) + ": sieć Hopfielda");
    hold on;
    plot([w.p], [w.dopasowanie], "--x", Color=kolory(k, :), LineWidth=1.2, ...
        DisplayName=etykiety(k) + ": dopasowanie do wzorca");
end
hold off;
grid on;
ylim([0 102]);
xlabel("poziom szumu p");
ylabel("litery odtworzone poprawnie [%]");
title(tytul);
legend(Location="southwest");
zapiszWykres(fig, nazwa, S);
end

function wykresKategorii(w, S)
fig = figure(Name="Kategorie stanów końcowych");
bar([w.p], vertcat(w.kategorie), "stacked");
ylim([0 100]);
xlabel("poziom szumu p");
ylabel("udział stanów końcowych [%]");
title("Kategorie stanów końcowych");
legend(S.kategorie, Location="eastoutside");
zapiszWykres(fig, "cw2_kategorie.png", S);
end

%% ------------------------------ wyniki --------------------------------
function fid = otworzCsv(S)
plik = fullfile(S.folder, "wyniki_cw2.csv");
nowy = ~isfile(plik);
fid = fopen(plik, "a", "n", "UTF-8");
if nowy
    fprintf(fid, "wersja,mode,rule,seed,zestaw,wielkosc,p,poprawne,dopasowanie,bledne_piksele,kroki,stabilne,min_hamming");
    fprintf(fid, ",kat_%s", strrep(S.kategorie, " ", "_"));
    fprintf(fid, "\n");
end
end

function zapiszTest(tryb, nazwy, w, stabilne, najmniejsza, S)
fid = otworzCsv(S);
for k = 1:numel(w)
    fprintf(fid, "matlab,%s,newhop,%d,%s,%d,%g,%.2f,%.2f,%.3f,%.2f,%.1f,%d", tryb, S.seed, nazwy, strlength(nazwy), ...
        w(k).p, w(k).poprawne, w(k).dopasowanie, w(k).bledne, w(k).kroki, stabilne, najmniejsza);
    fprintf(fid, ",%.2f", w(k).kategorie);
    fprintf(fid, "\n");
end
fclose(fid);
end

%% ------------------------------- tryby --------------------------------
function trybNoise(wzorce, letters, p_list, S)
zestaw = zestawLiter(wzorce, letters, S);
najmniejsza = opisZestawu(zestaw, letters);
[net, w] = testSzumu(zestaw, p_list, S);
stab = stabilnosc(net, zestaw, S);
wypiszStabilnosc(stab, letters);
wypiszTabele(w, S);
wykresPrzebiegu(net, zestaw, letters, S);
wykresOdtwarzania(letters, {w}, "Odtwarzanie liter " + letters + " (newhop)", "cw2_odtwarzanie.png", S);
wykresKategorii(w, S);
zapiszTest("noise", letters, w, 100*mean(stab), najmniejsza, S);
end

function trybCapacity(wzorce, K_list, n_sets, p_cap, S)
fprintf("\nPojemność: %d losowych zestawów dla każdego K, szum p = %g, sieć newhop\n", n_sets, p_cap);
fprintf("%3s%14s%16s%13s%25s\n", "K", "stabilne [%]", "odtworzone [%]", "wzorzec [%]", "śr. min. odl. Hamminga");
wyniki = zeros(numel(K_list), 4);
for i = 1:numel(K_list)
    K = K_list(i);
    zbior = zeros(n_sets, 4);
    for j = 1:n_sets
        zestaw = wzorce(:, sort(randperm(26, K)));
        [net, w] = testSzumu(zestaw, p_cap, S);
        d = hamming(zestaw, zestaw);
        zbior(j, :) = [100*mean(stabilnosc(net, zestaw, S)) w.poprawne w.dopasowanie min(d(~eye(K)))];
    end
    wyniki(i, :) = mean(zbior, 1);
    fprintf("%3d%14.1f%16.1f%13.1f%25.2f\n", K, wyniki(i, :));
end
fig = figure(Name="Pojemność pamięci");
plot(K_list, wyniki(:, 1), "-s", LineWidth=1.2, DisplayName="litery stabilne");
hold on;
plot(K_list, wyniki(:, 2), "-o", LineWidth=1.2, DisplayName=sprintf("litery odtworzone z szumu p = %g", p_cap));
plot(K_list, wyniki(:, 3), "k--x", LineWidth=1.2, DisplayName="dopasowanie do wzorca");
xline(0.15*size(wzorce, 1), ":", Color=[0.4 0.4 0.4], LineWidth=1.2, DisplayName="0,15 N (reguła Hebba, wzorce losowe)");
hold off;
grid on;
ylim([0 102]);
xlabel("liczba zapamiętanych liter K");
ylabel("[%]");
title("Pojemność pamięci (newhop)");
legend(Location="southwest");
zapiszWykres(fig, "cw2_pojemnosc_newhop.png", S);
fid = otworzCsv(S);
for i = 1:numel(K_list)
    fprintf(fid, "matlab,capacity,newhop,%d,losowe x%d,%d,%g,%.2f,%.2f,,,%.2f,%.2f,,,,,\n", S.seed, n_sets, K_list(i), ...
        p_cap, wyniki(i, 2), wyniki(i, 3), wyniki(i, 1), wyniki(i, 4));
end
fclose(fid);
end

function trybSimilarity(wzorce, similarity_sets, similarity_names, p_list, S)
serie = cell(1, numel(similarity_sets));
etykiety = strings(1, numel(similarity_sets));
[~, kDemo] = min(abs(p_list - S.pDemo));          % szczegóły dla p najbliższego pDemo
for i = 1:numel(similarity_sets)
    nazwy = similarity_sets(i);
    znaki = char(nazwy);
    zestaw = zestawLiter(wzorce, nazwy, S);
    fprintf("\n=== Zestaw „%s”: %s ===\n", similarity_names(i), nazwy);
    najmniejsza = opisZestawu(zestaw, nazwy);
    [net, w] = testSzumu(zestaw, p_list, S);
    stab = stabilnosc(net, zestaw, S);
    wypiszStabilnosc(stab, nazwy);
    wypiszTabele(w, S);
    r = w(kDemo);
    fprintf("\nOdtwarzanie poszczególnych liter przy p = %.2f i najczęstszy błędny stan końcowy:\n", r.p);
    for k = 1:numel(znaki)
        bledne = (r.cel == k) & (r.kat ~= 1);
        opis = "brak błędów";
        if any(bledne)
            [~, najblizsza] = min(hamming(r.koncowy(:, bledne), zestaw), [], 2);
            stany = S.kategorie(r.kat(bledne));
            inna = r.kat(bledne) == 2;
            stany(inna) = "litera " + string(znaki(najblizsza(inna))');
            [rodzaje, ~, numer] = unique(stany);
            liczby = accumarray(numer(:), 1);
            [ile, ktory] = max(liczby);
            opis = sprintf("%s (%.0f %% błędów)", rodzaje(ktory), 100*ile/numel(stany));
        end
        fprintf("  %s: poprawnie %5.1f %%, najczęstszy błąd: %s\n", znaki(k), r.litery(k), opis);
    end
    serie{i} = w;
    etykiety(i) = similarity_names(i) + " (" + nazwy + ")";
    zapiszTest("similarity", nazwy, w, 100*mean(stab), najmniejsza, S);
end
wykresOdtwarzania(etykiety, serie, "Litery podobne i różne (newhop)", "cw2_podobienstwo.png", S);
end

function trybAttractors(wzorce, letters, n_random, S)
zestaw = zestawLiter(wzorce, letters, S);
znaki = char(letters);
opisZestawu(zestaw, letters);
net = newhop(zestaw);
start = 2*(rand(size(wzorce, 1), n_random) < 0.5) - 1;        % losowe obrazy +-1
[kat, koncowy] = analizuj(symuluj(net, start, S), zestaw, zeros(1, n_random));
ustalone = kat ~= 5;
[stany, pierwszy, numer] = unique(koncowy(:, ustalone)', "rows");
liczba = accumarray(numer, 1);
katUstalonych = kat(ustalone);
katStanu = katUstalonych(pierwszy);
fprintf("\n%d losowych stanów początkowych, zestaw %s, sieć newhop\n", n_random, letters);
nazwyKat = ["" "zapamiętana litera" "negatyw wzorca" "fałszywy atraktor"];
fid = otworzCsv(S);
for k = 2:4
    fprintf("  %-20s różnych stanów: %4d, udział prób: %5.1f %%\n", nazwyKat(k), sum(katStanu == k), 100*mean(kat == k));
    fprintf(fid, "matlab,attractors,newhop,%d,%s,%d,,,,,,,,%s: %d stanów; %.1f %% prób,,,,\n", S.seed, letters, ...
        strlength(letters), nazwyKat(k), sum(katStanu == k), 100*mean(kat == k));
end
fclose(fid);
fprintf("  %-20s udział prób: %5.1f %%\n", "brak ustalenia", 100*mean(kat == 5));

[~, kolejnosc] = sort(liczba, "descend");
kolejnosc = kolejnosc(1:min(12, numel(kolejnosc)));
fig = figure(Name="Stany końcowe", Position=[100 100 950 540]);
uklad = tiledlayout(fig, 2, 6, TileSpacing="compact");
for i = kolejnosc'
    nexttile(uklad);
    stan = stany(i, :)';
    [odl, najblizsza] = min(hamming(stan, zestaw));
    switch katStanu(i)
        case 2
            opis = sprintf("litera %s", znaki(najblizsza));
        case 3
            [~, negatyw] = max(hamming(stan, zestaw));
            opis = sprintf("negatyw %s", znaki(negatyw));
        otherwise                                 % w nawiasie odległość Hamminga do najbliższej litery
            opis = sprintf("fałszywy atraktor\nnajbliżej %s (%d)", znaki(najblizsza), odl);
    end
    rysujObraz(stan, sprintf("%s\n%d razy", opis, liczba(i)));
end
colormap(fig, flipud(gray));
title(uklad, "Najczęstsze stany końcowe dla losowych stanów początkowych (zestaw " + letters + ")", FontSize=10);
zapiszWykres(fig, "cw2_atraktory_" + letters + ".png", S);
end

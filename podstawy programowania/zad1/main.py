from zbiornik import Zbiornik
a = Zbiornik("A", 100, 20)
b = Zbiornik("B", 60)
print(a.informacje())
print(b.informacje())

print (a.napelnij(50))
print(b.napelnij(45))
print (a.napelnij(50))
print (b.oproznij(15))
print (a.oproznij(130))
print (a.oproznij(10))
print(b.napelnij(50))
print (a.napelnij(25))
print (b.oproznij(60))
print (a.napelnij(0))

print(a is b)
print (a.historia is b.historia)

print(a.informacje())
print(b.informacje())
print(a.wypelnienie(), b.wypelnienie())
print(a.suma_napelniania(), b.suma_napelniania())
print(len(a.historia), len(b.historia))

a.pokaz_historie()
b.pokaz_historie()

stan_przed = a.aktualnaObjetosc
historia_przed = a.historia.copy()

try:
    a.napelnij(-5)
except ValueError as e:
    print("Blad:", e)

print(a.aktualnaObjetosc == stan_przed)
print(a.historia == historia_przed)


class Zbiornik:
    def __init__(self,nazwa, Vmax, aktualnaObjetosc=0):
        if Vmax <=0:
            raise ValueError("Pojemnosc musi byc dodatnia.")
        if aktualnaObjetosc <0 or aktualnaObjetosc > Vmax:
            raise ValueError("Objetosc poza zakresem zbiornika.")
        self.nazwa = nazwa
        self.Vmax = Vmax
        self.aktualnaObjetosc = aktualnaObjetosc
        self.historia = [("start", aktualnaObjetosc, aktualnaObjetosc)]
        
    def napelnij(self, ilosc):
        if ilosc <0:
            raise ValueError("Ilosc musi byc dodatnia.")
        wolne = self.Vmax - self.aktualnaObjetosc
        przyjeto = min(ilosc, wolne)
        self.aktualnaObjetosc += przyjeto
        self.historia.append(("napelnij", przyjeto, self.aktualnaObjetosc))
        print(f"Napelniono {przyjeto:g} l, aktualna objetosc: {self.aktualnaObjetosc:g} l")
        return przyjeto
    
    def oproznij(self, ilosc):
        if ilosc <0:
            raise ValueError("Ilosc musi byc dodatnia.")
        pobrano = min(ilosc, self.aktualnaObjetosc)
        self.aktualnaObjetosc -= pobrano
        self.historia.append(("opróżnij", pobrano, self.aktualnaObjetosc))
        print(f"Oprozniono {pobrano:g} l, aktualna objetosc: {self.aktualnaObjetosc:g} l")
        return pobrano
    
    def wypelnienie(self):
        return 100*self.aktualnaObjetosc/self.Vmax
    def informacje(self):
        return (
        f"{self.nazwa}: {self.aktualnaObjetosc:g}/"
        f"{self.Vmax:g} l "
        f"wypelnienie {self.wypelnienie():.1f}%"    
        )
    def pokaz_historie(self):
        for numer, wpis in enumerate(self.historia):
            operacja, ilosc, stan = wpis
            print(f"{numer}: {operacja}; ilosc ={ilosc:g} l ", 
                  f"V={stan:g} l "
                  )
    def suma_napelniania(self):
        suma = 0
        for operacja, ilosc, stan in self.historia:
            if operacja =="napelnij":
                suma += ilosc
        return suma
    
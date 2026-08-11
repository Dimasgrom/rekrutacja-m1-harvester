# M1 — normalizacja katalogu, mini-harvester, wyszukiwarka hybrydowa

Rozwiazanie zadania rekrutacyjnego (tresc oryginalna: [ZADANIE.md](ZADANIE.md)).

Ten dokument opisuje **decyzje i zalozenia**, nie sam kod. Tam gdzie dane byly niejednoznaczne,
piszę wprost co wybralem i dlaczego — oraz co bym zrobil inaczej przy wiekszym budzecie czasu.

## Uruchomienie

```bash
docker compose up -d db          # Postgres 16 + pgvector na porcie 5433
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e '.[dev]'

.venv/bin/harvester all          # init-db + ingest + harvest + index
.venv/bin/harvester report       # co i dlaczego zostalo scalone / bez pary
.venv/bin/harvester search "odczynniki do PCR" --limit 5
.venv/bin/harvester search "NO-103l6"          # literowka w numerze katalogowym
.venv/bin/harvester search "probowki" --manufacturer BioPrime
```

Wariant w pelni kontenerowy (bez lokalnego Pythona):

```bash
docker compose up -d --build
docker compose exec app harvester all
curl "http://localhost:8000/search?q=izolacja+DNA&limit=5"
```

Model embeddingow jest wpieczony w obraz, wiec kontener dziala bez dostepu do HuggingFace.
Porty hosta: Postgres na `5433` (nie `5432`, zeby nie kolidowac z lokalna instalacja),
API na `8000` — a gdyby i ten byl zajety, `HARVESTER_PORT=8080 docker compose up -d`.

Testy: `.venv/bin/pytest -q` (testy jednostkowe nie potrzebuja bazy; test end-to-end
sam sie pomija, gdy Postgres nie odpowiada).

## Architektura w jednym akapicie

CSV i snapshot producenta wpadaja do **jednej tabeli `products`**, w ktorej kolumny `*_raw`
trzymaja wartosci dokladnie takie, jakie przyszly ze zrodla, a kolumny znormalizowane leza obok.
Nic nie jest nadpisywane w miejscu i nic nie jest kasowane — kazda decyzja normalizacyjna
i deduplikacyjna jest odwracalna oraz sprawdzalna zapytaniem SQL. Embedding produktu siedzi
w tej samej tabeli (`pgvector`), wiec filtr po producencie i wyszukiwanie wektorowe to jedno
zapytanie, bez synchronizacji dwoch magazynow.

```
dane/*.csv ─┐
            ├─ normalize ─ dedup ─→ products ─ index ─→ products.embedding
dane/*.html ┘     harvester ────────┘  └→ manufacturer_items (takze pozycje bez pary)
                                                    │
                                        search ─────┴─→ CLI  /  HTTP
```

Moduly: `normalize` (parsery), `dedup` (rozstrzyganie duplikatow), `manufacturer` (parser HTML
+ naprawa SKU), `ingest` (spiecie pipeline'u), `embeddings` + `index`, `search`, `cli` + `api`.

### Co wychodzi z przebiegu

```
wierszy w pliku zrodlowym                     228
wstawionych produktow                         228     <- nic nie jest kasowane
rekordow kanonicznych                         214
duplikatow dokladnych (ten sam SKU)            10
wariantow z sufiksem scalonych z baza           4
wariantow z sufiksem jako osobne produkty       0
kategorii z mapowania                         182
kategorii odtworzonych z nazwy                 46     <- razem 228, zero nierozpoznanych
cen pustych w zrodle                            5     <- zostaja NULL, nie 0

kart w snapshocie producenta                   11
dopasowanych wprost po numerze katalogowym      8
dopasowanych po naprawie literowki              1     <- NO-103l6 -> NO-10316
kart bez pary w katalogu                        2     <- NO-10500, NO-99999 (zachowane)
produktow w indeksie semantycznym              214
```

Testy: 197 (177 jednostkowych + 20 end-to-end na zywej bazie).

---

## 1. Normalizacja

### Cena
Zrodlo ma piec wariantow: `3974`, `3974 zl`, `3974 PLN`, `"2337,00"` (przecinek dziesietny)
i pole puste (5 wierszy). **Zalozenie:** `zl`, `PLN` i brak waluty oznaczaja te sama walute —
w probce nie wystepuje zadna inna, a katalog jest polskiego dystrybutora. Wynik trafia do
`NUMERIC(10,2)`, nie do `float` — ceny to pieniadze, a `float` gubi grosze przy sumowaniu.
Braku ceny **nie zastepuje zerem**: `NULL` znaczy "nie wiem", `0` znaczy "za darmo",
i pomylenie tych dwoch rzeczy w katalogu dystrybutora jest kosztowne.

### Opakowanie — najciekawsze miejsce w danych
Jest 15 wariantow zapisu: `50 szt`, `50szt`, `50 szt.`, `x50`, `50-pack`, `50 rxn`,
`50 reactions`, `50 test.`, `50 kg`, `50 l`, `50 g`, `50 ml`, `50 op`, `50 -`, `50`.

Pierwsze, co rzuca sie w oczy, to jednostki bez sensu:

| produkt | opakowanie w zrodle |
|---|---|
| Probowki PCR 0.2ml | `50 kg` |
| Plytki 96-dolkowe | `100 l` |

Probowki nie waza 50 kg. Latwo z tego wyciagnac wniosek, ze jednostka jest szumem i nalezy
ja zignorowac — **i ten wniosek jest bledny**. Policzenie rozkladu jednostek wzgledem
kategorii pokazuje strukture:

| kategoria | jednostki wystepujace w zrodle |
|---|---|
| Odczynniki PCR | `szt` `x` `rxn` `reactions` `pack` `test.` — **ani razu masa/objetosc** |
| Izolacja kwasow nukleinowych | `szt` `x` `rxn` `reactions` `pack` `test.` — **ani razu masa/objetosc** |
| Odczynniki chemiczne | `g` `l` `kg` `ml` `op` `szt` |
| Aparatura pomiarowa | `kg` `op` `g` `ml` `l` `szt` |
| Plastik laboratoryjny | `kg` `op` `szt` `ml` `g` `l` |

Czyli **rodzina jednostki jest zdeterminowana kategoria**, a szumem jest dopiero wybor
zapisu wewnatrz rodziny. To zmienia obie decyzje:

**1. Rodzine liczaca normalizujemy.** Dla zestawow odczynnikow `50 szt`, `x50`, `50 rxn`,
`50 reactions`, `50-pack` i `50 test.` to szesc zapisow **tej samej rzeczy** — liczby
reakcji w opakowaniu. Sprowadzam je do jednego `pack_unit`, bo inaczej wielkosci opakowan
dwoch zestawow o identycznym znaczeniu sa nieporownywalne. Mas i objetosci nie ruszam:
`kg` i `l` to rozne wielkosci fizyczne, a ich ujednolicenie wymagaloby gestosci produktu,
ktorej nie mam.

**2. Niewiarygodnosc jednostki oceniam wzgledem kategorii, nie w prozni.** `25 l` chloroformu
jest zapisem najzupelniej poprawnym; `50 kg` probowek nie jest. Flaga `pack_unit_implausible`
zapala sie wiec tylko dla masy/objetosci w kategoriach, ktorych towar nie jest sprzedawany
na wage — plastik i aparatura. Daje to 49 flag zamiast 83; **34 z nich to byly falszywe
alarmy na odczynnikach chemicznych**. Regula, ktora oznacza poprawne dane jako podejrzane,
jest gorsza niz jej brak.

Kolumny sa trzy: `pack_size` (INT — jedyna wartosc uzywalna w filtrach), `pack_unit`
(po normalizacji rodziny liczacej) i `pack_unit_raw` (doslownie ze zrodla, do audytu).

Zastrzezenie: ocena "czego nie sprzedaje sie na wage" jest moja wiedza o dziedzinie wpisana
w kod, a nie faktem wyczytanym z danych. Przy prawdziwym kliencie to jest pytanie do zadania,
zanim ta regula pojdzie na produkcje.

### Kategorie
20 wariantow zapisu (mieszanka PL/EN) + 46 pol pustych. Warianty skladaja sie w **5 kategorii
kanonicznych**, mapowanych jawnym slownikiem w `normalize.CATEGORY_MAP`:

| kanoniczna | warianty w zrodle |
|---|---|
| Odczynniki PCR | PCR reagents, PCR - odczynniki, Odczynniki PCR, Odczynniki do PCR |
| Odczynniki chemiczne | Chemia laboratoryjna, Chemicals, Odczynniki, Odczynniki chemiczne |
| Plastik laboratoryjny | Plastik laboratoryjny, Plastiki lab., Laboratory Plasticware, Sprzet jednorazowy |
| Aparatura pomiarowa | Measuring Equipment, Pomiary, Aparatura pomiarowa, Sprzet pomiarowy |
| Izolacja kwasow nukleinowych | Nucleic Acid Isolation, Izolacja kwasow nukleinowych, izolacja DNA/RNA, Izolacja DNA |

Slownik jest **reczny i to jest swiadome**: 20 pozycji to praca na kwadrans, a wynik jest
w 100% przewidywalny. Klasteryzacja po embeddingach byla by tu efektowna i gorsza — nikt nie
umialby powiedziec, dlaczego "Sprzet jednorazowy" wpadl akurat do plastikow.

**46 pustych kategorii uzupelniam z danych, nie z heurystyki.** Ta sama nazwa produktu
wystepuje w katalogu wielokrotnie (rozne SKU, rozni producenci), a czesc tych wierszy ma
kategorie wypelniona. Sprawdzilem to przed napisaniem kodu:

* wszystkie 46 brakow da sie uzupelnic z nazwy,
* w **zadnym** przypadku nie ma niejednoznacznosci — zadna nazwa produktu nie wskazuje
  na dwie rozne kategorie kanoniczne (45 unikalnych nazw, 0 konfliktow).

Uzupelniam wylacznie przy jednoznacznym wskazaniu; przy konflikcie zostawilbym `NULL`.
Kolumna `category_source` (`mapped` / `inferred_from_name` / `unknown`) mowi, skad wzieła sie
kazda wartosc, wiec wniosek modelu nigdy nie udaje danych zrodlowych.

### Atrybuty
`atrybuty_dodatkowe` to wolny tekst (40 pol pustych). Wyciagam z niego flagi do `JSONB`
(warunki przechowywania, suchy lod, ochrona przed swiatlem, termin waznosci), zachowujac
oryginal w `attributes_raw`. Parser jest **zachowawczy** — czego nie rozpoznaje, tego nie
zgaduje, bo tekst i tak trafia do indeksu semantycznego, wiec nic sie nie gubi.

---

## 2. Duplikaty i near-duplikaty

W probce sa **dwa rozne zjawiska** i traktuje je osobno, bo maja rozna pewnosc.

### Duplikat dokladny — 10 numerow katalogowych
`PO-10022`, `CH-10160`, `CH-10021`, `CH-10175`, `ME-10297`, `PO-10314`, `PO-10014`,
`ME-10180`, `PO-10088`, `BI-10099` — kazdy wystepuje dokladnie dwa razy.

Kopie nie zawsze sa identyczne: `PO-10022` ma w drugim wystapieniu puste `atrybuty_dodatkowe`,
ktore w pierwszym sa wypelnione. Dlatego **kanoniczny jest wiersz najbardziej kompletny**
(najwiecej niepustych pol zrodlowych), a przy remisie — ten wczesniejszy w pliku.

### Near-duplikat z sufiksem — 4 numery
`PO-10093A` (baza `PO-10093`), `CH-10248A` (`CH-10248`), `BI-10220-1` (`BI-10220`),
`BI-10282-1` (`BI-10282`). We wszystkich czterech przypadkach nazwa, producent, cena
i wielkosc opakowania sa **identyczne** z wierszem bazowym — to ponowne wpisanie tej samej
pozycji, nie osobny produkt.

Regula: SKU pasuje do `^([A-Z]{2}-\d{5})([A-Z]|-\d+)$`, baza istnieje w katalogu **oraz**
zgadzaja sie nazwa + producent + cena + opakowanie. Gdyby ktorekolwiek z tych pol sie roznilo,
wiersz **zostaje osobnym produktem** z adnotacja `suffix_variant_kept` i obnizona pewnoscia.
Powod: sufiks `A` bywa realnym oznaczeniem wariantu (inna wielkosc fasowania), a bledne
scalenie jest nieodwracalne — przy niepewnosci nie scalam.

### Dlaczego nic nie kasuje
Zaden duplikat nie znika z bazy. Wszystkie 228 wierszy zrodla to 228 rekordow; rozstrzyga
je pieć kolumn:

| kolumna | znaczenie |
|---|---|
| `canonical_sku` | numer, pod ktorym pozycja "naprawde" wystepuje |
| `is_canonical` | czy to ta wersja, ktora widzi wyszukiwarka |
| `dedup_reason` | czytelne uzasadnienie decyzji |
| `dedup_confidence` | jak pewna jest decyzja (1.0 = wszystkie pola zgodne) |
| `source_row` | numer wiersza w oryginalnym pliku |

Wyszukiwarka filtruje po `is_canonical`, wiec uzytkownik nie widzi duplikatow — ale audyt,
cofniecie decyzji i rozmowa z klientem "czemu scaliliscie te dwie pozycje" sa mozliwe bez
siegania po plik zrodlowy. W systemie, ktory przyjmuje dane od wielu producentow, zrodlo
bywa w koncu prawdziwsze niz moja regula.

Pelna liste decyzji wypisuje `harvester report`.

---

## 3. Mini-harvester

Parser (`selectolax`) czyta karty `div.product-card[data-sku]`. Struktura jest niepelna
i taka ma byc — czesc kart nie ma `ul.specs`, czesc ma tylko jedno `li`. Brak pola to normalny
przypadek, nie blad.

### Laczenie po SKU, nie po nazwie
Snapshot podaje dla `NO-10064` nazwe **"Mix PCR 2x Universal"**, a CSV — **"Mix do PCR 2x"**.
Ten sam produkt, dwie nazwy. Gdyby laczyc po nazwie, ta pozycja by przepadla (a inne mogłyby
sie polaczyc bledy). Numer katalogowy jest jedynym stabilnym identyfikatorem.

**Konsekwencja:** przy konflikcie **CSV jest zrodlem prawdy dla danych handlowych** (nazwa,
cena, opakowanie), a snapshot producenta **dla opisu technicznego**. Nazwa z HTML nie nadpisuje
nazwy z katalogu — laduje w `mfr_name`, wiec obie sa dostepne i obie trafiaja do indeksu
semantycznego.

### Literowka w SKU: `NO-103l6`
W snapshocie jest karta z numerem `NO-103l6` — mala litera `l` w miejscu cyfry `1`.
Poprawny numer to `NO-10316` i on istnieje w katalogu.

**Czego nie zrobilem:** nie uzylem ogolnego fuzzy matchingu (Levenshtein ≤ 1). Numery
katalogowe w tym zbiorze roznia sie od siebie o jedna cyfre — `NO-10316` i `NO-10309` sa
w odleglosci edycyjnej 2, ale `NO-10316` i `NO-10310` juz nie. Fuzzy match po cichu
przypisalby opis do **innego, realnie istniejacego produktu**, a taki blad jest niewidoczny
w testach i widoczny dopiero u klienta.

**Co zrobilem:** naprawa modelujaca konkretna przyczyne bledu — znaki mylone wizualnie
(`l/I/i→1`, `O/o→0`, `S/s→5`, `B→8`, `Z/z→2`, `g/q→9`), stosowane **wylacznie do czesci
numerycznej**. Prefiks producenta nie jest naprawiany — pomylka w nim oznaczalaby przypisanie
produktu do zlego producenta. Naprawa jest przyjmowana **tylko gdy daje dokladnie jednego
kandydata** istniejacego w katalogu; przy zerze lub przy niejednoznacznosci pozycja zostaje
`unmatched`. Decyzja laduje w `manufacturer_items.match_note` w czytelnej formie.

Ta sama funkcja obsluguje literowki w zapytaniach uzytkownika — `harvester search "NO-103l6"`
znajduje `NO-10316` i mowi w uzasadnieniu, ze numer poprawiono.

### Pozycje bez pary
Snapshot zawiera `NO-10500` i `NO-99999`, ktorych nie ma w katalogu (nowy produkt / produkt
wycofywany). **Nie sa wyrzucane.** Kazda karta ze snapshotu — takze bez pary — laduje
w `manufacturer_items` z `match_type='unmatched'` i notatka.

Uzasadnienie: to nie sa smieci, tylko **sygnal biznesowy**. Pozycja u producenta, ktorej nie ma
w katalogu dystrybutora, to albo luka w ofercie, albo produkt do wycofania — jedno i drugie
jest warte decyzji czlowieka. Automatyczne dopisanie ich do `products` byloby gorsze:
nie znam ich ceny ani warunkow handlowych, a katalog dystrybutora to dokument handlowy.
Sa wiec widoczne w `harvester report` jako lista do przejrzenia.

W druga strone: produkty z CSV bez pary w snapshocie (wiekszosc katalogu) po prostu nie maja
opisu technicznego. Recznego wzbogacania nie robie — zadanie wprost tego nie ocenia.

---

## 4. Wyszukiwarka hybrydowa

Trzy sciezki, sprawdzane w kolejnosci:

1. **Numer katalogowy — trafienie dokladne.** Zapytanie wygladajace jak SKU jest szukane
   wprost w `products.sku`. `score = 1.0`.
2. **Numer katalogowy — po naprawie literowki.** Ta sama funkcja co w harvesterze.
   `score = 0.95`, a uzasadnienie mowi, co na co poprawiono.
3. **Wyszukiwanie semantyczne.** `pgvector`, odleglosc cosinusowa, plus filtry po producencie
   i kategorii w tym samym zapytaniu SQL.

Sciezki 1 i 2 zwracaja **jeden wynik**, nie liste. Kto wpisuje numer katalogowy, chce tego
jednego produktu — lista "podobnych" bylaby tu szumem.

### Embeddingi
`paraphrase-multilingual-MiniLM-L12-v2` (384 wymiary) przez **`fastembed`**, czyli ONNX Runtime
zamiast PyTorcha. Powody, w kolejnosci waznosci:

* **Wielojezycznosc jest wymogiem, nie luksusem** — dane mieszaja polski z angielskim
  (`Laboratory Plasticware` obok `Plastiki lab.`), a zapytania beda polskie.
* **Zero kluczy API** — recenzent uruchamia repo bez konta u kogokolwiek, a dane katalogowe
  klienta nie wychodza poza maszyne.
* **Waga** — obraz z ONNX zamiast Torcha jest okolo dziesieciokrotnie mniejszy; model
  (220 MB) jest wpieczony w obraz Dockera, wiec dziala takze offline.

Sprawdzilem model na tych danych przed napisaniem reszty (4 zapytania kontrolne po polsku,
4 trafienia poprawne) — nie chcialem budowac pipeline'u wokol embeddingu, ktory nie rozumie
polskiego.

Indeksowane sa **tylko pozycje kanoniczne**, wiec duplikaty nie wracaja w wynikach.
Do indeksu trafia nazwa z CSV, nazwa od producenta, kategoria, producent, opis techniczny,
zastosowania i atrybuty — bez wzbogacenia ze snapshotu semantyka opieralaby sie na samej
nazwie produktu, a to za malo.

### Ocena trafnosci — score i uzasadnienie
Sam cosinus jest slabym miernikiem: myli sie na nazwach wlasnych ("Eppendorf") i nie widzi,
ze jedna pozycja jest opisana bogato, a druga to goła nazwa z CSV. Dlatego:

```
score = 0.75 · cosine + 0.20 · lexical + 0.05 · enrichment
```

* **`cosine`** — podobienstwo semantyczne z pgvectora.
* **`lexical`** — pokrycie tokenow zapytania w tekscie produktu. To leksykalna polowa hybrydy:
  lapie dokladne slowa, ktore embedding rozmywa.
* **`enrichment`** — czy pozycja ma opis od producenta. Dopasowanie do pozycji opisanej
  bogato jest bardziej wiarygodne niz do pozycji znanej wylacznie z nazwy.

**Wagi sa dobrane recznie i tego nie ukrywam** — nie mam zbioru ewaluacyjnego, wiec sa
uzasadnione intuicja, a nie pomiarem. To pierwsza rzecz do naprawienia (patrz nizej).

Kazdy wynik dostaje **zdanie po polsku zlozone z sygnalow, ktore realnie zadzialaly**
(wyjscie z dzialajacego systemu, nie przyklad):

```
$ harvester search "odczynniki do reakcji PCR" --limit 2

1. NO-10064  Mix do PCR 2x
   producent: NovaGen Labs | kategoria: Odczynniki PCR | opakowanie: 50 szt | cena: 3255.00 PLN
   score 0.766  match: semantic
      Podobienstwo semantyczne 0.69; wspolne slowa: odczynniki, reakcji, pcr;
      opis wzbogacony ze snapshotu producenta.

2. NO-10091  Master Mix do RT-PCR
   producent: NovaGen Labs | kategoria: Odczynniki PCR | opakowanie: 50 szt | cena: 1783.00 PLN
   score 0.705  match: semantic
      Podobienstwo semantyczne 0.61; wspolne slowa: odczynniki, reakcji, pcr;
      opis wzbogacony ze snapshotu producenta.
```

### Dwa bledy, ktore wyszly dopiero na danych

**Pula kandydatow.** Pierwsza wersja pobierala z bazy dokladnie tyle pozycji, ile wynosil
`limit`, i dopiero na nich liczyla score hybrydowy. To bylo zle, bo rescoring moze tylko
przestawic to, co dostal — a pgvector sortuje wylacznie po cosinusie. Wyszlo na zapytaniu
`probowki` z filtrem `--manufacturer BioPrime`: sam cosinus stawia "Koncowki do pipet 1000ul"
**przed** "Probowki Eppendorf 1.5ml" (jednowyrazowe zapytanie daje slaby wektor), wiec przy
`--limit 2` wlasciwe probowki nie trafialy nawet do rescoringu.

Pierwsza poprawka — `max(limit × 10, 50)` kandydatow — okazala sie **niepelna**: przy
domyslnym `limit=10` daje to 100 pozycji, a katalog ma 214 kanonicznych, wiec zapytanie
`dNTP` nadal gubilo jeden z pieciu produktow "dNTP Mix 10mM". Ostatecznie: ponizej progu
`FULL_RESCORE_MAX` nie obcinamy w ogole i przeliczamy caly zbior po filtrach. Przy tej
skali katalogu pelny rescoring kosztuje ulamek sekundy, a obcinanie kosztuje trafnosc.

Przy okazji to najlepszy dowod, ze skladowa leksykalna zarabia na swoje miejsce: cosinus sam
z siebie mial w przypadku `probowki` racje dopiero na trzecim miejscu.

**Cztery numery katalogowe nieosiagalne z wyszukiwarki.** Wzorzec rozpoznajacy zapytanie
"wygladajace jak SKU" wymagal dokladnie 5 znakow po prefiksie — a wszystkie cztery warianty
z sufiksem z rozdzialu 2 (`PO-10093A`, `CH-10248A`, `BI-10220-1`, `BI-10282-1`) maja 6 lub
wiecej. Nie przechodzily wiec do zadnej sciezki SKU, a sciezka semantyczna filtruje po
`is_canonical` — i te cztery numery sa niekanoniczne. Efekt: zapytanie `PO-10093A` zwracalo
"Pipeta automatyczna 100-1000ul" zamiast Master Mixu.

Przyczyna byla strukturalna: `dedup` i `search` mialy **dwie niezalezne definicje** tego, co
jest numerem katalogowym, i sie rozjechaly. Teraz ksztalt sufiksu jest jedna stala
(`dedup.SKU_SUFFIX_SHAPE`), ktora `search` importuje. Ta sama klasa bledu dotyczyla
wielkosci liter: `NO-103l6` dzialalo, ale `no-103l6` i `NO-103L6` juz nie — bo mapa znakow
mylonych rozrozniala wielkosc liter, choc czesc numeryczna sklada sie z samych cyfr, wiec
litera jest tam zawsze bledem, a jej wielkosc nie niesie informacji.

Regresja pilnujaca tego jest teraz w testach: **kazdy** numer katalogowy z bazy musi byc
osiagalny sciezka SKU i zwracac samego siebie.

Rownolegle `signals` zwraca skladowe liczbowo (`cosine`, `lexical`, `enrichment`,
`matched_tokens`, `weights`), zeby wynik dal sie audytowac programowo, a nie tylko przeczytac.
Uzasadnienie jest **generowane z faktow**, nie przez model jezykowy — jest deterministyczne,
darmowe i nie potrafi zmyslic powodu, ktory nie zaszedl.

---

## 5. Interfejs

**CLI** (`harvester`): `init-db`, `ingest`, `harvest`, `index`, `all`, `report`, `search`.
`harvester all` odtwarza caly stan jedna komenda.

**HTTP** (FastAPI): `GET /health`, `GET /search`, `GET /products/{sku}` — cienka warstwa nad
**ta sama** funkcja `search.search`, zero zdublowanej logiki. Dokumentacja pod `/docs`.

---

## Zalozenia — zbiorczo

1. `zl`, `PLN` i brak waluty to ta sama waluta (PLN).
2. Rodzina jednostki wynika z kategorii; szumem jest zapis wewnatrz rodziny.
3. Nazwa produktu jednoznacznie wskazuje kategorie (zweryfikowane: 45 nazw, 0 konfliktow).
4. Numer katalogowy jest jedynym stabilnym identyfikatorem produktu; nazwy sie roznia.
5. CSV to zrodlo prawdy dla danych handlowych, snapshot producenta — dla opisu technicznego.
6. Sufiks `A` / `-1` przy istniejacej bazie i zgodnych pozostalych polach oznacza ponowny wpis,
   nie wariant produktu.
7. Pozycje producenta bez pary w katalogu to decyzja biznesowa, nie blad danych.

## Co zrobilbym inaczej przy wiekszym budzecie

* **Zbior ewaluacyjny zamiast intuicji.** 50–100 par (zapytanie → oczekiwany produkt) i pomiar
  Recall@k / MRR. Bez tego wagi w scoringu sa zgadywaniem, a kazda "poprawka" jest nieweryfikowalna.
  To zdecydowanie pierwsza rzecz do zrobienia.
* **BM25 zamiast mojego pokrycia tokenow.** Postgres ma `tsvector` i `ts_rank`; polaczenie
  z wektorami przez Reciprocal Rank Fusion jest mocniejsze i lepiej udokumentowane niz recznie
  wazona suma.
* **Alembic od pierwszego commita.** Teraz schemat powstaje przez `create_all`, bo powstaje raz
  i `ingest` jest idempotentny przez pelne przeladowanie. Przy pierwszej zmianie schematu
  na danych produkcyjnych to przestaje wystarczac.
* **Reguly normalizacji jako dane, nie kod.** `CATEGORY_MAP` i mapa znakow mylonych to dzis
  stale w Pythonie. Przy pieciu producentach to w porzadku; przy pieciudziesieciu powinny byc
  tabela w bazie z wersjonowaniem i interfejsem dla osoby od katalogu — inaczej kazdy nowy
  producent to deploy.
* **Kolejka zamiast skryptu.** Harvester odpalany per producent, z retry i historia wersji
  snapshotu, zeby dalo sie odpowiedziec "kiedy ten opis sie zmienil".
* **Rozstrzyganie duplikatow z czlowiekiem w petli.** Przypadki o niskiej pewnosci
  (`suffix_variant_kept`) powinny trafiac na liste do przejrzenia w UI, a nie tylko do raportu CLI.
* **Wieksze embeddingi warte sprawdzenia.** `multilingual-e5-large` (1024 wym.) prawdopodobnie
  poprawilby trafnosc — ale to 2.2 GB i bez zbioru ewaluacyjnego nie wiem, czy poprawilby,
  wiec kolejnosc jest: najpierw ewaluacja, potem wiekszy model.

## Struktura repo

```
dane/                 dane wejsciowe (bez zmian, tak jak dostarczone)
src/harvester/
  config.py           ustawienia (env HARVESTER_*)
  models.py           schemat: products + manufacturer_items
  db.py               polaczenie, tworzenie schematu
  normalize.py        parsery ceny/opakowania/kategorii/atrybutow
  dedup.py            rozstrzyganie duplikatow i near-duplikatow
  manufacturer.py     parser snapshotu + naprawa SKU
  ingest.py           spiecie pipeline'u + raport
  embeddings.py       fastembed (ONNX)
  index.py            budowa search_text i wektorow
  search.py           wyszukiwanie hybrydowe + ocena trafnosci
  cli.py  api.py      dwa interfejsy nad ta sama logika
tests/                testy jednostkowe + end-to-end
ZADANIE.md            oryginalna tresc zadania
```

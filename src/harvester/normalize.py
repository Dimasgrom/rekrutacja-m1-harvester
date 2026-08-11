"""Normalizacja pojedynczych pol katalogu CSV.

Zasada przewodnia calego modulu: **nic nie zgadujemy**. Kazda funkcja zwraca
wartosc znormalizowana ALBO `None` plus notatke wyjasniajaca, dlaczego sie nie
udalo. Surowe wartosci i tak zostaja w kolumnach `*_raw` (patrz models.py),
wiec normalizator moze byc zachowawczy — utrata informacji jest odwracalna,
zle zgadniecie juz nie.

Funkcje sa czyste (bez I/O, bez bazy) — dzieki temu testy sa tabelaryczne
i uruchamiaja sie bez Postgresa.
"""

from __future__ import annotations

import re
from decimal import Decimal, ROUND_HALF_UP

# --- kategorie -------------------------------------------------------------

#: Kanoniczne nazwy kategorii — jedyne wartosci, jakie moga trafic do
#: `products.category`. Kolejnosc stala, zeby raporty byly powtarzalne.
CANONICAL_CATEGORIES: tuple[str, ...] = (
    "Odczynniki PCR",
    "Odczynniki chemiczne",
    "Plastik laboratoryjny",
    "Aparatura pomiarowa",
    "Izolacja kwasow nukleinowych",
)

#: Wariant zapisu -> kategoria kanoniczna. Te 20 kluczy pokrywa 100% niepustych
#: kategorii w probce (46 pozostalych wierszy ma kategorie pusta — od nich jest
#: `infer_missing_categories`). Mapowanie jest jawna tablica, a nie heurystyka
#: po slowach kluczowych: przy 20 wariantach tablica jest krotsza od regul,
#: czyta sie ja jak dokumentacje i nie dopasuje sie przypadkiem do wariantu,
#: ktorego nikt nie przejrzal.
CATEGORY_MAP: dict[str, str] = {
    "PCR reagents": "Odczynniki PCR",
    "PCR - odczynniki": "Odczynniki PCR",
    "Odczynniki PCR": "Odczynniki PCR",
    "Odczynniki do PCR": "Odczynniki PCR",
    "Chemia laboratoryjna": "Odczynniki chemiczne",
    "Chemicals": "Odczynniki chemiczne",
    "Odczynniki": "Odczynniki chemiczne",
    "Odczynniki chemiczne": "Odczynniki chemiczne",
    "Plastik laboratoryjny": "Plastik laboratoryjny",
    "Plastiki lab.": "Plastik laboratoryjny",
    "Laboratory Plasticware": "Plastik laboratoryjny",
    "Sprzet jednorazowy": "Plastik laboratoryjny",
    "Measuring Equipment": "Aparatura pomiarowa",
    "Pomiary": "Aparatura pomiarowa",
    "Aparatura pomiarowa": "Aparatura pomiarowa",
    "Sprzet pomiarowy": "Aparatura pomiarowa",
    "Nucleic Acid Isolation": "Izolacja kwasow nukleinowych",
    "Izolacja kwasow nukleinowych": "Izolacja kwasow nukleinowych",
    "izolacja DNA/RNA": "Izolacja kwasow nukleinowych",
    "Izolacja DNA": "Izolacja kwasow nukleinowych",
}

#: Indeks pomocniczy: klucz odporny na wielkosc liter i biale znaki.
#: Trzymany osobno, zeby CATEGORY_MAP pozostal czytelny dla czlowieka
#: (to on jest dokumentacja decyzji, nie ten indeks).
_CATEGORY_LOOKUP: dict[str, str] = {}

# --- biale znaki -----------------------------------------------------------

#: Twarda spacja (U+00A0) wystepuje w eksportach z arkuszy — wymieniona
#: jawnie, zeby nie polegac na tym, ze `\s` ja obejmuje.
_WHITESPACE_RE = re.compile("[\\s\u00a0]+")


def clean_text(raw: str | None) -> str | None:
    """Przycina i zwija biale znaki; puste (lub same biale znaki) -> None.

    Pusty string i `None` traktujemy identycznie: w CSV "brak wartosci" to
    puste pole, a w bazie ma byc NULL, nie `""` — inaczej `IS NULL` w
    raportach klamie.
    """
    if raw is None:
        return None
    cleaned = _WHITESPACE_RE.sub(" ", raw).strip()
    return cleaned or None


def normalize_sku(raw: str) -> str:
    """Numer katalogowy do postaci porownywalnej: trim + wielkie litery.

    Swiadomie NIE naprawiamy tu literowek (np. `NO-103l6` -> `NO-10316`).
    Naprawa wymaga wiedzy o zbiorze znanych SKU i jest decyzja dopasowania,
    nie normalizacja pola — robi to `manufacturer.resolve_sku`. Gdyby ta
    funkcja "poprawiala" znaki, resolve_sku nie mialby juz czego dopasowywac
    ani czego raportowac jako naprawione.
    """
    return (raw or "").strip().upper()


# --- cena ------------------------------------------------------------------

#: Waluta w calym katalogu jest jedna, wiec suffix jest tylko szumem zapisu.
_CURRENCY_SUFFIX_RE = re.compile(r"(?:zl|zł|pln)\.?$", re.IGNORECASE)
#: Czesc ulamkowa MUSI miec 1-2 cyfry. Trzy cyfry po separatorze to w polskich
#: eksportach niemal zawsze separator tysiecy ("1.234") — takiego zapisu nie
#: zgadujemy, tylko odrzucamy jako nieparsowalny.
_PRICE_RE = re.compile(r"^(\d+)(?:[.,](\d{1,2}))?$")

_CENTS = Decimal("0.01")


def parse_price(raw: str | None) -> tuple[Decimal | None, list[str]]:
    """Cena -> (Decimal z dokladnoscia do groszy, notatki).

    ZALOZENIE O WALUCIE: w calym katalogu waluta jest jedna — polski zloty.
    Zapisy `3974`, `3974 zl` i `3974 PLN` to ta sama kwota; brak sufiksu nie
    oznacza innej waluty, tylko niechlujny eksport. Dlatego kolumna docelowa
    nazywa sie `price_pln` i nie przechowujemy kodu waluty — gdyby w zrodle
    pojawil sie EUR, ten parser musi go ODRZUCIC (notatka `price_unparsable`),
    a nie po cichu policzyc jako zlotowki. Stad dopuszczamy tylko znane sufiksy.

    Obslugiwane warianty (wszystkie 5 z probki):
        `3974`, `3974 zl`, `3974 PLN`, `2337,00` (przecinek dziesietny), `` (puste).

    Zwraca `(None, ["price_missing"])` dla pustego pola i
    `(None, ["price_unparsable: <raw>"])` dla wszystkiego, czego nie rozumie.
    """
    text = clean_text(raw)
    if text is None:
        return None, ["price_missing"]

    # Kolejnosc: najpierw sufiks waluty, potem spacje w srodku ("3 974" sie
    # nie zdarza, ale usuniecie ich jest bezpieczne i nie zmienia semantyki).
    body = _CURRENCY_SUFFIX_RE.sub("", text).strip()
    body = body.replace(" ", "")

    match = _PRICE_RE.match(body)
    if not match:
        return None, [f"price_unparsable: {text}"]

    integer, fraction = match.group(1), match.group(2) or "0"
    value = Decimal(f"{integer}.{fraction}")
    return value.quantize(_CENTS, rounding=ROUND_HALF_UP), []


# --- opakowanie ------------------------------------------------------------

#: `x50` — mnoznik z przodu; `50-pack` / `50szt` — jednostka sklejona z liczba;
#: reszta to `50 <cos>`. Jedna liczba na pole, wiec wystarczy jeden regex.
#: Jednostka musi zaczynac sie od litery — dzieki temu zapis, ktorego nie
#: przewidzielismy (np. `5.5 l`), wypada jako `pack_unparsable` zamiast
#: przemycic do bazy polowe liczby.
_PACK_RE = re.compile(
    r"^(?:(?P<prefix>x)\s*)?(?P<size>\d+)\s*[-\s]?\s*(?P<unit>[A-Za-z][A-Za-z.]*)?$",
    re.IGNORECASE,
)

# --- rodziny jednostek ------------------------------------------------------
# Rozklad jednostek wzgledem kategorii nie jest przypadkowy (policzone na calej
# probce, po uzupelnieniu pustych kategorii):
#
#   Odczynniki PCR                 40x rodzina liczaca,  0x masa/objetosc
#   Izolacja kwasow nukleinowych   42x rodzina liczaca,  0x masa/objetosc
#   Odczynniki chemiczne           34x masa/objetosc     (litry chloroformu — poprawnie)
#   Aparatura pomiarowa            26x masa/objetosc     (pH-metr za "10 ml" — bezsens)
#   Plastik laboratoryjny          23x masa/objetosc     (probowki za "50 kg" — bezsens)
#
# Czyli: RODZINA jednostki jest zdeterminowana kategoria, a szumem jest dopiero
# wybor zapisu wewnatrz rodziny. To rozroznienie decyduje o obu ponizszych regulach.

#: Szesc zapisow tej samej rzeczy — liczby sztuk/reakcji w opakowaniu. Wystepuja
#: praktycznie wylacznie na zestawach odczynnikow, gdzie "50 rxn", "50 reactions",
#: "x50", "50-pack", "50 test." i "50 szt" znacza dokladnie to samo. Te warianty
#: MOZNA i trzeba sprowadzic do wspolnej postaci — inaczej wielkosc opakowania
#: dwoch zestawow nie da sie porownac mimo identycznego znaczenia.
_COUNT_UNITS = frozenset({"szt", "szt.", "x", "pack", "rxn", "reactions", "test", "test."})
CANONICAL_COUNT_UNIT = "szt"

#: Masa/objetosc. Dla odczynnikow chemicznych sa w pelni wiarygodne, dla plastiku
#: i aparatury — nie. Sama jednostka nie wystarczy wiec do oceny; potrzebna jest
#: kategoria, dlatego robi to `pack_unit_note`, a nie `parse_pack`.
_PHYSICAL_UNITS = frozenset({"kg", "g", "l", "ml"})

#: "op" = opakowanie. Nic nie mowi o zawartosci, ale tez niczemu nie przeczy.
_PACKAGE_UNITS = frozenset({"op"})

#: Kategorie, ktorych towar nie jest sprzedawany na wage ani objetosc. Tylko tutaj
#: jednostka masy/objetosci jest realnym sygnalem bledu w zrodle.
_CATEGORIES_NOT_SOLD_BY_MASS = frozenset({"Plastik laboratoryjny", "Aparatura pomiarowa"})


def unit_family(unit: str | None) -> str:
    """Rodzina jednostki: count | physical | package | none | unknown."""
    if unit is None:
        return "none"
    normalized = unit.strip().lower()
    if normalized in _COUNT_UNITS:
        return "count"
    if normalized in _PHYSICAL_UNITS:
        return "physical"
    if normalized in _PACKAGE_UNITS:
        return "package"
    return "unknown"


def canonical_unit(unit: str | None) -> str | None:
    """Sprowadza rodzine liczaca do jednego zapisu; reszte zostawia bez zmian.

    Normalizujemy WYLACZNIE tam, gdzie warianty sa udowodnionymi synonimami
    (`rxn` = `reactions` = `test.` = `x` = `-pack` = `szt`). Masy i objetosci
    nie ruszamy — `kg` i `l` to rozne wielkosci fizyczne i sprowadzenie ich do
    wspolnej postaci wymagaloby gestosci produktu, ktorej nie mamy.
    """
    if unit is None:
        return None
    if unit_family(unit) == "count":
        return CANONICAL_COUNT_UNIT
    return unit.strip().lower().rstrip(".")


def pack_unit_note(unit: str | None, category: str | None) -> list[str]:
    """Ocena wiarygodnosci jednostki — wymaga kategorii, bo bez niej jest bledna.

    Wczesniejsza wersja flagowala kazde `kg`/`g`/`l`/`ml` jako niewiarygodne.
    Na tej probce dawalo to 83 flagi, z czego 34 na odczynnikach chemicznych,
    gdzie 25 litrow chloroformu jest zapisem najzupelniej poprawnym. Regula,
    ktora oznacza poprawne dane jako podejrzane, jest gorsza niz jej brak.
    """
    if unit_family(unit) == "physical" and category in _CATEGORIES_NOT_SOLD_BY_MASS:
        return [f"pack_unit_implausible: {unit}"]
    return []


def parse_pack(raw: str | None) -> tuple[int | None, str | None, list[str]]:
    """Opakowanie -> (wielkosc, surowa jednostka | None, notatki).

    W probce jest 15 wariantow zapisu:
        `50 szt` `50szt` `50 szt.` `x50` `50-pack` `50 rxn` `50 reactions`
        `50 test.` `50 kg` `50 l` `50 g` `50 ml` `50 op` `50 -` `50`

    JEDNOSTKI NIE NORMALIZUJEMY do slownika, bo jest niewiarygodna: te same
    produkty maja raz `szt`, raz `kg`, raz `l`. Slownik jednostek udawalby
    wiedze, ktorej w danych nie ma. Zapisujemy wiec liczbe (`pack_size`, na
    niej mozna liczyc i sortowac) oraz jednostke doslownie (`pack_unit_raw`,
    do wgladu dla czlowieka). Dla `50 -` i `50` jednostki nie ma -> None.

    Dywiz w `50-pack` to separator, wiec jednostka jest `pack` (bez dywizu).
    Prefiks z `x50` zapisujemy jako jednostke `x`: to pole jest audytowe i ma
    odtwarzac zapis zrodla, a `x` jest jedynym znacznikiem, jaki ten wariant
    niesie. Kropki NIE obcinamy (`szt.` zostaje `szt.`) — to nadal ten sam
    "surowy" zapis, a ujednolicanie go byloby wlasnie normalizacja slownikowa,
    ktorej tu unikamy.
    """
    text = clean_text(raw)
    if text is None:
        return None, None, ["pack_missing"]

    match = _PACK_RE.match(text)
    if not match:
        return None, None, [f"pack_unparsable: {text}"]

    size = int(match.group("size"))
    prefix = match.group("prefix")
    unit = match.group("unit") or (prefix.lower() if prefix else None)
    notes: list[str] = []

    if unit is None:
        # `50 -` i `50`: liczba bez jednostki. To nie blad parsowania, tylko
        # brak informacji — odnotowujemy, bo raport ma to pokazac.
        notes.append("pack_unit_absent")
    # Wiarygodnosci jednostki NIE oceniamy tutaj: ta ocena wymaga kategorii
    # produktu, ktora na tym etapie bywa jeszcze pusta. Robi to `pack_unit_note`,
    # wolane z `ingest` juz po uzupelnieniu kategorii.

    return size, unit, notes


# --- kategoria -------------------------------------------------------------


def _category_key(value: str) -> str:
    """Klucz porownania: bez wielkosci liter, ze zwinietymi bialymi znakami."""
    return _WHITESPACE_RE.sub(" ", value).strip().casefold()


for _variant, _canonical in CATEGORY_MAP.items():
    _CATEGORY_LOOKUP[_category_key(_variant)] = _canonical


def normalize_category(raw: str | None) -> tuple[str | None, str]:
    """Kategoria -> (kategoria kanoniczna | None, zrodlo: 'mapped' | 'unknown').

    Puste pole i nieznany wariant daja ten sam wynik `(None, 'unknown')`, bo
    z punktu widzenia bazy oba znacza "nie wiem". Rozroznienie zostaje w
    `category_raw` — pusty string kontra nieznany tekst.

    Nieznanego wariantu NIE probujemy dopasowac po podobienstwie: przy 20
    znanych wariantach fuzzy match wygenerowalby wiecej blednych trafien niz
    poprawnych, a od uzupelniania brakow jest `infer_missing_categories`.
    """
    text = clean_text(raw)
    if text is None:
        return None, "unknown"

    canonical = _CATEGORY_LOOKUP.get(_category_key(text))
    if canonical is None:
        return None, "unknown"
    return canonical, "mapped"


def infer_missing_categories(rows: list[dict]) -> None:
    """Uzupelnia brakujace kategorie na podstawie reszty zbioru (in-place).

    PODEJSCIE STEROWANE DANYMI, NIE HEURYSTYKA. Nie ma tu zadnej recznie
    pisanej reguly typu "nazwa zawiera 'PCR' -> Odczynniki PCR". Zamiast tego
    patrzymy na rozklad kategorii kanonicznych dla tej samej znormalizowanej
    nazwy produktu w calym zbiorze: jesli wszystkie wiersze o tej nazwie, ktore
    kategorie maja, wskazuja na DOKLADNIE JEDNA kategorie kanoniczna — bierzemy
    ja. Jesli kandydatow jest 0 lub >= 2, zostawiamy None.

    Zysk jest podwojny: regula nie wymaga utrzymania przy nowych produktach
    i sama sie skaluje, a decyzje da sie odtworzyc zapytaniem SQL. Warto
    zauwazyc, ze glosowanie MUSI isc po kategoriach KANONICZNYCH — surowe
    warianty tej samej nazwy sa rozne (`PCR reagents` vs `PCR - odczynniki`)
    i na surowych wartosciach kazdy przypadek wygladalby na niejednoznaczny.

    Modyfikuje wiersze w miejscu: ustawia `category` i
    `category_source='inferred_from_name'`. Wierszy, ktore juz maja kategorie,
    nie dotyka.
    """
    candidates: dict[str, set[str]] = {}
    for row in rows:
        category = row.get("category")
        name = clean_text(row.get("name"))
        if category and name:
            candidates.setdefault(name.casefold(), set()).add(category)

    for row in rows:
        if row.get("category"):
            continue
        name = clean_text(row.get("name"))
        if name is None:
            continue
        options = candidates.get(name.casefold(), set())
        if len(options) != 1:
            # 0 kandydatow = nie ma sie od czego odbic; >= 2 = zbior sam sobie
            # przeczy. W obu przypadkach cisza jest uczciwsza niz strzal.
            continue
        row["category"] = next(iter(options))
        row["category_source"] = "inferred_from_name"


# --- atrybuty dodatkowe ----------------------------------------------------

# Pole `atrybuty_dodatkowe` to wolny tekst, ale w probce ma tylko 5 niepustych
# wariantow (sprawdzone na kolumnie 7):
#   'temp. pokojowa', 'przechowywanie -20C', 'wymaga suchego lodu przy transporcie',
#   'przechowywanie 4C, chronic przed swiatlem', 'termin waznosci 12 mies. od daty produkcji'
# Parser jest celowo waski: rozpoznaje te fakty i tylko te. Fragmentu, ktorego
# nie rozumie, NIE interpretuje — laduje w `unrecognized`, zeby bylo widac, co
# trzeba dopisac, gdy zrodlo sie zmieni. Oryginal zostaje w `attributes_raw`.

_ATTRIBUTE_RULES: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"temp\w*\.?\s*pokojow\w*", re.IGNORECASE), "ambient"),
    (re.compile(r"przechowywan\w*\s*(?P<temp>[+-]?\d+)\s*°?\s*C\b", re.IGNORECASE), "temp"),
    (re.compile(r"chroni\w*\s*przed\s*swiatl\w*", re.IGNORECASE), "light"),
    (re.compile(r"such\w*\s*lod\w*", re.IGNORECASE), "dry_ice"),
    (re.compile(r"termin\s*waznosci\s*(?P<months>\d+)\s*mies", re.IGNORECASE), "shelf_life"),
)


def parse_attributes(raw: str | None) -> dict:
    """Wolny tekst atrybutow -> plaski dict ustrukturyzowanych flag.

    Zwracane klucze (wystepuja TYLKO wtedy, gdy zostaly faktycznie rozpoznane —
    brak klucza znaczy "zrodlo nic o tym nie mowilo", a nie "nie"):

        storage_ambient: bool   — 'temp. pokojowa'
        storage_temp_c: int     — 'przechowywanie -20C' / '4C'
        light_sensitive: bool   — 'chronic przed swiatlem'
        dry_ice_required: bool  — 'wymaga suchego lodu przy transporcie'
        shelf_life_months: int  — 'termin waznosci 12 mies. ...'
        unrecognized: list[str] — fragmenty, ktorych parser nie rozumie

    Tekst jest ciety po przecinkach, bo tylko przecinek laczy tu dwa niezalezne
    fakty ('przechowywanie 4C, chronic przed swiatlem'). Puste pole daje pusty
    dict, nie None — kolumna `attributes` jest JSONB NOT NULL.
    """
    text = clean_text(raw)
    if text is None:
        return {}

    attributes: dict = {}
    unrecognized: list[str] = []

    for fragment in text.split(","):
        fragment = fragment.strip()
        if not fragment:
            continue
        matched = False
        for pattern, kind in _ATTRIBUTE_RULES:
            match = pattern.search(fragment)
            if not match:
                continue
            matched = True
            if kind == "ambient":
                attributes["storage_ambient"] = True
            elif kind == "temp":
                attributes["storage_temp_c"] = int(match.group("temp"))
            elif kind == "light":
                attributes["light_sensitive"] = True
            elif kind == "dry_ice":
                attributes["dry_ice_required"] = True
            elif kind == "shelf_life":
                attributes["shelf_life_months"] = int(match.group("months"))
        if not matched:
            unrecognized.append(fragment)

    if unrecognized:
        attributes["unrecognized"] = unrecognized
    return attributes

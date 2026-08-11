"""Mini-harvester: parsowanie snapshotu producenta i dopasowanie SKU do katalogu.

Dwa niezalezne kroki, bo maja rozne zrodla bledow:

1. `parse_snapshot` — wyciaga karty produktow z HTML. Snapshot jest zrzutem
   scrapera, wiec struktura jest NIEPELNA: czesc kart nie ma `ul.specs`, czesc ma
   tylko jedno `li`. Brak pola to normalny stan swiata, nie wyjatek — dlatego
   parser nigdy nie rzuca na brakujacym elemencie, tylko zwraca None.
2. `resolve_sku` — laczy karte z katalogiem PO NUMERZE KATALOGOWYM, nigdy po
   nazwie. Dowod z danych: NO-10064 nazywa sie w snapshocie "Mix PCR 2x Universal",
   a w CSV "Mix do PCR 2x" — laczenie po nazwie zgubiloby te pare, a przy innych
   pozycjach skleiloby dwa rozne produkty o podobnej nazwie.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import product

from selectolax.parser import HTMLParser, Node

#: Docelowy format numeru katalogowego: 2 litery prefiksu producenta + 5 cyfr.
SKU_RE = re.compile(r"^[A-Z]{2}-\d{5}$")

#: Ksztalt numeru PRZED naprawa: prefiks juz musi byc poprawny (patrz `resolve_sku`),
#: czesc numeryczna ma 5 znakow, ale niekoniecznie samych cyfr.
#: Prefiks dopuszczamy w dowolnej wielkosci liter i podnosimy do wersalikow —
#: to nazwa producenta, wiec 'no-10316' i 'NO-10316' to ten sam numer. Czesci
#: numerycznej NIE ruszamy, bo tam wielkosc litery jest przedmiotem naprawy.
RAW_SKU_RE = re.compile(r"^([A-Za-z]{2})-(.{5})$")

#: Znaki mylone wizualnie -> cyfry, na ktore mogly zostac zle przepisane/rozpoznane.
#: Wartosc jest krotka, a nie pojedynczym znakiem, bo jeden glif potrafi byc
#: niejednoznaczny (rozne silniki OCR czytaja go rozne); `resolve_sku` musi umiec
#: taka niejednoznacznosc wykryc i odmowic naprawy, zamiast wybrac pierwszy wariant.
#: Klucze sa MALYMI literami, a wyszukiwanie idzie po `char.lower()`. Powod: czesc
#: numeryczna numeru katalogowego sklada sie wylacznie z cyfr, wiec litera jest tam
#: zawsze bledem, a jej wielkosc nie niesie zadnej informacji o zamierzonej cyfrze.
#: Wersja rozrozniajaca wielkosc liter naprawiala 'NO-103l6', ale nie 'NO-103L6' —
#: te sama literowke od tego samego czlowieka, tylko z wcisnietym Shiftem.
CONFUSABLE_DIGITS: dict[str, tuple[str, ...]] = {
    "l": ("1",),
    "i": ("1",),
    "o": ("0",),
    "s": ("5",),
    "b": ("8",),
    "z": ("2",),
    "g": ("9",),
    "q": ("9",),
}

#: Etykiety z `ul.specs` -> pola karty. Porownujemy po casefold, bo etykieta
#: pochodzi z HTML redagowanego recznie i wielkosc liter nie jest gwarantowana.
_SPEC_LABELS: dict[str, str] = {
    "przechowywanie": "storage",
    "zastosowania": "applications",
}


@dataclass(frozen=True)
class ManufacturerCard:
    """Jedna karta ze snapshotu — dokladnie tyle, ile udalo sie odczytac.

    Frozen, bo karta jest odczytem ze zrodla: wzbogacanie i decyzje o dopasowaniu
    dziela sie osobno, a surowy odczyt ma zostac nienaruszony do audytu.
    """

    sku_raw: str
    name: str | None
    description: str | None
    storage: str | None
    applications: str | None


def parse_snapshot(html: str) -> list[ManufacturerCard]:
    """Zwraca karty produktow w kolejnosci wystepowania w dokumencie.

    Zadne pole poza `sku_raw` nie jest wymagane. Karta bez `data-sku` jest
    pomijana, bo laczymy wylacznie po numerze katalogowym — bez niego nie ma czym
    mergowac, a zgadywanie po nazwie jest dokladnie tym, czego chcemy uniknac.
    """
    tree = HTMLParser(html)
    cards: list[ManufacturerCard] = []

    for node in tree.css("div.product-card"):
        sku_raw = (node.attributes.get("data-sku") or "").strip()
        if not sku_raw:
            continue

        storage, applications = _parse_specs(node)
        cards.append(
            ManufacturerCard(
                sku_raw=sku_raw,
                name=_text_of(node, "h2.product-name"),
                description=_text_of(node, "p.product-desc"),
                storage=storage,
                applications=applications,
            )
        )

    return cards


def resolve_sku(sku_raw: str, known_skus: set[str]) -> tuple[str | None, str, str]:
    """Dopasowuje numer ze snapshotu do numeru z katalogu.

    Zwraca `(sku_resolved | None, match_type, notatka)`, gdzie match_type to
    'exact' | 'repaired_typo' | 'unmatched'. Notatka jest czytelna dla czlowieka,
    bo kazde automatyczne "poprawienie" cudzych danych musi dac sie pozniej
    obronic przy reklamacji.

    DLACZEGO NIE OGOLNY FUZZY MATCHING (np. Levenshtein <= 1/2):
    numery katalogowe w tym katalogu roznia sie miedzy soba o jedna cyfre
    (NO-10309, NO-10316, NO-10325 to trzy rozne, realnie istniejace produkty).
    Fuzzy match o dystansie 1 dopasowalby wiec praktycznie kazdy numer do kilku
    sasiadow i — po wybraniu "najlepszego" — cicho podmienilby produkt na inny,
    ISTNIEJACY. Taki blad jest gorszy niz brak dopasowania: nie zglasza sie
    niczym, a konczy sie wyslaniem klientowi zlego towaru.

    Dlatego naprawa jest zawezona do modelu konkretnej przyczyny bledu (OCR /
    przepisanie numeru ze strony producenta): podmieniamy wylacznie znaki mylone
    wizualnie (l/i->1, o->0, s->5, b->8, z->2, g/q->9, bez wzgledu na wielkosc
    litery — czesc numeryczna sklada sie z samych cyfr, wiec litera jest tam
    zawsze bledem) i wylacznie w czesci numerycznej. Do tego wymagamy JEDNOZNACZNOSCI — jesli po naprawie
    pasuje wiecej niz jeden numer z katalogu, zostawiamy pozycje nierozstrzygnieta.
    Prefiks producenta (2 litery przed myslnikiem) nie jest naprawiany w ogole,
    bo koduje producenta: pomylka na prefiksie przypisalaby produkt do cudzej
    oferty, a to blad kategorii ciezszy niz zly numer u wlasciwego producenta.
    """
    sku = sku_raw.strip()
    shape = RAW_SKU_RE.match(sku)
    if shape is not None:
        # Prefiks ujednolicamy PRZED sprawdzeniem trafienia wprost, inaczej
        # 'no-10316' poszloby sciezka naprawy i zostalo opisane jako literowka,
        # choc jest to po prostu ten sam numer napisany malymi literami.
        sku = f"{shape.group(1).upper()}-{shape.group(2)}"

    # 1. Trafienie wprost — zaden domysl nie jest potrzebny ani dozwolony.
    if sku in known_skus:
        return sku, "exact", f"Numer '{sku}' wystepuje w katalogu wprost."

    if shape is None:
        return (
            None,
            "unmatched",
            f"Numer '{sku}' nie ma ksztaltu XX-NNNNN (2 wielkie litery prefiksu "
            f"producenta + 5 znakow czesci numerycznej), wiec nie probujemy naprawy: "
            f"prefiksu nie poprawiamy z zasady, a innej dlugosci numeru nie umiemy "
            f"wyjasnic pomyleniem znakow.",
        )

    # Prefiks podnosimy do wersalikow (to nazwa producenta), czesc numeryczna zostaje
    # doslownie — to ona jest przedmiotem naprawy.
    prefix, raw_digits = shape.group(1).upper(), shape.group(2)

    # 2. Naprawa ograniczona do czesci numerycznej i do znakow mylonych wizualnie.
    candidates = _repair_candidates(prefix, raw_digits)
    matches = sorted(candidates & known_skus)

    if len(matches) == 1:
        resolved = matches[0]
        swaps = _describe_swaps(raw_digits, resolved.split("-", 1)[1])
        return (
            resolved,
            "repaired_typo",
            f"Literowka w czesci numerycznej: {swaps}. '{sku}' -> '{resolved}'. "
            f"Naprawa dotyczy tylko znakow mylonych wizualnie, prefiks '{prefix}' "
            f"zostal nietkniety, a po naprawie pasuje dokladnie jeden numer z katalogu.",
        )

    if len(matches) > 1:
        return (
            None,
            "unmatched",
            f"Naprawa numeru '{sku}' jest niejednoznaczna — pasuja: {', '.join(matches)}. "
            f"Swiadomie nie wybieramy zadnego kandydata, bo zgadniecie przypisaloby "
            f"opis producenta do niewlasciwego produktu.",
        )

    # O tresci notatki decyduje to, czy w numerze BYLY znaki mylone wizualnie —
    # a nie liczba wygenerowanych kandydatow. Te dwie rzeczy sie rozjezdzaja:
    # dla 'NO-1O5O0' obie litery 'O' sa mylone wizualnie, ale wariant bez zmian
    # odpada na SKU_RE, wiec kandydat zostaje jeden i notatka twierdzilaby
    # nieprawde, ze literowek nie bylo.
    swapped = [char for char in raw_digits if char.lower() in CONFUSABLE_DIGITS]
    if not swapped:
        return (
            None,
            "unmatched",
            f"Brak pary w katalogu dla '{sku}'. Czesc numeryczna nie zawiera znakow "
            f"mylonych wizualnie, wiec nie ma tu literowki do naprawienia — to pozycja "
            f"spoza katalogu (nowosc albo produkt wycofywany).",
        )

    return (
        None,
        "unmatched",
        f"Brak pary w katalogu dla '{sku}'. Sprawdzono {len(candidates)} wariantow "
        f"po podmianie znakow mylonych wizualnie — zaden nie wystepuje w katalogu, "
        f"wiec to nie jest literowka w znanym nam numerze.",
    )


def _repair_candidates(prefix: str, raw_digits: str) -> set[str]:
    """Wszystkie numery, ktore mogly zostac zapisane jako `prefix-raw_digits`.

    Kazdy znak jest albo zostawiony, albo podmieniony na cyfre wizualnie do niego
    podobna — iloczyn kartezjanski po pozycjach, wiec obsluzone sa tez dwie
    literowki w jednym numerze. Odrzucamy warianty, ktore nadal nie sa poprawnym
    SKU, bo tylko takie moga cokolwiek trafic w katalogu.
    """
    per_position = [
        sorted({char, *CONFUSABLE_DIGITS.get(char.lower(), ())}) for char in raw_digits
    ]

    candidates: set[str] = set()
    for combo in product(*per_position):
        candidate = f"{prefix}-{''.join(combo)}"
        if SKU_RE.match(candidate):
            candidates.add(candidate)
    return candidates


def _describe_swaps(raw_digits: str, fixed_digits: str) -> str:
    """Opis 'co na co' — notatka ma pozwolic czlowiekowi zweryfikowac decyzje."""
    swaps = [
        f"'{before}' -> '{after}' na pozycji {position}"
        for position, (before, after) in enumerate(zip(raw_digits, fixed_digits), start=1)
        if before != after
    ]
    return "; ".join(swaps) if swaps else "brak zmian"


def _parse_specs(card: Node) -> tuple[str | None, str | None]:
    """Wyciaga `Przechowywanie` / `Zastosowania` z `ul.specs`.

    Brak `ul.specs`, brak jednego z `li` albo `li` bez dwukropka to normalne
    przypadki tego snapshotu — kazdy z nich konczy sie None, bez wyjatku.
    Przy powtorzonej etykiecie wygrywa pierwsze wystapienie (kolejnosc dokumentu
    to kolejnosc redakcyjna, a nadpisywanie gubiloby wersje pierwotna).
    """
    values: dict[str, str] = {}

    for item in card.css("ul.specs li"):
        text = _collapse(item.text())
        if not text or ":" not in text:
            continue
        label, _, value = text.partition(":")
        field = _SPEC_LABELS.get(label.strip().casefold())
        value = value.strip()
        if field is None or not value or field in values:
            continue
        values[field] = value

    return values.get("storage"), values.get("applications")


def _text_of(card: Node, selector: str) -> str | None:
    node = card.css_first(selector)
    return _collapse(node.text()) if node is not None else None


def _collapse(raw: str | None) -> str | None:
    """Zwija biale znaki do pojedynczych spacji.

    HTML jest zrodlem wciec i lamania linii, ktore nic nie znacza; bez zwijania
    ten sam opis mialby rozna postac zaleznie od formatowania strony, co psuloby
    zarowno porownania, jak i pozniejszy tekst do embeddingu.
    """
    if raw is None:
        return None
    collapsed = " ".join(raw.split())
    return collapsed or None

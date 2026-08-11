"""Testy normalizatora — tabelaryczne, bez bazy danych.

Punkt odniesienia sa warianty faktycznie wystepujace w `dane/katalog_probka.csv`
(15 formatow opakowania, 5 formatow ceny, 20 wariantow kategorii). Kazdy z nich
ma tu wlasny przypadek, zeby regres w dowolnym z nich byl widoczny z nazwy testu,
a nie tylko z licznika porazek. Reszta to przypadki brzegowe: puste, None, smieci.
"""

from decimal import Decimal

import pytest

from harvester.normalize import (
    CANONICAL_CATEGORIES,
    CATEGORY_MAP,
    canonical_unit,
    clean_text,
    infer_missing_categories,
    normalize_category,
    normalize_sku,
    parse_attributes,
    pack_unit_note,
    parse_pack,
    parse_price,
)

# --- cena ------------------------------------------------------------------

# 4 niepuste formaty z probki + puste; do tego zaokraglenie do groszy.
PRICE_CASES = [
    ("bez waluty", "3974", Decimal("3974.00")),
    ("sufiks zl", "3974 zl", Decimal("3974.00")),
    ("sufiks PLN", "3974 PLN", Decimal("3974.00")),
    ("przecinek dziesietny", "2337,00", Decimal("2337.00")),
    ("przecinek z groszami", "2337,50", Decimal("2337.50")),
]


@pytest.mark.parametrize(
    "label, raw, expected", PRICE_CASES, ids=[c[0] for c in PRICE_CASES]
)
def test_parse_price_formaty(label: str, raw: str, expected: Decimal) -> None:
    value, notes = parse_price(raw)
    assert value == expected
    assert notes == []
    # Numeric(10, 2) w bazie — chcemy dokladnie 2 miejsca, nie "3974".
    assert value is not None and value.as_tuple().exponent == -2


@pytest.mark.parametrize("raw", ["", "   ", None], ids=["puste", "spacje", "None"])
def test_parse_price_brak(raw: str | None) -> None:
    assert parse_price(raw) == (None, ["price_missing"])


@pytest.mark.parametrize(
    "raw",
    ["b/d", "3974 EUR", "1.234", "-500", "3974,555"],
    ids=["tekst", "obca waluta", "kropka jako tysiace", "ujemna", "trzy cyfry po przecinku"],
)
def test_parse_price_nieparsowalne(raw: str) -> None:
    """Nieznany zapis ma dac None + notatke, a NIE liczbe zgadnieta na sile.

    `3974 EUR` jest tu najwazniejszy: cichy zapis 3974 do `price_pln` bylby
    bledem merytorycznym, nie kosmetycznym.
    """
    value, notes = parse_price(raw)
    assert value is None
    assert notes == [f"price_unparsable: {raw}"]


def test_parse_price_zaokragla_do_groszy() -> None:
    assert parse_price("10,5")[0] == Decimal("10.50")


# --- opakowanie ------------------------------------------------------------

# Wszystkie 15 wariantow zapisu obecnych w CSV, po jednym przypadku na wariant.
PACK_CASES = [
    ("# szt", "50 szt", 50, "szt"),
    ("#szt", "50szt", 50, "szt"),
    ("# szt.", "50 szt.", 50, "szt."),
    ("x#", "x50", 50, "x"),
    ("#-pack", "50-pack", 50, "pack"),
    ("# rxn", "50 rxn", 50, "rxn"),
    ("# reactions", "50 reactions", 50, "reactions"),
    ("# test.", "50 test.", 50, "test."),
    ("# kg", "50 kg", 50, "kg"),
    ("# l", "50 l", 50, "l"),
    ("# g", "50 g", 50, "g"),
    ("# ml", "50 ml", 50, "ml"),
    ("# op", "50 op", 50, "op"),
    ("# -", "50 -", 50, None),
    ("#", "50", 50, None),
]


@pytest.mark.parametrize(
    "label, raw, size, unit", PACK_CASES, ids=[c[0] for c in PACK_CASES]
)
def test_parse_pack_wszystkie_formaty(
    label: str, raw: str, size: int, unit: str | None
) -> None:
    got_size, got_unit, _ = parse_pack(raw)
    assert got_size == size
    assert got_unit == unit


def test_parse_pack_liczba_jest_zawsze_wyciagana() -> None:
    """Liczba to jedyna wiarygodna informacja — musi byc dla kazdego z 15 zapisow."""
    assert all(parse_pack(raw)[0] == 50 for _, raw, _, _ in PACK_CASES)


@pytest.mark.parametrize(
    "raw, unit",
    [("50 kg", "kg"), ("100 l", "l"), ("5 g", "g"), ("250 ml", "ml")],
)
def test_parse_pack_nie_ocenia_jednostki_bez_kategorii(raw: str, unit: str) -> None:
    """Sam parser nie wie, czy jednostka jest sensowna — ocena wymaga kategorii.

    `25 l` chloroformu jest poprawne, `50 kg` probowek nie. Ta sama jednostka,
    dwie rozne oceny, wiec `parse_pack` zostawia ja bez komentarza.
    """
    size, got_unit, notes = parse_pack(raw)
    assert got_unit == unit
    assert size is not None
    assert not any(note.startswith("pack_unit_implausible") for note in notes)


@pytest.mark.parametrize(
    "unit, kategoria, flagowane",
    [
        ("l", "Odczynniki chemiczne", False),
        ("kg", "Odczynniki chemiczne", False),
        ("kg", "Plastik laboratoryjny", True),
        ("ml", "Aparatura pomiarowa", True),
        ("szt", "Plastik laboratoryjny", False),
        ("op", "Aparatura pomiarowa", False),
        ("kg", None, False),
    ],
)
def test_pack_unit_note_patrzy_na_kategorie(unit: str, kategoria: str | None, flagowane: bool) -> None:
    notes = pack_unit_note(unit, kategoria)
    assert bool(notes) is flagowane


@pytest.mark.parametrize("unit", ["szt", "szt.", "x", "pack", "rxn", "reactions", "test", "test."])
def test_canonical_unit_scala_rodzine_liczaca(unit: str) -> None:
    """Szesc zapisow tej samej rzeczy — bez tego wielkosci opakowan sa nieporownywalne."""
    assert canonical_unit(unit) == "szt"


@pytest.mark.parametrize("unit", ["kg", "g", "l", "ml"])
def test_canonical_unit_nie_rusza_mas_i_objetosci(unit: str) -> None:
    """`kg` i `l` to rozne wielkosci fizyczne — sprowadzenie ich do wspolnej postaci
    wymagaloby gestosci produktu, ktorej nie mamy."""
    assert canonical_unit(unit) == unit


@pytest.mark.parametrize("raw", ["50 -", "50"], ids=["kreska", "sama liczba"])
def test_parse_pack_brak_jednostki_daje_notatke(raw: str) -> None:
    size, unit, notes = parse_pack(raw)
    assert (size, unit) == (50, None)
    assert notes == ["pack_unit_absent"]


@pytest.mark.parametrize("raw", ["szt", "-", "b/d", "5.5 l"], ids=["sama jednostka", "kreska", "tekst", "ulamek"])
def test_parse_pack_nieparsowalne(raw: str) -> None:
    size, unit, notes = parse_pack(raw)
    assert (size, unit) == (None, None)
    assert notes == [f"pack_unparsable: {raw}"]


@pytest.mark.parametrize("raw", ["", "  ", None])
def test_parse_pack_puste(raw: str | None) -> None:
    assert parse_pack(raw) == (None, None, ["pack_missing"])


def test_parse_pack_jednostka_nie_jest_normalizowana() -> None:
    """`szt` i `szt.` NIE maja sie zlac w jedna wartosc — pole jest audytowe."""
    assert parse_pack("50 szt")[1] != parse_pack("50 szt.")[1]


# --- kategoria -------------------------------------------------------------


@pytest.mark.parametrize("raw, expected", sorted(CATEGORY_MAP.items()))
def test_normalize_category_kazdy_wariant_z_mapy(raw: str, expected: str) -> None:
    assert normalize_category(raw) == (expected, "mapped")


def test_category_map_pokrywa_wszystkie_warianty_ze_zrodla() -> None:
    """20 wariantow zapisu -> 5 kategorii kanonicznych. Bez sierot po prawej."""
    assert len(CATEGORY_MAP) == 20
    assert set(CATEGORY_MAP.values()) == set(CANONICAL_CATEGORIES)
    assert len(CANONICAL_CATEGORIES) == 5


@pytest.mark.parametrize(
    "raw",
    ["  pcr reagents  ", "PCR REAGENTS", "Pcr   Reagents"],
    ids=["biale znaki", "wielkie litery", "podwojna spacja"],
)
def test_normalize_category_odporna_na_zapis(raw: str) -> None:
    assert normalize_category(raw) == ("Odczynniki PCR", "mapped")


@pytest.mark.parametrize(
    "raw", ["", "   ", None, "Zupelnie nowa kategoria"],
    ids=["puste", "spacje", "None", "nieznana"],
)
def test_normalize_category_puste_i_nieznane(raw: str | None) -> None:
    assert normalize_category(raw) == (None, "unknown")


# --- uzupelnianie kategorii ------------------------------------------------


def _row(source_row: int, name: str, raw_category: str | None) -> dict:
    category, source = normalize_category(raw_category)
    return {
        "source_row": source_row,
        "name": name,
        "category": category,
        "category_source": source,
    }


def test_infer_uzupelnia_gdy_jeden_kandydat() -> None:
    """Warianty surowe sa rozne, ale kanonicznie to jedna kategoria -> uzupelniamy.

    To jest sedno podejscia sterowanego danymi: glosowanie idzie po kategoriach
    KANONICZNYCH, wiec `PCR reagents` i `PCR - odczynniki` licza sie jako jeden
    kandydat, a nie dwa sprzeczne.
    """
    rows = [
        _row(1, "Mix do PCR 2x", "PCR reagents"),
        _row(2, "Mix do PCR 2x", "PCR - odczynniki"),
        _row(3, "Mix do PCR 2x", ""),
    ]
    infer_missing_categories(rows)
    assert rows[2]["category"] == "Odczynniki PCR"
    assert rows[2]["category_source"] == "inferred_from_name"


def test_infer_zostawia_none_przy_niejednoznacznosci() -> None:
    rows = [
        _row(1, "Bufor uniwersalny", "PCR reagents"),
        _row(2, "Bufor uniwersalny", "Chemicals"),
        _row(3, "Bufor uniwersalny", ""),
    ]
    infer_missing_categories(rows)
    assert rows[2]["category"] is None
    assert rows[2]["category_source"] == "unknown"


def test_infer_zostawia_none_gdy_brak_kandydatow() -> None:
    rows = [_row(1, "Produkt widmo", "")]
    infer_missing_categories(rows)
    assert rows[0]["category"] is None
    assert rows[0]["category_source"] == "unknown"


def test_infer_nie_rusza_wierszy_z_kategoria() -> None:
    rows = [
        _row(1, "Agaroza do elektroforezy", "Chemicals"),
        _row(2, "Agaroza do elektroforezy", "Chemia laboratoryjna"),
    ]
    infer_missing_categories(rows)
    assert [r["category_source"] for r in rows] == ["mapped", "mapped"]


def test_infer_dopasowuje_nazwy_niezaleznie_od_zapisu() -> None:
    rows = [
        _row(1, "Etanol absolutny cz.d.a.", "Odczynniki"),
        _row(2, "  etanol   ABSOLUTNY cz.d.a. ", ""),
    ]
    infer_missing_categories(rows)
    assert rows[1]["category"] == "Odczynniki chemiczne"


def test_infer_dziala_in_place_i_nic_nie_zwraca() -> None:
    rows = [_row(1, "Kit do izolacji DNA z gleby", "Izolacja DNA"), _row(2, "Kit do izolacji DNA z gleby", "")]
    assert infer_missing_categories(rows) is None
    assert rows[1]["category"] == "Izolacja kwasow nukleinowych"


# --- SKU -------------------------------------------------------------------


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("PO-10022", "PO-10022"),
        ("  po-10022  ", "PO-10022"),
        ("no-10316", "NO-10316"),
    ],
)
def test_normalize_sku(raw: str, expected: str) -> None:
    assert normalize_sku(raw) == expected


def test_normalize_sku_nie_naprawia_literowki() -> None:
    """`NO-103l6` ma male `l` zamiast `1`. Naprawa nalezy do resolve_sku."""
    assert normalize_sku("NO-103l6") == "NO-103L6"


# --- clean_text ------------------------------------------------------------


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("  Mix do PCR 2x  ", "Mix do PCR 2x"),
        ("Mix   do\tPCR", "Mix do PCR"),
        ("Mix\u00a0do\u00a0PCR", "Mix do PCR"),
        ("", None),
        ("   ", None),
        (None, None),
    ],
    ids=["trim", "zwijanie", "twarda spacja", "puste", "spacje", "None"],
)
def test_clean_text(raw: str | None, expected: str | None) -> None:
    assert clean_text(raw) == expected


# --- atrybuty --------------------------------------------------------------

# Wszystkie 5 niepustych wariantow wystepujacych w kolumnie `atrybuty_dodatkowe`.
ATTRIBUTE_CASES = [
    ("temp. pokojowa", {"storage_ambient": True}),
    ("przechowywanie -20C", {"storage_temp_c": -20}),
    ("wymaga suchego lodu przy transporcie", {"dry_ice_required": True}),
    (
        "przechowywanie 4C, chronic przed swiatlem",
        {"storage_temp_c": 4, "light_sensitive": True},
    ),
    ("termin waznosci 12 mies. od daty produkcji", {"shelf_life_months": 12}),
]


@pytest.mark.parametrize("raw, expected", ATTRIBUTE_CASES, ids=[c[0][:24] for c in ATTRIBUTE_CASES])
def test_parse_attributes_warianty_ze_zrodla(raw: str, expected: dict) -> None:
    assert parse_attributes(raw) == expected


@pytest.mark.parametrize("raw", ["", "   ", None])
def test_parse_attributes_puste(raw: str | None) -> None:
    """Pusty dict, nie None — kolumna `attributes` jest JSONB NOT NULL."""
    assert parse_attributes(raw) == {}


def test_parse_attributes_nie_zgaduje_nieznanego() -> None:
    """Czego parser nie rozumie, tego nie interpretuje — odklada do wgladu.

    Oryginal i tak zostaje w `attributes_raw`, wiec nic nie ginie.
    """
    result = parse_attributes("wymaga suchego lodu przy transporcie, cos calkiem nowego")
    assert result["dry_ice_required"] is True
    assert result["unrecognized"] == ["cos calkiem nowego"]


def test_parse_attributes_bez_klucza_gdy_zrodlo_milczy() -> None:
    """Brak klucza znaczy 'zrodlo nic nie mowilo', a nie 'nie'.

    Dlatego nie wypelniamy dicta domyslnymi `False` — inaczej nie odroznisz
    produktu bez wymagan transportowych od produktu bez opisu.
    """
    assert "dry_ice_required" not in parse_attributes("temp. pokojowa")
    assert "unrecognized" not in parse_attributes("temp. pokojowa")


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("PRZECHOWYWANIE -20C", -20),
        ("przechowywanie  4  C", 4),
        ("przechowywanie +4C", 4),
    ],
    ids=["wielkie litery", "spacje", "plus"],
)
def test_parse_attributes_temperatura_odporna_na_zapis(raw: str, expected: int) -> None:
    assert parse_attributes(raw)["storage_temp_c"] == expected

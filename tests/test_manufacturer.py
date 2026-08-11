"""Testy mini-harvestera — na PRAWDZIWYCH plikach z `dane/`.

Swiadomie nie testujemy na wygodnym, wymyslonym HTML-u: cala wartosc tego modulu
polega na radzeniu sobie z konkretna niepelnoscia tego snapshotu (karty bez
`ul.specs`, karty z jednym `li`, literowka w SKU, pozycje bez pary w katalogu).
Sztuczne fragmenty HTML pojawiaja sie tylko tam, gdzie trzeba pokazac przypadek,
ktorego w dostarczonych danych nie ma.
"""

from __future__ import annotations

import csv
import re

import pytest

from harvester.config import settings
from harvester.manufacturer import (
    CONFUSABLE_DIGITS,
    ManufacturerCard,
    parse_snapshot,
    resolve_sku,
)

SKU_RE = re.compile(r"^[A-Z]{2}-\d{5}$")


@pytest.fixture(scope="module")
def cards() -> list[ManufacturerCard]:
    html = settings.manufacturer_html.read_text(encoding="utf-8")
    return parse_snapshot(html)


@pytest.fixture(scope="module")
def by_sku(cards: list[ManufacturerCard]) -> dict[str, ManufacturerCard]:
    return {card.sku_raw: card for card in cards}


@pytest.fixture(scope="module")
def known_skus() -> set[str]:
    """Numery katalogowe prosto z CSV — bez posrednictwa innych modulow.

    Test ma sprawdzac harvester, a nie normalizator katalogu, wiec czytamy plik
    stdlibowym csv. Dzieki temu przechodzi/nie przechodzi niezaleznie od tego,
    co dzieje sie rownolegle w `normalize.py`.
    """
    with settings.catalog_csv.open(encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))

    skus = {(row["nr_katalogowy"] or "").strip() for row in rows}
    return {sku for sku in skus if SKU_RE.match(sku)}


# --- parse_snapshot -------------------------------------------------------


def test_snapshot_ma_11_kart(cards: list[ManufacturerCard]) -> None:
    assert len(cards) == 11
    assert [card.sku_raw for card in cards][:2] == ["NO-10009", "NO-10091"]
    assert cards[-1].sku_raw == "NO-99999"


def test_kazda_karta_ma_sku_nazwe_i_opis(cards: list[ManufacturerCard]) -> None:
    for card in cards:
        assert card.sku_raw
        assert card.name
        assert card.description


@pytest.mark.parametrize("sku", ["NO-10110", "NO-103l6", "NO-99999"])
def test_karta_bez_ul_specs_daje_none(by_sku: dict[str, ManufacturerCard], sku: str) -> None:
    """Brak `ul.specs` to normalny przypadek, nie blad parsowania."""
    card = by_sku[sku]
    assert card.storage is None
    assert card.applications is None
    # ...ale reszta karty musi byc odczytana mimo braku specyfikacji.
    assert card.name and card.description


def test_karta_z_jednym_li_wypelnia_tylko_to_pole(by_sku: dict[str, ManufacturerCard]) -> None:
    tylko_zastosowania = by_sku["NO-10064"]
    assert tylko_zastosowania.storage is None
    assert tylko_zastosowania.applications == "genotypowanie, screening kolonii"

    tylko_przechowywanie = by_sku["NO-10024"]
    assert tylko_przechowywanie.storage == "temp. pokojowa"
    assert tylko_przechowywanie.applications is None


def test_obie_etykiety_sa_wyciagane_po_dwukropku(by_sku: dict[str, ManufacturerCard]) -> None:
    card = by_sku["NO-10091"]
    assert card.storage == "-20°C, unikać wielokrotnego rozmrażania"
    assert card.applications == "diagnostyka wirusowa, badania kliniczne"


def test_opis_ma_zwiniete_biale_znaki(by_sku: dict[str, ManufacturerCard]) -> None:
    """Wciecia z HTML nic nie znacza — bez zwijania ten sam opis mialby wiele postaci."""
    for card in by_sku.values():
        assert card.description is not None
        assert "\n" not in card.description
        assert "  " not in card.description
        assert card.description == card.description.strip()

    assert by_sku["NO-10110"].description == (
        "Mieszanina heksamerów losowych do inicjacji odwrotnej transkrypcji, "
        "niezależnie od sekwencji matrycy."
    )


def test_encje_html_sa_odkodowane(by_sku: dict[str, ManufacturerCard]) -> None:
    assert "(<200 nt)" in by_sku["NO-10048"].description


def test_nazwa_ze_snapshotu_moze_sie_roznic_od_katalogowej(
    by_sku: dict[str, ManufacturerCard],
) -> None:
    """Dowod z danych, dlaczego laczymy po SKU, a nie po nazwie."""
    assert by_sku["NO-10064"].name == "Mix PCR 2x Universal"  # w CSV: "Mix do PCR 2x"


def test_pusty_html_daje_pusta_liste() -> None:
    assert parse_snapshot("") == []
    assert parse_snapshot("<html><body><p>nic tu nie ma</p></body></html>") == []


def test_karta_bez_data_sku_jest_pomijana() -> None:
    """Bez numeru katalogowego nie ma czym mergowac — karta jest nieuzyteczna."""
    html = """
    <div class="product-card"><h2 class="product-name">Bez SKU</h2></div>
    <div class="product-card" data-sku="  "><h2 class="product-name">Puste SKU</h2></div>
    <div class="product-card" data-sku=" NO-10001 "><h2 class="product-name">Ok</h2></div>
    """
    parsed = parse_snapshot(html)
    assert [card.sku_raw for card in parsed] == ["NO-10001"]


def test_li_bez_dwukropka_i_nieznana_etykieta_sa_ignorowane() -> None:
    html = """
    <div class="product-card" data-sku="NO-10001">
      <ul class="specs">
        <li>Przechowywanie bez dwukropka</li>
        <li>Certyfikat: ISO 9001</li>
        <li>Przechowywanie:   </li>
        <li>Zastosowania: qPCR</li>
      </ul>
    </div>
    """
    card = parse_snapshot(html)[0]
    assert card.storage is None  # etykieta bez wartosci to brak danych, nie pusty string
    assert card.applications == "qPCR"
    assert card.name is None and card.description is None


def test_etykieta_jest_dopasowywana_bez_wzgledu_na_wielkosc_liter() -> None:
    html = """
    <div class="product-card" data-sku="NO-10001">
      <ul class="specs"><li>PRZECHOWYWANIE: -20 C</li></ul>
    </div>
    """
    assert parse_snapshot(html)[0].storage == "-20 C"


def test_przy_powtorzonej_etykiecie_wygrywa_pierwsza() -> None:
    html = """
    <div class="product-card" data-sku="NO-10001">
      <ul class="specs">
        <li>Przechowywanie: 4 C</li>
        <li>Przechowywanie: -20 C</li>
      </ul>
    </div>
    """
    assert parse_snapshot(html)[0].storage == "4 C"


# --- resolve_sku ----------------------------------------------------------


def test_dane_wejsciowe_sa_takie_jak_zakladamy(known_skus: set[str]) -> None:
    """Kotwica: reszta testow dopasowania ma sens tylko przy tych faktach o CSV."""
    assert "NO-10316" in known_skus  # cel naprawy literowki
    assert "NO-103l6" not in known_skus
    assert {"NO-10500", "NO-99999"} & known_skus == set()


EXACT_SKUS = [
    "NO-10009",
    "NO-10091",
    "NO-10064",
    "NO-10024",
    "NO-10120",
    "NO-10048",
    "NO-10110",
    "NO-10246",
]


@pytest.mark.parametrize("sku", EXACT_SKUS)
def test_trafienie_wprost(sku: str, known_skus: set[str]) -> None:
    resolved, match_type, note = resolve_sku(sku, known_skus)
    assert (resolved, match_type) == (sku, "exact")
    assert note


def test_literowka_l_zamiast_jedynki_jest_naprawiana(known_skus: set[str]) -> None:
    resolved, match_type, note = resolve_sku("NO-103l6", known_skus)
    assert resolved == "NO-10316"
    assert match_type == "repaired_typo"
    # Notatka musi mowic, co na co zamieniono — inaczej nie da sie tego zweryfikowac.
    assert "'l' -> '1'" in note
    assert "NO-103l6" in note and "NO-10316" in note


@pytest.mark.parametrize("sku", ["NO-10500", "NO-99999"])
def test_pozycje_bez_pary_w_katalogu(sku: str, known_skus: set[str]) -> None:
    resolved, match_type, note = resolve_sku(sku, known_skus)
    assert resolved is None
    assert match_type == "unmatched"
    assert note


def test_rozklad_dopasowan_na_calym_snapshocie(
    cards: list[ManufacturerCard], known_skus: set[str]
) -> None:
    """Test integracyjny: 8 exact + 1 naprawiona literowka + 2 bez pary."""
    results = [resolve_sku(card.sku_raw, known_skus) for card in cards]
    types = [match_type for _, match_type, _ in results]

    assert types.count("exact") == 8
    assert types.count("repaired_typo") == 1
    assert types.count("unmatched") == 2
    assert all(note for _, _, note in results)

    resolved = {card.sku_raw: sku for card, (sku, _, _) in zip(cards, results)}
    assert resolved["NO-103l6"] == "NO-10316"
    assert resolved["NO-10500"] is None and resolved["NO-99999"] is None
    # Kazde rozstrzygniete SKU faktycznie istnieje w katalogu — zadnych wymyslonych numerow.
    assert {sku for sku in resolved.values() if sku} <= known_skus


def test_niejednoznaczny_kandydat_daje_unmatched(monkeypatch: pytest.MonkeyPatch) -> None:
    """Gdy naprawa daje wiecej niz jednego kandydata, odmawiamy wyboru.

    W dostarczonych danych taki przypadek nie wystepuje, bo kazdy znak z mapy ma
    dzis dokladnie jedna cyfre docelowa. To jednak wlasciwosc mapy, a nie
    algorytmu — dlatego symulujemy glif czytany niejednoznacznie ('s' jako 5 albo
    8) i sprawdzamy, ze straznik jednoznacznosci dziala.
    """
    monkeypatch.setitem(CONFUSABLE_DIGITS, "s", ("5", "8"))
    znane = {"PO-12345", "PO-12348"}

    resolved, match_type, note = resolve_sku("PO-1234s", znane)

    assert resolved is None
    assert match_type == "unmatched"
    assert "PO-12345" in note and "PO-12348" in note


def test_jednoznaczny_kandydat_przechodzi_mimo_wielu_wariantow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Kontrola do testu wyzej: sama wielosc wariantow nie blokuje naprawy."""
    monkeypatch.setitem(CONFUSABLE_DIGITS, "s", ("5", "8"))

    resolved, match_type, _ = resolve_sku("PO-1234s", {"PO-12348"})

    assert (resolved, match_type) == ("PO-12348", "repaired_typo")


def test_prefiks_producenta_nie_jest_naprawiany() -> None:
    """Pomylka na prefiksie przypisalaby produkt do cudzej oferty — nie zgadujemy."""
    znane = {"NO-10316"}

    # '0' zamiast 'O' w prefiksie: ksztalt sie nie zgadza, wiec zadnej naprawy.
    resolved, match_type, _ = resolve_sku("N0-10316", znane)
    assert (resolved, match_type) == (None, "unmatched")

    # Poprawna czesc numeryczna, ale prefiks innego producenta — nadal brak dopasowania.
    resolved, match_type, _ = resolve_sku("ME-103l6", znane)
    assert (resolved, match_type) == (None, "unmatched")

    # Literowka w prefiksie nie jest naprawiana nawet wtedy, gdy jest "oczywista".
    resolved, match_type, _ = resolve_sku("NO-103l6", znane)
    assert (resolved, match_type) == ("NO-10316", "repaired_typo")


@pytest.mark.parametrize("sku", ["", "   ", "NOTASKU", "NO-1031", "NO-103166", "10316", "NO_10316"])
def test_numery_o_zlym_ksztalcie_sa_unmatched(sku: str) -> None:
    resolved, match_type, note = resolve_sku(sku, {"NO-10316"})
    assert (resolved, match_type) == (None, "unmatched")
    assert note


def test_biale_znaki_wokol_sku_nie_psuja_trafienia() -> None:
    """Scraper potrafi zostawic spacje w atrybucie — to nie jest literowka."""
    assert resolve_sku("  NO-10316 ", {"NO-10316"})[:2] == ("NO-10316", "exact")


def test_resolve_sku_nie_modyfikuje_zbioru_znanych_skus() -> None:
    znane = {"NO-10316"}
    resolve_sku("NO-103l6", znane)
    resolve_sku("NO-99999", znane)
    assert znane == {"NO-10316"}


def test_dwie_literowki_w_jednym_numerze_tez_sa_naprawiane() -> None:
    """Model bledu (przepisywanie recznie) nie ogranicza sie do jednego znaku."""
    resolved, match_type, note = resolve_sku("NO-1O3l6", {"NO-10316"})
    assert (resolved, match_type) == ("NO-10316", "repaired_typo")
    assert "'O' -> '0'" in note and "'l' -> '1'" in note


def test_naprawa_nie_wymysla_numerow_spoza_katalogu() -> None:
    """Poprawny ksztalt po naprawie nie wystarcza — numer musi istniec w katalogu."""
    resolved, match_type, _ = resolve_sku("NO-1O3l6", {"NO-10001"})
    assert (resolved, match_type) == (None, "unmatched")

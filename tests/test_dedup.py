"""Testy deduplikacji — syntetyczne przypadki obu regul + kontrola na realnym CSV."""

from __future__ import annotations

import csv
import re
from decimal import Decimal

import pytest

from harvester.config import settings
from harvester.dedup import DedupDecision, resolve_duplicates


def make_row(
    source_row: int,
    sku: str,
    *,
    name: str = "Bufor PCR 10x",
    manufacturer: str = "PolyLab Systems",
    category: str | None = "Odczynniki PCR",
    pack_size: int | None = 50,
    pack_unit_raw: str | None = "rxn",
    price_pln: Decimal | None = Decimal("100.00"),
    attributes: dict | None = None,
    completeness: int = 7,
) -> dict:
    """Wiersz w formacie, jaki `ingest` podaje do `resolve_duplicates`."""
    return {
        "source_row": source_row,
        "sku": sku,
        "name": name,
        "manufacturer": manufacturer,
        "category": category,
        "pack_size": pack_size,
        "pack_unit_raw": pack_unit_raw,
        "price_pln": price_pln,
        "attributes": attributes if attributes is not None else {},
        "completeness": completeness,
    }


def by_row(decisions: list[DedupDecision]) -> dict[int, DedupDecision]:
    return {decision.source_row: decision for decision in decisions}


# --------------------------------------------------------------------------
# Wiersz zwykly
# --------------------------------------------------------------------------


def test_zwykly_wiersz_jest_kanoniczny_bez_uzasadnienia() -> None:
    decisions = resolve_duplicates([make_row(1, "PO-10001")])

    assert decisions == [
        DedupDecision(
            source_row=1,
            sku="PO-10001",
            canonical_sku="PO-10001",
            is_canonical=True,
            reason=None,
            confidence=None,
        )
    ]


# --------------------------------------------------------------------------
# REGULA 1: duplikat dokladny
# --------------------------------------------------------------------------


def test_duplikat_dokladny_wygrywa_najwyzsza_kompletnosc() -> None:
    rows = [
        make_row(1, "PO-10022", completeness=6, attributes={}),
        make_row(9, "PO-10022", completeness=7, attributes={"uwagi": "suchy lod"}),
    ]

    decisions = by_row(resolve_duplicates(rows))

    assert decisions[9].is_canonical is True
    assert decisions[9].reason is None
    assert decisions[1].is_canonical is False
    assert decisions[1].canonical_sku == "PO-10022"
    assert decisions[1].reason == "exact_duplicate_sku"
    assert decisions[1].confidence == 1.0


def test_duplikat_dokladny_remis_rozstrzyga_najnizszy_source_row() -> None:
    rows = [
        make_row(30, "CH-10160", completeness=5),
        make_row(12, "CH-10160", completeness=5),
        make_row(77, "CH-10160", completeness=5),
    ]

    decisions = by_row(resolve_duplicates(rows))

    assert decisions[12].is_canonical is True
    assert [source_row for source_row, d in decisions.items() if not d.is_canonical] == [30, 77]
    assert all(d.canonical_sku == "CH-10160" for d in decisions.values())


def test_zaden_wiersz_nie_jest_usuwany() -> None:
    rows = [make_row(i, "ME-10297", completeness=i) for i in range(1, 6)]

    decisions = resolve_duplicates(rows)

    assert len(decisions) == len(rows)
    assert sorted(d.source_row for d in decisions) == [1, 2, 3, 4, 5]
    assert sum(d.is_canonical for d in decisions) == 1


# --------------------------------------------------------------------------
# REGULA 2: near-duplicate z sufiksem
# --------------------------------------------------------------------------


@pytest.mark.parametrize("variant_sku,base_sku", [("PO-10093A", "PO-10093"), ("BI-10220-1", "BI-10220")])
def test_sufiks_z_baza_i_zgodnymi_polami_jest_scalany(variant_sku: str, base_sku: str) -> None:
    rows = [
        make_row(43, base_sku, name="Master Mix do RT-PCR", price_pln=Decimal("3399")),
        make_row(149, variant_sku, name="Master Mix do RT-PCR", price_pln=Decimal("3399.00")),
    ]

    decisions = by_row(resolve_duplicates(rows))

    assert decisions[43].is_canonical is True
    assert decisions[43].reason is None
    assert decisions[149].is_canonical is False
    assert decisions[149].canonical_sku == base_sku
    assert decisions[149].reason == "suffix_variant: zgodne name+manufacturer+price+pack"
    assert decisions[149].confidence == 1.0


def test_sufiks_ale_pola_sie_roznia_zostaje_kanoniczny() -> None:
    """Rozne opakowanie i cena => prawdopodobnie realny wariant produktu, nie duplikat."""
    rows = [
        make_row(10, "CH-10248", pack_size=10, price_pln=Decimal("3040")),
        make_row(20, "CH-10248A", pack_size=50, price_pln=Decimal("9000")),
    ]

    decisions = by_row(resolve_duplicates(rows))

    assert decisions[20].is_canonical is True
    assert decisions[20].canonical_sku == "CH-10248A"
    assert decisions[20].reason == "suffix_variant_kept: rozni sie price_pln, pack_size"
    assert decisions[20].confidence == 0.5


def test_sufiks_z_jednym_roznym_polem_ma_confidence_075() -> None:
    rows = [
        make_row(1, "BI-10282"),
        make_row(2, "BI-10282-1", name="Etanol absolutny cz.d.a. HPLC"),
    ]

    decisions = by_row(resolve_duplicates(rows))

    assert decisions[2].is_canonical is True
    assert decisions[2].reason == "suffix_variant_kept: rozni sie name"
    assert decisions[2].confidence == 0.75


def test_roznica_tylko_w_wielkosci_liter_i_bialych_znakach_nie_blokuje_scalenia() -> None:
    rows = [
        make_row(1, "ME-10180", name="Waga analityczna"),
        make_row(2, "ME-10180A", name="  waga   ANALITYCZNA "),
    ]

    decisions = by_row(resolve_duplicates(rows))

    assert decisions[2].canonical_sku == "ME-10180"
    assert decisions[2].confidence == 1.0


def test_sufiks_bez_bazy_jest_zwyklym_produktem() -> None:
    rows = [make_row(5, "NO-10500A")]

    decisions = by_row(resolve_duplicates(rows))

    assert decisions[5].is_canonical is True
    assert decisions[5].canonical_sku == "NO-10500A"
    assert decisions[5].reason is None
    assert decisions[5].confidence is None


def test_kategoria_i_atrybuty_nie_blokuja_scalenia() -> None:
    """Pusta kategoria to brak danych, a nie dowod na inny produkt."""
    rows = [
        make_row(1, "PO-10014", category="Odczynniki PCR", attributes={"temp": "-20C"}),
        make_row(2, "PO-10014A", category=None, attributes={}),
    ]

    decisions = by_row(resolve_duplicates(rows))

    assert decisions[2].canonical_sku == "PO-10014"
    assert decisions[2].confidence == 1.0


# --------------------------------------------------------------------------
# Zlozenie obu regul i wlasnosci funkcji
# --------------------------------------------------------------------------


def test_duplikat_dokladny_wewnatrz_wariantu_z_sufiksem_wskazuje_na_baze() -> None:
    """Przegrana kopia wariantu ma wskazywac na finalny SKU kanoniczny, nie na wariant."""
    rows = [
        make_row(1, "BI-10099"),
        make_row(2, "BI-10099A", completeness=7),
        make_row(3, "BI-10099A", completeness=4),
    ]

    decisions = by_row(resolve_duplicates(rows))

    assert decisions[2].is_canonical is False
    assert decisions[2].canonical_sku == "BI-10099"
    assert decisions[3].is_canonical is False
    assert decisions[3].canonical_sku == "BI-10099"
    # Wiersz jest jednoczesnie powtorzeniem numeru i wariantem scalonym z baza —
    # uzasadnienie musi nazwac oba fakty, bo sama etykieta "exact_duplicate_sku"
    # obok canonical_sku wskazujacego na INNY numer czytalaby sie jak sprzecznosc.
    assert decisions[3].reason == "exact_duplicate_sku + suffix_variant scalony z BI-10099"


def test_funkcja_nie_modyfikuje_wejscia_i_jest_deterministyczna() -> None:
    rows = [
        make_row(3, "PO-10088", completeness=4),
        make_row(1, "PO-10088", completeness=6),
        make_row(2, "PO-10088A"),
    ]
    snapshot = [dict(row) for row in rows]

    first = resolve_duplicates(rows)
    second = resolve_duplicates(list(reversed(rows)))

    assert rows == snapshot
    assert first == second
    assert [d.source_row for d in first] == [1, 2, 3]


# --------------------------------------------------------------------------
# Kontrola na realnych danych
# --------------------------------------------------------------------------

PRICE_RE = re.compile(r"[-+]?\d[\d ]*(?:,\d+)?")
PACK_RE = re.compile(r"\d+")


def load_catalog_rows() -> list[dict]:
    """Minimalna wersja normalizacji — tyle, ile potrzeba do reguly dedup.

    Celowo nie importujemy `normalize`, zeby test dedupu padal wylacznie z powodu
    dedupu.
    """
    with settings.catalog_csv.open(encoding="utf-8-sig", newline="") as handle:
        raw_rows = list(csv.DictReader(handle))

    rows: list[dict] = []
    for index, raw in enumerate(raw_rows, start=1):
        price_match = PRICE_RE.search(raw["cena"] or "")
        pack_match = PACK_RE.search(raw["opakowanie"] or "")
        rows.append(
            {
                "source_row": index,
                "sku": (raw["nr_katalogowy"] or "").strip(),
                "name": (raw["nazwa"] or "").strip(),
                "manufacturer": (raw["producent"] or "").strip(),
                "category": (raw["kategoria"] or "").strip() or None,
                "pack_size": int(pack_match.group()) if pack_match else None,
                "pack_unit_raw": (raw["opakowanie"] or "").strip() or None,
                "price_pln": (
                    Decimal(price_match.group().replace(" ", "").replace(",", "."))
                    if price_match
                    else None
                ),
                "attributes": {"raw": raw["atrybuty_dodatkowe"]} if raw["atrybuty_dodatkowe"] else {},
                "completeness": sum(1 for value in raw.values() if (value or "").strip()),
            }
        )
    return rows


def test_realne_dane_daja_10_duplikatow_dokladnych_i_4_sufiksy() -> None:
    rows = load_catalog_rows()

    decisions = resolve_duplicates(rows)

    assert len(decisions) == len(rows) == 228

    exact = [d for d in decisions if d.reason == "exact_duplicate_sku"]
    suffix = [d for d in decisions if d.reason is not None and d.reason.startswith("suffix_variant")]

    assert len(exact) == 10
    assert len(suffix) == 4

    # Wszystkie 10 to pary — dokladnie jedna kopia kazdego SKU traci kanonicznosc.
    assert sorted(d.sku for d in exact) == sorted(
        [
            "PO-10022",
            "CH-10160",
            "CH-10021",
            "CH-10175",
            "ME-10297",
            "PO-10314",
            "PO-10014",
            "ME-10180",
            "PO-10088",
            "BI-10099",
        ]
    )

    # W tym katalogu wszystkie 4 warianty z sufiksem maja pola identyczne z baza,
    # wiec kazdy jest scalany (a nie zatrzymywany jako osobny produkt).
    assert {d.sku: d.canonical_sku for d in suffix} == {
        "PO-10093A": "PO-10093",
        "CH-10248A": "CH-10248",
        "BI-10220-1": "BI-10220",
        "BI-10282-1": "BI-10282",
    }
    assert all(d.is_canonical is False and d.confidence == 1.0 for d in suffix)


def test_realne_dane_kanoniczna_kopia_jest_najbardziej_kompletna() -> None:
    rows = load_catalog_rows()
    by_source_row = {row["source_row"]: row for row in rows}

    decisions = resolve_duplicates(rows)
    canonical_rows = {d.sku: by_source_row[d.source_row] for d in decisions if d.reason is None}

    for decision in (d for d in decisions if d.reason == "exact_duplicate_sku"):
        loser = by_source_row[decision.source_row]
        winner = canonical_rows[decision.sku]
        assert winner["completeness"] >= loser["completeness"]

    # Liczba unikalnych SKU kanonicznych = 228 - 10 kopii - 4 warianty.
    assert sum(1 for d in decisions if d.is_canonical) == 214

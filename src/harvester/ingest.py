"""Sklejenie pipeline'u: CSV -> normalizacja -> dedup -> baza, potem snapshot producenta.

Podzial odpowiedzialnosci: `normalize`/`dedup`/`manufacturer` sa czystymi funkcjami
bez dostepu do bazy, a ten modul jest jedynym miejscem, ktore wie o sesji i o tym,
w jakiej kolejnosci to wszystko odpalic. Dzieki temu logike normalizacji da sie
testowac bez Postgresa.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from harvester import dedup, manufacturer, normalize
from harvester.config import settings
from harvester.models import ManufacturerItem, Product

#: Kolumny pliku zrodlowego. Kompletnosc wiersza (0-7) liczymy wlasnie po nich —
#: dedup wybiera na jej podstawie, ktora z dwoch kopii tego samego SKU jest kanoniczna.
SOURCE_FIELDS: tuple[str, ...] = (
    "nazwa",
    "nr_katalogowy",
    "producent",
    "kategoria",
    "opakowanie",
    "cena",
    "atrybuty_dodatkowe",
)

_MANUFACTURER_SOURCE = "novagen_snapshot"


# --------------------------------------------------------------------------- #
# Katalog CSV
# --------------------------------------------------------------------------- #


def _read_catalog_rows(path: Path) -> list[dict[str, str | None]]:
    """Czyta CSV do listy slownikow.

    `newline=""` jest tu obowiazkowe: plik ma konce linii CRLF, a modul csv sam
    normalizuje je i sam obsluguje pola wielolinijkowe w cudzyslowach. Otwarcie
    pliku w trybie uniwersalnym rozjechaloby cytowane wartosci.
    `utf-8-sig` zdejmuje ewentualny BOM, ktory inaczej wszedlby do nazwy pierwszej
    kolumny i rozwalil dostep po kluczu "nazwa".
    """
    with path.open(newline="", encoding="utf-8-sig") as fh:
        return list(csv.DictReader(fh))


def _raw(row: dict[str, str | None], key: str) -> str:
    """Wartosc pola bez bialych znakow; brak kolumny i None traktujemy jak pusty string."""
    return (row.get(key) or "").strip()


def _keep_raw(row: dict[str, str | None], key: str) -> str | None:
    """Wartosc dokladnie taka, jak w pliku (kolumny `*_raw` sa sladem audytowym); puste -> NULL."""
    value = row.get(key)
    return value if (value or "").strip() else None


def _normalize_row(index: int, raw_row: dict[str, str | None]) -> dict[str, Any] | None:
    """Jeden wiersz CSV -> slownik w formacie oczekiwanym przez `dedup.resolve_duplicates`.

    Zwraca None, gdy wiersz nie ma numeru katalogowego — bez SKU nie da sie go ani
    zdeduplikowac, ani polaczyc ze snapshotem producenta, wiec nie ma czego wstawiac.
    """
    sku_raw = _raw(raw_row, "nr_katalogowy")
    if not sku_raw:
        return None

    notes: list[str] = []

    price_pln, price_notes = normalize.parse_price(_raw(raw_row, "cena"))
    notes.extend(price_notes)

    pack_size, pack_unit_raw, pack_notes = normalize.parse_pack(_raw(raw_row, "opakowanie"))
    notes.extend(pack_notes)

    category, category_source = normalize.normalize_category(_raw(raw_row, "kategoria"))

    name = normalize.clean_text(_raw(raw_row, "nazwa"))
    manufacturer_name = normalize.clean_text(_raw(raw_row, "producent"))

    return {
        "source_row": index,
        "sku": normalize.normalize_sku(sku_raw),
        # `name` i `manufacturer` sa NOT NULL w schemacie — clean_text zwraca None dla
        # pustego wejscia, wiec domykamy to pustym stringiem zamiast wywalac ingest.
        "name": name or "",
        "manufacturer": manufacturer_name or "",
        "category": category,
        "category_source": category_source,
        "pack_size": pack_size,
        "pack_unit_raw": pack_unit_raw,
        "price_pln": price_pln,
        "attributes": normalize.parse_attributes(_raw(raw_row, "atrybuty_dodatkowe")),
        "notes": notes,
        "completeness": sum(1 for field in SOURCE_FIELDS if _raw(raw_row, field)),
        # surowe wartosci lecace prosto do kolumn `*_raw`
        "name_raw": raw_row.get("nazwa") or "",
        "category_raw": _keep_raw(raw_row, "kategoria"),
        "pack_raw": _keep_raw(raw_row, "opakowanie"),
        "price_raw": _keep_raw(raw_row, "cena"),
        "attributes_raw": _keep_raw(raw_row, "atrybuty_dodatkowe"),
    }


def _apply_dedup_decisions(rows: list[dict[str, Any]]) -> None:
    """Przepisuje decyzje dedupu na wiersze (in-place), po `source_row`."""
    decisions = {decision.source_row: decision for decision in dedup.resolve_duplicates(rows)}
    for row in rows:
        decision = decisions.get(row["source_row"])
        if decision is None:
            # Awaryjnie: wiersz bez decyzji zostaje samodzielnym produktem. Lepiej zaladowac
            # go z adnotacja niz przerwac caly import przez luke w jednym module.
            row["canonical_sku"] = row["sku"]
            row["is_canonical"] = True
            row["dedup_reason"] = None
            row["dedup_confidence"] = None
            row["notes"].append("dedup_decision_missing")
            continue
        row["canonical_sku"] = decision.canonical_sku
        row["is_canonical"] = decision.is_canonical
        row["dedup_reason"] = decision.reason
        row["dedup_confidence"] = decision.confidence


def ingest_catalog(session: Session) -> dict[str, Any]:
    """Wczytuje katalog CSV do tabeli `products` i zwraca raport z importu.

    Import jest pelnym przeladowaniem: kasujemy zawartosc `products` i wstawiamy
    wszystko od nowa. Przy 230 wierszach inkrementalny upsert to zbedna zlozonosc
    (trzeba by wykrywac usuniete wiersze, wersjonowac klucz naturalny, ktory i tak
    nie jest unikalny) — pelne przeladowanie daje idempotencje za darmo: ten sam
    plik wejsciowy zawsze daje ten sam stan bazy.
    """
    raw_rows = _read_catalog_rows(settings.catalog_csv)

    rows: list[dict[str, Any]] = []
    skipped_no_sku = 0
    for index, raw_row in enumerate(raw_rows, start=1):
        row = _normalize_row(index, raw_row)
        if row is None:
            skipped_no_sku += 1
            continue
        rows.append(row)

    # Uzupelnienie pustych kategorii dziala na calym zbiorze naraz, bo zrodlem wiedzy
    # sa inne wiersze o tej samej nazwie produktu — pojedynczy wiersz nie wystarczy.
    normalize.infer_missing_categories(rows)

    # Notatke o kategorii dopisujemy dopiero po inferencji, zeby opisywala stan koncowy.
    # Tu tez, a nie w `parse_pack`, ocieniamy wiarygodnosc jednostki opakowania:
    # ta ocena wymaga kategorii, bo `25 l` jest poprawne dla chloroformu i bezsensowne
    # dla probowek. Wczesniejsza wersja flagowala kazde kg/g/l/ml niezaleznie od
    # produktu i produkowala 34 falszywe alarmy na odczynnikach chemicznych.
    for row in rows:
        if row["category_source"] == "inferred_from_name":
            row["notes"].append("category_inferred_from_name")
        elif row["category"] is None:
            row["notes"].append("category_unknown")

        row["pack_unit"] = normalize.canonical_unit(row["pack_unit_raw"])
        row["notes"].extend(normalize.pack_unit_note(row["pack_unit_raw"], row["category"]))

    _apply_dedup_decisions(rows)

    session.execute(delete(Product))
    session.add_all(
        Product(
            sku=row["sku"],
            source_row=row["source_row"],
            name_raw=row["name_raw"],
            category_raw=row["category_raw"],
            pack_raw=row["pack_raw"],
            price_raw=row["price_raw"],
            attributes_raw=row["attributes_raw"],
            name=row["name"],
            manufacturer=row["manufacturer"],
            category=row["category"],
            category_source=row["category_source"],
            pack_size=row["pack_size"],
            pack_unit_raw=row["pack_unit_raw"],
            pack_unit=row["pack_unit"],
            price_pln=row["price_pln"],
            attributes=row["attributes"],
            notes=row["notes"],
            canonical_sku=row["canonical_sku"],
            is_canonical=row["is_canonical"],
            dedup_reason=row["dedup_reason"],
            dedup_confidence=row["dedup_confidence"],
        )
        for row in rows
    )
    session.flush()

    report = {
        "rows_read": len(raw_rows),
        "rows_skipped_no_sku": skipped_no_sku,
        "products_inserted": len(rows),
        **_dedup_counters(rows),
        **_category_counters(rows),
        **_price_counters(rows),
    }
    return report


def _dedup_counters(rows: list[dict[str, Any]]) -> dict[str, int]:
    """Liczniki dedupu wyliczane ze struktury decyzji, nie z tresci uzasadnien.

    Liczymy po prefiksach uzasadnien, ktore sa czescia kontraktu `dedup` — a nie po
    ksztalcie numeru katalogowego. Poprzednia wersja uznawala za "wariant z sufiksem"
    kazde SKU niepasujace do `^[A-Z]{2}-\\d{5}$`, wiec zwykla literowka w numerze
    w pliku zrodlowym raportowala sie jako decyzja deduplikacyjna, ktorej nie bylo.
    """
    reasons = [r["dedup_reason"] or "" for r in rows]
    exact = sum(1 for reason in reasons if reason.startswith(dedup.REASON_EXACT_DUPLICATE))
    merged = sum(1 for reason in reasons if reason.startswith(dedup.REASON_SUFFIX_MERGED))
    kept = sum(1 for reason in reasons if reason.startswith(dedup.REASON_SUFFIX_KEPT))
    return {
        "canonical": sum(1 for r in rows if r["is_canonical"]),
        "exact_duplicates": exact,
        "suffix_variants_merged": merged,
        "suffix_variants_kept": kept,
    }


def _category_counters(rows: list[dict[str, Any]]) -> dict[str, int]:
    sources = [r["category_source"] for r in rows]
    return {
        "categories_mapped": sources.count("mapped"),
        "categories_inferred": sources.count("inferred_from_name"),
        "categories_unknown": sum(1 for r in rows if r["category"] is None),
    }


def _price_counters(rows: list[dict[str, Any]]) -> dict[str, int]:
    """Rozroznienie braku od bledu: puste pole to brak danych, niepuste bez wyniku to blad parsera.

    Liczymy po surowej wartosci, a nie po notatkach, zeby raport nie zalezal od
    dokladnego brzmienia komunikatow normalizatora.
    """
    missing = sum(1 for r in rows if r["price_pln"] is None and not r["price_raw"])
    unparsable = sum(1 for r in rows if r["price_pln"] is None and r["price_raw"])
    return {"price_missing": missing, "price_unparsable": unparsable}


# --------------------------------------------------------------------------- #
# Snapshot producenta
# --------------------------------------------------------------------------- #


def harvest_manufacturer(session: Session) -> dict[str, Any]:
    """Parsuje snapshot NovaGen i wzbogaca pasujace produkty.

    Laczymy po numerze katalogowym, nie po nazwie: NO-10064 nazywa sie w snapshocie
    "Mix PCR 2x Universal", a w katalogu "Mix do PCR 2x". Zrodlem prawdy dla danych
    handlowych (nazwa, cena, opakowanie) pozostaje CSV, a snapshot producenta wnosi
    tylko opis techniczny — dlatego `name` nie jest nadpisywane, a nazwa producenta
    laduje obok, w `mfr_name`.
    """
    html = settings.manufacturer_html.read_text(encoding="utf-8")
    cards = manufacturer.parse_snapshot(html)

    products = list(session.scalars(select(Product)))
    by_sku: dict[str, list[Product]] = defaultdict(list)
    for product in products:
        # Reset przed zapisem — komenda ma byc idempotentna takze wtedy, gdy poprzedni
        # przebieg dopasowal karte, ktorej juz w snapshocie nie ma.
        product.mfr_name = None
        product.mfr_description = None
        product.mfr_storage = None
        product.mfr_applications = None
        product.mfr_match_type = None
        by_sku[product.sku].append(product)

    # Zbior zawiera WSZYSTKIE SKU, takze niekanoniczne kopie — inaczej literowka
    # wskazujaca na duplikat nie mialaby sie do czego naprawic.
    known_skus = set(by_sku)

    session.execute(delete(ManufacturerItem))

    counters = {"exact": 0, "repaired_typo": 0, "unmatched": 0}
    enriched = 0

    for card in cards:
        sku_resolved, match_type, note = manufacturer.resolve_sku(card.sku_raw, known_skus)
        counters[match_type] = counters.get(match_type, 0) + 1

        # Kazda karta laduje w bazie, takze ta bez pary. Pozycja "spoza katalogu" to
        # informacja handlowa (nowy produkt / produkt wycofywany), a nie smiec do wyrzucenia.
        session.add(
            ManufacturerItem(
                source=_MANUFACTURER_SOURCE,
                sku_raw=card.sku_raw,
                sku_resolved=sku_resolved,
                name=card.name,
                description=card.description,
                storage=card.storage,
                applications=card.applications,
                match_type=match_type,
                match_note=note,
            )
        )

        if sku_resolved is None:
            continue

        # Wzbogacamy kazda kopie tego SKU, nie tylko kanoniczna: dane techniczne maja byc
        # kompletne niezaleznie od tego, ktory wiersz wygral deduplikacje.
        for product in by_sku.get(sku_resolved, []):
            product.mfr_name = card.name
            product.mfr_description = card.description
            product.mfr_storage = card.storage
            product.mfr_applications = card.applications
            product.mfr_match_type = match_type
            enriched += 1

    session.flush()

    return {
        "cards_parsed": len(cards),
        "matched_exact": counters.get("exact", 0),
        "matched_repaired": counters.get("repaired_typo", 0),
        "unmatched": counters.get("unmatched", 0),
        "products_enriched": enriched,
    }


# --------------------------------------------------------------------------- #
# Raport
# --------------------------------------------------------------------------- #


def build_report(session: Session) -> dict[str, Any]:
    """Stan bazy po imporcie — liczby plus konkretne decyzje, ktore za nimi stoja.

    Zadanie prosi o pokazanie "jak i dlaczego", wiec raport nie konczy sie na
    statystykach: wypisuje kazda decyzje deduplikacyjna z uzasadnieniem oraz kazda
    pozycje ze snapshotu, ktora nie zostala dopasowana.
    """
    products = list(session.scalars(select(Product)))
    items = list(session.scalars(select(ManufacturerItem)))

    by_manufacturer: dict[str, int] = defaultdict(int)
    by_category: dict[str, int] = defaultdict(int)
    for product in products:
        if product.is_canonical:
            by_manufacturer[product.manufacturer] += 1
            by_category[product.category or "(nieznana)"] += 1

    rows = [
        {
            "sku": p.sku,
            "canonical_sku": p.canonical_sku,
            "is_canonical": p.is_canonical,
            "dedup_reason": p.dedup_reason,
            "category": p.category,
            "category_source": p.category_source,
            "price_pln": p.price_pln,
            "price_raw": p.price_raw,
        }
        for p in products
    ]
    # Liczniki dziela definicje z importem, zeby raport z bazy zgadzal sie co do sztuki
    # z raportem wypisanym w chwili ladowania.
    counters = {
        **_dedup_counters(rows),
        **_category_counters(rows),
        **_price_counters(rows),
    }

    # Interesujace sa tylko wiersze, ktorych dedup dotknal — reszta to zwykle produkty.
    decisions = [
        {
            "source_row": p.source_row,
            "sku": p.sku,
            "canonical_sku": p.canonical_sku,
            "is_canonical": p.is_canonical,
            "name": p.name,
            "reason": p.dedup_reason,
            "confidence": p.dedup_confidence,
        }
        for p in products
        if p.dedup_reason is not None or not p.is_canonical or p.sku != p.canonical_sku
    ]
    decisions.sort(key=lambda d: (d["canonical_sku"], d["source_row"]))

    unmatched_items = [
        {"sku_raw": i.sku_raw, "name": i.name, "note": i.match_note}
        for i in items
        if i.match_type == "unmatched"
    ]
    repaired_items = [
        {"sku_raw": i.sku_raw, "sku_resolved": i.sku_resolved, "name": i.name, "note": i.match_note}
        for i in items
        if i.match_type == "repaired_typo"
    ]

    return {
        "products_total": len(products),
        **counters,
        "products_with_price": sum(1 for p in products if p.price_pln is not None),
        "products_with_pack_size": sum(1 for p in products if p.pack_size is not None),
        "products_enriched": sum(1 for p in products if p.mfr_match_type is not None),
        "products_indexed": sum(1 for p in products if p.embedding is not None),
        "by_manufacturer": dict(sorted(by_manufacturer.items())),
        "by_category": dict(sorted(by_category.items())),
        "manufacturer_cards": len(items),
        "matched_exact": sum(1 for i in items if i.match_type == "exact"),
        "matched_repaired": len(repaired_items),
        "unmatched": len(unmatched_items),
        "dedup_decisions": decisions,
        "repaired_items": repaired_items,
        "unmatched_items": unmatched_items,
    }


__all__ = ["ingest_catalog", "harvest_manufacturer", "build_report"]

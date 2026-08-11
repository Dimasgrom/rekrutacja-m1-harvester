"""Interfejs CLI — jedna podkomenda na etap pipeline'u plus `all` na pelny przebieg.

argparse zamiast Click/Typera: podkomend jest siedem i zadna nie potrzebuje niczego
poza flagami tekstowymi, wiec biblioteka standardowa zalatwia sprawe bez dokladania
zaleznosci do obrazu.

Wydruk jest plaskim tekstem — bez kolorow i ramek ASCII. Najczestszym odbiorca tego
outputu jest terminal recenzenta albo log z kontenera, a oba wolno psuja sekwencje
sterujace i ramki, ktore rozjezdzaja sie przy dlugich nazwach produktow.
"""

from __future__ import annotations

import argparse
import json
import sys
from decimal import Decimal
from typing import Any

from sqlalchemy.exc import OperationalError, ProgrammingError

from harvester import db

#: Czytelne etykiety kluczy raportu. Raporty z `ingest.py` sa slownikami licznikow —
#: tlumaczymy je tutaj, a nie u zrodla, zeby modul ETL nie zajmowal sie prezentacja.
#: Klucz bez wpisu wypisze sie po prostu pod wlasna nazwa, wiec dopisanie licznika
#: w `ingest.py` nie zepsuje CLI.
_LABELS: dict[str, str] = {
    "rows_read": "wierszy w pliku zrodlowym",
    "rows_skipped_no_sku": "pominietych (brak numeru katalogowego)",
    "products_inserted": "wstawionych produktow",
    "products_total": "produktow w bazie",
    "canonical": "rekordow kanonicznych",
    "exact_duplicates": "duplikatow dokladnych (ten sam SKU)",
    "suffix_variants_merged": "wariantow z sufiksem scalonych z baza",
    "suffix_variants_kept": "wariantow z sufiksem jako osobne produkty",
    "categories_mapped": "kategorii z mapowania",
    "categories_inferred": "kategorii odtworzonych z nazwy",
    "categories_unknown": "kategorii nierozpoznanych",
    "price_missing": "cen pustych w zrodle",
    "price_unparsable": "cen niemozliwych do sparsowania",
    "products_with_price": "produktow z cena",
    "products_with_pack_size": "produktow z wielkoscia opakowania",
    "products_indexed": "produktow w indeksie semantycznym",
    "cards_parsed": "kart w snapshocie producenta",
    "manufacturer_cards": "kart producenta w bazie",
    "matched_exact": "dopasowanych wprost po numerze katalogowym",
    "matched_repaired": "dopasowanych po naprawie literowki",
    "unmatched": "kart bez pary w katalogu",
    "products_enriched": "wzbogaconych rekordow produktow",
}

#: Szerokosc kolumny etykiety. Wyrownanie spacjami, nie ramkami — patrz docstring modulu.
_LABEL_WIDTH = 46


# --------------------------------------------------------------------------- #
# Pomocnicze formatowanie
# --------------------------------------------------------------------------- #


def _positive_int(value: str) -> int:
    """Typ argparse: odrzuca 0 i liczby ujemne juz na poziomie parsowania flag."""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError(f"oczekiwano liczby dodatniej, otrzymano {value}")
    return number


def _fmt_price(price: Decimal | None) -> str:
    """Cena zawsze z dwoma miejscami; brak ceny nazywamy wprost, nie zerem."""
    return f"{price:.2f} PLN" if price is not None else "brak ceny"


def _fmt_pack(size: int | None, unit: str | None) -> str:
    """Wielkosc opakowania razem z jednostka — sama liczba nie mowi nic."""
    if size is None:
        return "-"
    return f"{size} {unit}" if unit else str(size)


def _fmt_optional(value: object) -> str:
    return str(value) if value not in (None, "") else "-"


def _print_kv(label: str, value: object, indent: str = "  ") -> None:
    print(f"{indent}{label:<{_LABEL_WIDTH}}{value}")


def _print_counters(report: dict[str, Any]) -> None:
    """Wypisuje skalarne pozycje raportu; listy i slowniki maja wlasne sekcje."""
    for key, value in report.items():
        if isinstance(value, (list, dict)):
            continue
        _print_kv(_LABELS.get(key, key), value)


def _print_breakdown(title: str, mapping: dict[str, Any]) -> None:
    if not mapping:
        return
    print()
    print(title)
    for key, value in mapping.items():
        _print_kv(key, value)


def _print_report(title: str, report: dict[str, Any]) -> None:
    print(title)
    _print_counters(report)


# --------------------------------------------------------------------------- #
# Komendy
# --------------------------------------------------------------------------- #


def cmd_init_db(*, drop: bool) -> int:
    db.init_schema(drop=drop)
    print("Schemat gotowy" + (" (tabele odtworzone od zera)." if drop else "."))
    return 0


def cmd_ingest() -> int:
    # Import wewnatrz komendy: `ingest`, `index` i `search` ciagna za soba parser HTML
    # i runtime embeddingow (kilka sekund na starcie). `init-db` czy `--help` nie maja
    # powodu za to placic.
    from harvester import ingest

    with db.session_scope() as session:
        report = ingest.ingest_catalog(session)
    _print_report("Import katalogu CSV", report)
    # `ingest` przeladowuje tabele produktow w calosci, wiec kasuje przy okazji
    # wzbogacenie od producenta i wektory. Bez tego ostrzezenia wyszukiwarka po
    # samym `ingest` po cichu przestaje cokolwiek znajdowac.
    print(
        "\nUwaga: pelne przeladowanie skasowalo wzbogacenie i indeks semantyczny.\n"
        "Uruchom `harvester harvest` i `harvester index` (albo od razu `harvester all`)."
    )
    return 0


def cmd_harvest() -> int:
    from harvester import ingest

    with db.session_scope() as session:
        report = ingest.harvest_manufacturer(session)
    _print_report("Harvester snapshotu producenta", report)
    return 0


def cmd_index() -> int:
    from harvester import index

    with db.session_scope() as session:
        count = index.build_index(session)
    print(f"Indeks semantyczny: zaindeksowano {count} produktow kanonicznych.")
    return 0


def cmd_all() -> int:
    """Pelny przebieg od pustej bazy — jedna komenda dla recenzenta.

    Kazdy etap dostaje wlasna transakcje (osobny `session_scope`), zeby blad przy
    liczeniu embeddingow nie wycofal poprawnie zaimportowanego katalogu.
    """
    cmd_init_db(drop=True)
    print()
    cmd_ingest()
    print()
    cmd_harvest()
    print()
    cmd_index()
    return 0


def cmd_report() -> int:
    from harvester import ingest

    with db.session_scope() as session:
        report = ingest.build_report(session)

    _print_report("Stan bazy", report)
    _print_breakdown("Produkty kanoniczne wg producenta", report.get("by_manufacturer", {}))
    _print_breakdown("Produkty kanoniczne wg kategorii", report.get("by_category", {}))

    print()
    _print_dedup_decisions(report.get("dedup_decisions", []))
    print()
    _print_repaired_items(report.get("repaired_items", []))
    print()
    _print_unmatched_items(report.get("unmatched_items", []))
    return 0


def cmd_search(
    query: str,
    *,
    manufacturer: str | None,
    category: str | None,
    limit: int,
    as_json: bool,
) -> int:
    from harvester.search import search

    with db.session_scope() as session:
        hits = search(
            session, query, manufacturer=manufacturer, category=category, limit=limit
        )

    if as_json:
        payload = {
            "query": query,
            "filters": {"manufacturer": manufacturer, "category": category},
            "count": len(hits),
            "results": [
                {
                    "sku": hit.sku,
                    "name": hit.name,
                    "manufacturer": hit.manufacturer,
                    "category": hit.category,
                    "pack_size": hit.pack_size,
                    "pack_unit": hit.pack_unit,
                    # Cena jako string, a nie float: to kwota, a JSON-owy float
                    # potrafi zrobic z 2337.00 cos w rodzaju 2336.9999999999995.
                    "price_pln": str(hit.price_pln) if hit.price_pln is not None else None,
                    "score": round(hit.score, 3),
                    "match_type": hit.match_type,
                    "explanation": hit.explanation,
                    "signals": hit.signals,
                }
                for hit in hits
            ],
        }
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return 0

    _print_hits(query, hits, manufacturer=manufacturer, category=category)
    return 0


# --------------------------------------------------------------------------- #
# Sekcje raportu
# --------------------------------------------------------------------------- #


def _dedup_role(decision: dict[str, Any]) -> str:
    """Rola wiersza po deduplikacji, nazwana slowami zamiast samym `is_canonical`.

    Rozroznienie ma znaczenie przy czytaniu raportu: duplikat dokladny ma ten sam
    numer co wersja glowna (widac go tylko po numerze wiersza), a wariant z sufiksem
    ma numer WLASNY i dopiero wskazuje na inny numer bazowy.
    """
    if decision["is_canonical"]:
        return "wersja glowna"
    if decision["sku"] == decision["canonical_sku"]:
        return "duplikat dokladny — wersja glowna ma ten sam numer"
    return f"scalony z {decision['canonical_sku']}"


def _print_dedup_decisions(decisions: list[dict[str, Any]]) -> None:
    """Kazda decyzja dedupu z uzasadnieniem — zadanie prosi o "jak i dlaczego"."""
    print(f"Decyzje deduplikacyjne ({len(decisions)})")
    if not decisions:
        print("  brak — zaden numer katalogowy nie powtorzyl sie w zrodle")
        return
    for decision in decisions:
        rola = _dedup_role(decision)
        confidence = decision.get("confidence")
        pewnosc = f" (pewnosc {confidence:.2f})" if confidence is not None else ""
        print(f"  wiersz {decision['source_row']:>4}  {decision['sku']:<12} {rola}")
        print(f"        {decision['name']}")
        print(f"        powod: {decision['reason'] or 'brak uzasadnienia'}{pewnosc}")


def _print_repaired_items(items: list[dict[str, Any]]) -> None:
    """Karty, w ktorych numer katalogowy trzeba bylo naprawic przed dopasowaniem."""
    print(f"Karty producenta z naprawiona literowka w numerze ({len(items)})")
    if not items:
        print("  brak")
        return
    for item in items:
        print(f"  {item['sku_raw']:<12} -> {item['sku_resolved']}")
        print(f"        {_fmt_optional(item.get('name'))}")
        print(f"        {_fmt_optional(item.get('note'))}")


def _print_unmatched_items(items: list[dict[str, Any]]) -> None:
    """Pozycje ze snapshotu bez pary w katalogu — zostaja w bazie, nie sa kasowane."""
    print(f"Karty producenta bez pary w katalogu ({len(items)})")
    if not items:
        print("  brak")
        return
    for item in items:
        print(f"  {item['sku_raw']:<12} {_fmt_optional(item.get('name'))}")
        print(f"        {_fmt_optional(item.get('note'))}")


def _print_hits(
    query: str,
    hits: list[Any],
    *,
    manufacturer: str | None,
    category: str | None,
) -> None:
    filtry = [
        f"producent={manufacturer}" if manufacturer else "",
        f"kategoria={category}" if category else "",
    ]
    opis_filtrow = ", ".join(part for part in filtry if part)
    naglowek = f"Zapytanie: {query}"
    if opis_filtrow:
        naglowek += f"  [filtry: {opis_filtrow}]"
    print(naglowek)
    print(f"Trafien: {len(hits)}")
    print()

    if not hits:
        print("Brak wynikow.")
        if opis_filtrow:
            print("Filtry mogly zawezic wyszukiwanie — sprobuj bez nich.")
        return

    for position, hit in enumerate(hits, start=1):
        print(f"{position}. {hit.sku}  {hit.name}")
        print(
            f"   producent: {_fmt_optional(hit.manufacturer)}"
            f" | kategoria: {_fmt_optional(hit.category)}"
            f" | opakowanie: {_fmt_pack(hit.pack_size, hit.pack_unit)}"
            f" | cena: {_fmt_price(hit.price_pln)}"
        )
        print(f"   score {hit.score:.3f}  match: {hit.match_type}")
        # Uzasadnienie w osobnej, wcietej linii — to zdanie, a nie kolejne pole tabeli.
        print(f"      {hit.explanation}")
        print()


# --------------------------------------------------------------------------- #
# Parser i wejscie
# --------------------------------------------------------------------------- #


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="harvester",
        description="Normalizacja katalogu, harvester snapshotu producenta i wyszukiwarka hybrydowa.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Pelny przebieg od zera:\n"
            "  harvester all\n"
            "Potem:\n"
            "  harvester report\n"
            "  harvester search 'odczynniki do PCR' --limit 5\n"
            "  harvester search NO-103l6\n"
        ),
    )
    subparsers = parser.add_subparsers(dest="command", metavar="KOMENDA")

    init_db = subparsers.add_parser(
        "init-db", help="tworzy rozszerzenie pgvector i tabele"
    )
    init_db.add_argument(
        "--drop", action="store_true", help="najpierw usuwa istniejace tabele"
    )

    subparsers.add_parser("ingest", help="wczytuje katalog CSV do bazy (pelne przeladowanie)")
    subparsers.add_parser("harvest", help="parsuje snapshot producenta i wzbogaca produkty")
    subparsers.add_parser("index", help="liczy embeddingi produktow kanonicznych")
    subparsers.add_parser("all", help="init-db --drop + ingest + harvest + index po kolei")
    subparsers.add_parser("report", help="stan bazy, decyzje dedupu i pozycje bez pary")

    search_cmd = subparsers.add_parser("search", help="wyszukiwanie hybrydowe")
    search_cmd.add_argument(
        "query", metavar="QUERY", help="numer katalogowy albo opis produktu"
    )
    search_cmd.add_argument(
        "-m", "--manufacturer", default=None, help="filtr po producencie"
    )
    search_cmd.add_argument("-c", "--category", default=None, help="filtr po kategorii")
    search_cmd.add_argument(
        "-n",
        "--limit",
        type=_positive_int,
        default=10,
        help="maksymalna liczba wynikow (domyslnie 10)",
    )
    search_cmd.add_argument(
        "--json", action="store_true", dest="as_json", help="wynik jako JSON"
    )

    return parser


def _dispatch(args: argparse.Namespace) -> int:
    match args.command:
        case "init-db":
            return cmd_init_db(drop=args.drop)
        case "ingest":
            return cmd_ingest()
        case "harvest":
            return cmd_harvest()
        case "index":
            return cmd_index()
        case "all":
            return cmd_all()
        case "report":
            return cmd_report()
        case "search":
            return cmd_search(
                args.query,
                manufacturer=args.manufacturer,
                category=args.category,
                limit=args.limit,
                as_json=args.as_json,
            )
        case _:  # pragma: no cover — argparse nie przepusci innej wartosci
            raise AssertionError(f"nieobsluzona komenda: {args.command}")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command is None:
        parser.print_help()
        return 2

    try:
        return _dispatch(args)
    except ProgrammingError as exc:
        # Baza stoi, ale schematu nie ma — czyli ktos pominal `init-db`. To inny
        # blad niz brak polaczenia i zasluguje na inna instrukcje, zamiast na
        # 66-liniowy stack trace SQLAlchemy.
        if "UndefinedTable" not in type(exc.orig).__name__:
            raise
        print(
            "Tabele nie istnieja. Uruchom `harvester init-db` "
            "(albo `harvester all`, ktore robi caly przebieg od zera).",
            file=sys.stderr,
        )
        return 2
    except OperationalError:
        # Najczestszy blad przy pierwszym uruchomieniu to niewystartowany Postgres.
        # Stack trace SQLAlchemy nie mowi o tym wprost, wiec tlumaczymy go na instrukcje.
        print(
            "Brak polaczenia z baza. Uruchom `docker compose up -d db` "
            "i sprawdz HARVESTER_DATABASE_URL.",
            file=sys.stderr,
        )
        return 2


if __name__ == "__main__":
    raise SystemExit(main())

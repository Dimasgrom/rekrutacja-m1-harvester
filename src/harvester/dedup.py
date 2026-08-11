"""Rozstrzyganie duplikatow i near-duplikatow numerow katalogowych.

Zalozenie nadrzedne: deduplikacja NIGDY nie usuwa wiersza. Kazdy wiersz zrodlowy
zostaje w bazie, a rozstrzygniecie jest tylko *adnotacja* (`is_canonical`,
`canonical_sku`, `dedup_reason`, `dedup_confidence`). Powod: usuniecie danych jest
nieodwracalne, a decyzje o duplikatach podejmujemy na brudnych danych — musi byc
mozliwe zweryfikowanie ich pozniej jednym zapytaniem SQL i cofniecie bez reimportu.

Modul jest czysta funkcja: bez IO, bez bazy, bez czasu, bez losowosci. Ta sama
lista wejsciowa zawsze daje ta sama liste decyzji (takze w tej samej kolejnosci),
wiec `ingest` jest powtarzalny, a testy nie potrzebuja zadnego srodowiska.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

#: Sufiks near-duplikatu: litera (PO-10093A) albo myslnik z liczba (BI-10220-1).
#: Wydzielony ze wzorca po to, zeby `search` mogl go zaimportowac zamiast trzymac
#: wlasna kopie — jedno miejsce decyduje o tym, co jest wariantem numeru
#: katalogowego. Rozjazd tych dwoch definicji sprawil, ze wyszukiwarka nie
#: znajdowala zadnego z czterech wariantow z sufiksem.
SKU_SUFFIX_SHAPE = r"[A-Z]|-\d+"

#: Prefiksy uzasadnien. Sa czescia kontraktu tego modulu: raporty licza po nich
#: decyzje, zamiast wnioskowac je ponownie z ksztaltu numeru katalogowego.
REASON_EXACT_DUPLICATE = "exact_duplicate_sku"
REASON_SUFFIX_MERGED = "suffix_variant:"
REASON_SUFFIX_KEPT = "suffix_variant_kept:"

#: Baza to pelny, poprawny format SKU `^[A-Z]{2}-\d{5}$`, wiec sama baza nigdy nie
#: pasuje do tego wzorca — dzieki temu nie ma lancuchow "wariant wariantu".
SUFFIX_RE = re.compile(rf"^(?P<base>[A-Z]{{2}}-\d{{5}})(?P<suffix>{SKU_SUFFIX_SHAPE})$")

#: Pola porownywane przy near-duplikacie. Swiadomie NIE porownujemy kategorii ani
#: atrybutow: kategoria bywa pusta i dopiero zgadywana z nazwy, a atrybuty to
#: swobodny tekst — roznica w nich nie swiadczy o tym, ze to inny produkt.
COMPARED_FIELDS: tuple[str, ...] = ("name", "manufacturer", "price_pln", "pack_size")


@dataclass(frozen=True)
class DedupDecision:
    """Decyzja dla jednego wiersza zrodlowego.

    `confidence` jest None dla wierszy, ktorych nic nie dotyczy — brak decyzji to
    nie jest "pewnosc 1.0", i nie chcemy tego mylic w raporcie.
    """

    source_row: int
    sku: str
    canonical_sku: str
    is_canonical: bool
    reason: str | None
    confidence: float | None


def _comparable(value: Any) -> Any:
    """Wartosc sprowadzona do postaci porownywalnej.

    Dla tekstu ujednolicamy biale znaki i wielkosc liter — "Waga analityczna" i
    "waga  analityczna" to ten sam produkt, a roznica zapisu nie jest przeslanka
    do rozdzielenia rekordow. Liczby i Decimal zostawiamy bez zmian (Decimal
    porownuje sie po wartosci, wiec 2921 == 2921.00).
    """
    if isinstance(value, str):
        return " ".join(value.split()).casefold()
    return value


def _sort_key(row: dict) -> tuple[int, int]:
    """Klucz wyboru wersji kanonicznej: najpierw najwyzsza kompletnosc, potem
    najnizszy numer wiersza.

    Kompletnosc, bo powtorne wpisy w tym katalogu roznia sie tym, ze druga kopia
    ma pola puste (np. PO-10022 bez atrybutow) — scalanie ma zachowac wersje
    najbogatsza w informacje. Numer wiersza jako rozstrzygniecie remisu, bo musi
    istniec deterministyczny tie-break, a "pierwsze wystapienie" jest jedyna
    naturalna kolejnoscia, jaka mamy w pliku CSV.
    """
    return (-int(row.get("completeness") or 0), int(row["source_row"]))


def resolve_duplicates(rows: list[dict]) -> list[DedupDecision]:
    """Zwraca po jednej decyzji na kazdy wiersz wejsciowy, posortowane po `source_row`.

    Wejscie nie jest modyfikowane.
    """
    # --- grupowanie po dokladnym stringu SKU ---
    groups: dict[str, list[dict]] = {}
    for row in rows:
        groups.setdefault(row["sku"], []).append(row)

    # Zwyciezca grupy = wersja kanoniczna dla danego stringu SKU.
    winners: dict[str, dict] = {sku: min(group, key=_sort_key) for sku, group in groups.items()}

    # --- REGULA 2: near-duplicate z sufiksem ---
    # Liczymy ja przed zbudowaniem decyzji, bo jej wynik zmienia `canonical_sku`
    # takze dla przegranych kopii dokladnych tego samego SKU z sufiksem.
    suffix_reason: dict[str, str] = {}
    suffix_confidence: dict[str, float] = {}
    merged_into: dict[str, str] = {}

    for sku in sorted(winners):
        match = SUFFIX_RE.match(sku)
        if match is None:
            continue
        base = match.group("base")
        if base not in winners:
            # Sufiks bez bazy w katalogu to po prostu osobny produkt — nie mamy
            # z czym go scalac i nie zgadujemy, do czego "powinien" nalezec.
            continue

        variant, original = winners[sku], winners[base]
        differing = [
            field
            for field in COMPARED_FIELDS
            if _comparable(variant.get(field)) != _comparable(original.get(field))
        ]

        if not differing:
            merged_into[sku] = base
            suffix_reason[sku] = f"{REASON_SUFFIX_MERGED} zgodne name+manufacturer+price+pack"
            suffix_confidence[sku] = 1.0
        else:
            # Sufiks moze oznaczac realny wariant produktu (inna wielkosc fasowania,
            # inna rewizja), a bledne scalenie jest nieodwracalne — przy niepewnosci
            # NIE scalamy. Zostawiamy wiersz kanonicznym i zapisujemy, co sie rozni,
            # zeby czlowiek mogl to rozstrzygnac recznie.
            agreed = len(COMPARED_FIELDS) - len(differing)
            suffix_reason[sku] = f"{REASON_SUFFIX_KEPT} rozni sie {', '.join(differing)}"
            suffix_confidence[sku] = round(agreed / len(COMPARED_FIELDS), 4)

    # --- REGULA 1 + zlozenie wynikow ---
    decisions: list[DedupDecision] = []
    for sku, group in groups.items():
        winner = winners[sku]
        # Baza scalenia z reguly 2; sama baza nigdy nie ma sufiksu, wiec lancuch
        # ma maksymalnie jeden poziom i nie trzeba go rozwijac petla.
        canonical_sku = merged_into.get(sku, sku)

        for row in group:
            if row["source_row"] == winner["source_row"]:
                decisions.append(
                    DedupDecision(
                        source_row=row["source_row"],
                        sku=sku,
                        canonical_sku=canonical_sku,
                        is_canonical=sku not in merged_into,
                        reason=suffix_reason.get(sku),
                        confidence=suffix_confidence.get(sku),
                    )
                )
            else:
                # Ten sam string SKU wystapil wielokrotnie — to nie jest domysl,
                # tylko pewnosc, stad confidence=1.0.
                reason = REASON_EXACT_DUPLICATE
                if sku in merged_into:
                    # Wiersz jest JEDNOCZESNIE powtorzeniem tego samego numeru
                    # i wariantem z sufiksem scalonym z baza. Sama etykieta
                    # "exact_duplicate_sku" obok `canonical_sku` wskazujacego na
                    # INNY numer czytalaby sie jak sprzecznosc, wiec nazywamy
                    # oba fakty naraz.
                    reason = f"{REASON_EXACT_DUPLICATE} + suffix_variant scalony z {canonical_sku}"
                decisions.append(
                    DedupDecision(
                        source_row=row["source_row"],
                        sku=sku,
                        canonical_sku=canonical_sku,
                        is_canonical=False,
                        reason=reason,
                        confidence=1.0,
                    )
                )

    decisions.sort(key=lambda decision: decision.source_row)
    return decisions

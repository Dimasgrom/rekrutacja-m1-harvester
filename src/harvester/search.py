"""Wyszukiwarka hybrydowa: numer katalogowy -> naprawa literowki -> semantyka.

Kolejnosc sciezek jest decyzja produktowa, nie techniczna. Zapytanie wygladajace jak
numer katalogowy to zapytanie o JEDNA konkretna pozycje — uzytkownik, ktory wpisuje
"PO-10022", nie chce dziesieciu produktow podobnych, chce tego jednego. Dlatego sciezki
1 i 2 zwracaja dokladnie jeden wynik i nie mieszaja go z wynikami semantycznymi:
doklejenie "podobnych" na dole listy tylko rozmywalo by pewna odpowiedz.

Sciezka semantyczna jest hybryda, bo sam cosinus jest zawodny w tym katalogu: nazwy
produktow sa krotkie i pelne nazw wlasnych ("Eppendorf", "NovaGen"), ktore model
embeddingowy potrafi rozmyc do "jakies naczynie laboratoryjne". Skladowa leksykalna
(pokrycie tokenow zapytania w `search_text`) przywraca te dokladne slowa do oceny.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal

from sqlalchemy import func, select
from sqlalchemy.orm import Session

from harvester.dedup import SKU_SUFFIX_SHAPE
from harvester.embeddings import embed_query
from harvester.manufacturer import resolve_sku
from harvester.models import Product

# --- wagi score'u hybrydowego -------------------------------------------------
# UWAGA: te wagi sa dobrane RECZNIE, na podstawie ogladu kilkunastu zapytan, a nie
# zmierzone. Przy wiekszym budzecie czasu naleza im sie dane ewaluacyjne (zestaw
# zapytanie -> oczekiwany produkt, kilkadziesiat par) i strojenie pod metryke typu
# recall@5 / MRR — dopiero wtedy liczby przestaja byc intuicja. Trzymamy je jako stale
# modulowe wlasnie po to, zeby strojenie bylo zmiana w jednym miejscu, a nie w kodzie.
W_COSINE = 0.75
W_LEXICAL = 0.20
W_ENRICHMENT = 0.05

# Ile pozycji pobrac z bazy przed rescoringiem. Rescoring moze tylko przestawic to,
# co dostal — wiec pula kandydatow musi byc szersza niz `limit`.
CANDIDATE_OVERFETCH = 10
MIN_CANDIDATES = 50

# Ponizej tego progu nie obcinamy w ogole: przeliczamy score hybrydowy dla calego
# zbioru spelniajacego filtry. Pierwsza wersja poprawki brala max(limit*10, 50) = 100
# kandydatow przy 214 pozycjach kanonicznych, wiec wiersz z pelnym pokryciem
# leksykalnym nadal mogl wypasc przed rescoringiem (realny przypadek: zapytanie
# "dNTP" gubilo jeden z pieciu produktow "dNTP Mix 10mM"). Przy katalogu tej
# wielkosci pelny rescoring kosztuje ulamek sekundy, a odcinanie kosztuje trafnosc.
FULL_RESCORE_MAX = 5000

# Zapytanie "wyglada jak SKU". Myslnik jest opcjonalny, bo ludzie przepisuja numery
# bez niego; czesc znakowa dopuszcza litery, zeby zlapac literowki typu "NO-103l6"
# (mala litera "l" zamiast jedynki) i oddac je do naprawy w sciezce 2.
#
# Koncowy sufiks jest OBOWIAZKOWY w tym wzorcu, mimo ze wyglada na szczegol:
# bez niego 'PO-10093A', 'CH-10248A', 'BI-10220-1' i 'BI-10282-1' nie przechodzily
# do zadnej sciezki SKU, a sciezka semantyczna filtruje po `is_canonical` — te
# cztery numery sa niekanoniczne, wiec byly nieosiagalne z wyszukiwarki jakakolwiek
# droga i zapytanie o nie zwracalo przypadkowy produkt. Ksztalt sufiksu jest ten
# sam, ktory rozpoznaje `dedup.SUFFIX_RE`; importujemy go stamtad, zeby oba moduly
# nie mogly znowu rozjechac sie w ocenie tego, co jest numerem katalogowym.
SKU_PATTERN = re.compile(rf"^[A-Za-z]{{2}}-?[0-9A-Za-z]{{5}}(?:{SKU_SUFFIX_SHAPE})?$", re.IGNORECASE)

# Tokeny krotsze niz 3 znaki (spojniki, "ml", "x") wnosza szum, a nie sygnal.
MIN_TOKEN_LEN = 3
_TOKEN_RE = re.compile(r"\w+", re.UNICODE)


@dataclass(frozen=True)
class SearchHit:
    sku: str
    name: str
    manufacturer: str
    category: str | None
    pack_size: int | None
    pack_unit: str | None
    price_pln: Decimal | None
    score: float
    #: sku_exact | sku_repaired | semantic
    match_type: str
    #: czytelne uzasadnienie po polsku — nigdy sama liczba
    explanation: str
    #: skladowe score'u, zeby wynik dalo sie audytowac programowo
    signals: dict


# --- pomocnicze: tokenizacja i skladowa leksykalna -----------------------------


def _tokenize(text: str | None) -> list[str]:
    """Lowercase, bez interpunkcji, bez tokenow krotszych niz MIN_TOKEN_LEN.

    Kolejnosc zachowana i bez powtorzen — dzieki temu lista wspolnych slow
    w uzasadnieniu czyta sie tak, jak uzytkownik wpisal zapytanie.
    """
    if not text:
        return []
    unique: dict[str, None] = {}
    for token in _TOKEN_RE.findall(text.lower()):
        if len(token) >= MIN_TOKEN_LEN:
            unique.setdefault(token, None)
    return list(unique)


def _lexical_coverage(query_tokens: list[str], search_text: str | None) -> tuple[float, list[str]]:
    """Jaka czesc slow zapytania faktycznie wystepuje w tekscie produktu.

    Celowo licze pokrycie ZAPYTANIA, a nie dokumentu: dlugi opis od producenta nie moze
    dostawac gorszej oceny tylko dlatego, ze zawiera duzo slow spoza zapytania.
    Porownanie jest dokladne (bez stemmingu), wiec "probowka" nie zlapie "probowki" —
    swiadomy kompromis na ten timebox; docelowo `to_tsvector('simple', ...)` po stronie
    Postgresa albo lekki stemmer.
    """
    if not query_tokens:
        return 0.0, []
    document = set(_tokenize(search_text))
    matched = [token for token in query_tokens if token in document]
    return len(matched) / len(query_tokens), matched


def _sku_candidates(query: str) -> list[str]:
    """Formy numeru katalogowego do sprawdzenia w bazie, albo pusta lista."""
    raw = query.strip().upper()
    if not SKU_PATTERN.match(raw):
        return []
    if "-" in raw:
        return [raw]
    # W bazie SKU sa zawsze z myslnikiem (patrz normalize_sku), ale uzytkownik moze
    # wpisac "PO10022" — to ten sam numer, wiec sprawdzamy obie formy.
    return [raw, f"{raw[:2]}-{raw[2:]}"]


def _filter_warnings(
    product: Product, manufacturer: str | None, category: str | None
) -> list[str]:
    """Ostrzezenia, gdy trafienie po SKU nie spelnia podanych filtrow.

    Filtry NIE odrzucaja trafienia po numerze katalogowym: numer jest jednoznaczny,
    a pusta lista w odpowiedzi na poprawny SKU byla by dla uzytkownika gorsza niz
    wynik z adnotacja. Zamiast ukrywac konflikt — nazywamy go wprost.
    """
    warnings: list[str] = []
    if manufacturer and (product.manufacturer or "").strip().lower() != manufacturer.strip().lower():
        warnings.append(
            f"uwaga: pozycja pochodzi od producenta '{product.manufacturer}', "
            f"a filtr wskazywal '{manufacturer.strip()}'"
        )
    if category and (product.category or "").strip().lower() != category.strip().lower():
        shown = product.category or "brak kategorii"
        warnings.append(
            f"uwaga: pozycja ma kategorie '{shown}', a filtr wskazywal '{category.strip()}'"
        )
    return warnings


def _enrichment_note(product: Product) -> str | None:
    """Zdanie o wzbogaceniu ze snapshotu producenta, gdy faktycznie nastapilo."""
    if not product.mfr_match_type:
        return None
    if product.mfr_match_type == "repaired_typo":
        return "opis wzbogacony ze snapshotu producenta (po naprawie literowki w numerze)"
    return "opis wzbogacony ze snapshotu producenta"


def _sentence(parts: list[str]) -> str:
    """Skleja sygnaly w jedno zdanie: pierwsza litera duza, srednik miedzy sygnalami."""
    text = "; ".join(part for part in parts if part)
    if not text:
        return ""
    return text[0].upper() + text[1:] + "."


def _hit_from_sku_match(
    product: Product,
    *,
    query_raw: str,
    score: float,
    match_type: str,
    lead: str,
    resolve_note: str | None,
    manufacturer: str | None,
    category: str | None,
) -> SearchHit:
    parts = [lead]
    if not product.is_canonical:
        # Wpis zdublowany w zrodle — oddajemy go, ale mowimy, gdzie jest wersja glowna.
        parts.append(
            f"uwaga: to zdublowany wpis w katalogu, wersja kanoniczna ma numer {product.canonical_sku}"
        )
    parts.extend(_filter_warnings(product, manufacturer, category))
    enrichment = _enrichment_note(product)
    if enrichment:
        parts.append(enrichment)

    explanation = _sentence(parts)
    if resolve_note:
        # Notatka z resolve_sku to gotowe, wielozdaniowe uzasadnienie naprawy — doklejamy
        # ja jako osobne zdanie, zamiast rozbijac srednikiem. Uzasadnienie decyzji o
        # podmianie cudzego numeru katalogowego ma isc z wynikiem w calosci.
        explanation = f"{explanation} {resolve_note.strip().rstrip('.')}."

    return SearchHit(
        sku=product.sku,
        name=product.name,
        manufacturer=product.manufacturer,
        category=product.category,
        pack_size=product.pack_size,
        pack_unit=product.pack_unit,
        price_pln=product.price_pln,
        score=score,
        match_type=match_type,
        explanation=explanation,
        signals={
            # Klucze sa te same co w sciezce semantycznej, zeby konsument nie musial
            # rozgaleziac sie po `match_type`. None znaczy "nie mierzone na tej sciezce"
            # i jest czyms innym niz 0.0, ktore znaczy "zmierzone i wyszlo zero".
            "cosine": None,
            "lexical": None,
            "enrichment": 1.0 if product.mfr_match_type else 0.0,
            "matched_tokens": [],
            "weights": None,
            # Sygnaly specyficzne dla dopasowania po numerze katalogowym.
            "sku_query": query_raw,
            "sku_matched": product.sku,
            "canonical_sku": product.canonical_sku,
            "is_canonical": product.is_canonical,
        },
    )


# --- sciezki wyszukiwania ------------------------------------------------------


def _search_by_exact_sku(session: Session, candidates: list[str]) -> Product | None:
    stmt = (
        select(Product)
        .where(Product.sku.in_(candidates))
        # Ten sam SKU wystepuje w zrodle dwa razy (10 przypadkow) — wiersz kanoniczny
        # ma pierwszenstwo, bo to on niesie scalona, najbardziej kompletna wersje.
        .order_by(Product.is_canonical.desc(), Product.source_row)
        .limit(1)
    )
    return session.execute(stmt).scalars().first()


def _search_by_repaired_sku(session: Session, query: str) -> tuple[Product | None, str, str]:
    """Proba naprawy literowki w numerze — logika naprawy jest w manufacturer.resolve_sku.

    Ten sam algorytm co przy scalaniu snapshotu producenta z katalogiem; duplikowanie go
    tutaj oznaczaloby, ze harvester i wyszukiwarka moglyby sie kiedys rozjechac w ocenie
    tego, czy "NO-103l6" to "NO-10316".
    """
    known_skus = set(session.execute(select(Product.sku).distinct()).scalars().all())
    resolved, match_type, note = resolve_sku(query.strip(), known_skus)
    if resolved is None or match_type == "unmatched":
        return None, match_type, note
    return _search_by_exact_sku(session, [resolved]), match_type, note


def _search_semantic(
    session: Session,
    query: str,
    *,
    manufacturer: str | None,
    category: str | None,
    limit: int,
) -> list[SearchHit]:
    qvec = embed_query(query)

    # Dystans jest druga kolumna selecta, a nie osobnym zapytaniem — inaczej trzeba by
    # liczyc podobienstwo drugi raz w Pythonie, na wektorach sciagnietych z bazy.
    distance = Product.embedding.cosine_distance(qvec)
    stmt = select(Product, distance.label("distance")).where(
        # Duplikaty nie maja prawa pokazac sie w wynikach — kanoniczny wiersz reprezentuje
        # cala grupe. Pozycje bez embeddingu odpadaja, bo dystans do NULL nie ma sensu.
        Product.is_canonical.is_(True),
        Product.embedding.is_not(None),
    )
    if manufacturer:
        stmt = stmt.where(func.lower(Product.manufacturer) == manufacturer.strip().lower())
    if category:
        stmt = stmt.where(func.lower(Product.category) == category.strip().lower())

    # Pula kandydatow MUSI byc szersza niz `limit`: pgvector sortuje wylacznie po cosinusie,
    # a skladowa leksykalna potrafi wciagnac na czolo pozycje z dalszego miejsca tego rankingu.
    # Realny przypadek z tych danych: dla zapytania "probowki" z filtrem BioPrime cosinus
    # stawia "Koncowki do pipet" przed "Probowki Eppendorf"; dopiero rescoring to prostuje.
    stmt = stmt.order_by(distance)
    eligible = session.scalar(
        select(func.count()).select_from(stmt.subquery())
    )
    if eligible is not None and eligible > FULL_RESCORE_MAX:
        stmt = stmt.limit(max(limit * CANDIDATE_OVERFETCH, MIN_CANDIDATES))

    query_tokens = _tokenize(query)
    weights = {"cosine": W_COSINE, "lexical": W_LEXICAL, "enrichment": W_ENRICHMENT}

    hits: list[SearchHit] = []
    for product, raw_distance in session.execute(stmt).all():
        # Wektory sa jednostkowe, wiec cosine = 1 - dystans; clamp tylko po to, zeby
        # blad zmiennoprzecinkowy nie wypuscil na zewnatrz score'u typu 1.0000000002.
        cosine = min(1.0, max(0.0, 1.0 - float(raw_distance)))
        lexical, matched_tokens = _lexical_coverage(query_tokens, product.search_text)
        # Pozycja z opisem od producenta jest po prostu lepiej opisana, wiec dopasowanie
        # do niej jest bardziej wiarygodne niz do pozycji znanej wylacznie z nazwy w CSV.
        enrichment = 1.0 if product.mfr_match_type else 0.0

        score = W_COSINE * cosine + W_LEXICAL * lexical + W_ENRICHMENT * enrichment

        parts = [f"podobienstwo semantyczne {cosine:.2f}"]
        if matched_tokens:
            parts.append(f"wspolne slowa: {', '.join(matched_tokens)}")
        elif query_tokens:
            parts.append("brak wspolnych slow z opisem — dopasowanie wylacznie znaczeniowe")
        if manufacturer:
            parts.append(f"producent '{product.manufacturer}' zgodny z filtrem")
        if category and product.category:
            parts.append(f"kategoria '{product.category}' zgodna z filtrem")
        enrichment_note = _enrichment_note(product)
        if enrichment_note:
            parts.append(enrichment_note)

        hits.append(
            SearchHit(
                sku=product.sku,
                name=product.name,
                manufacturer=product.manufacturer,
                category=product.category,
                pack_size=product.pack_size,
                pack_unit=product.pack_unit,
                price_pln=product.price_pln,
                score=round(score, 4),
                match_type="semantic",
                explanation=_sentence(parts),
                signals={
                    "cosine": round(cosine, 4),
                    "lexical": round(lexical, 4),
                    "enrichment": enrichment,
                    "matched_tokens": matched_tokens,
                    "query_tokens": query_tokens,
                    "weights": weights,
                },
            )
        )

    # Baza uszeregowala kandydatow po samym cosinusie; ostateczna kolejnosc pochodzi
    # z pelnego score'u hybrydowego, wiec sortujemy jeszcze raz i dopiero teraz tniemy
    # do `limit` — na szerszej puli, ktora pobralismy wyzej.
    hits.sort(key=lambda hit: hit.score, reverse=True)
    return hits[:limit]


# --- API modulu ----------------------------------------------------------------


def search(
    session: Session,
    query: str,
    *,
    manufacturer: str | None = None,
    category: str | None = None,
    limit: int = 10,
) -> list[SearchHit]:
    """Zwraca wyniki posortowane malejaco po score (1.0 = pewne trafienie po SKU).

    Filtry `manufacturer` i `category` dzialaja bez wzgledu na wielkosc liter i zawezaja
    wyszukiwanie semantyczne; przy trafieniu po numerze katalogowym sa tylko komentowane
    w uzasadnieniu (patrz `_filter_warnings`).
    """
    # Walidacja siedzi tutaj, a nie w interfejsach, zeby CLI i HTTP nie mogly sie
    # rozjechac: `--limit 0` udawal brak trafien, a `--limit -5` zwracal 45 wynikow,
    # bo ujemny LIMIT w Postgresie jest ignorowany.
    if limit < 1:
        raise ValueError(f"limit musi byc dodatni, otrzymano {limit}")

    query = (query or "").strip()
    if not query:
        return []

    # Sciezka 1: numer katalogowy wpisany poprawnie.
    candidates = _sku_candidates(query)
    if candidates:
        product = _search_by_exact_sku(session, candidates)
        if product is not None:
            return [
                _hit_from_sku_match(
                    product,
                    query_raw=query,
                    score=1.0,
                    match_type="sku_exact",
                    lead=f"dokladne dopasowanie numeru katalogowego {product.sku}",
                    resolve_note=None,
                    manufacturer=manufacturer,
                    category=category,
                )
            ]

        # Sciezka 2: numer wyglada poprawnie, ale nie ma go w bazie — sprobuj literowki.
        product, match_type, note = _search_by_repaired_sku(session, query)
        if product is not None:
            return [
                _hit_from_sku_match(
                    product,
                    query_raw=query,
                    score=0.95,
                    match_type="sku_repaired",
                    lead=(
                        # Cytujemy to, co uzytkownik faktycznie wpisal — podniesienie
                        # do wersalikow ukrywaloby wlasnie ten znak, ktory byl bledem.
                        f"numer katalogowy '{query.strip()}' poprawiono na {product.sku} "
                        "i dopasowano do katalogu"
                    ),
                    resolve_note=note,
                    manufacturer=manufacturer,
                    category=category,
                )
            ]

    # Sciezka 3: wyszukiwanie semantyczne. Wchodzi tu takze zapytanie wygladajace jak SKU,
    # ktorego nie udalo sie ani dopasowac, ani naprawic — lepiej pokazac cos podobnego
    # niz pusta liste.
    return _search_semantic(
        session, query, manufacturer=manufacturer, category=category, limit=limit
    )

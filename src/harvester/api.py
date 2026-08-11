"""HTTP API — cienka warstwa nad ta sama logika, ktorej uzywa CLI.

Uruchomienie: `uvicorn harvester.api:app --reload`.

Endpoint `/search` nie ma wlasnego rankingu ani wlasnego progu odciecia — wola
`search.search` i przepisuje wynik na model odpowiedzi. To celowe: gdyby scoring
zyl w dwoch miejscach, CLI i API zaczelyby predzej czy pozniej odpowiadac inaczej
na to samo zapytanie, a to najgorszy rodzaj bledu w wyszukiwarce (nikt go nie widzi
dopoki ktos nie porowna).

Odpowiedzi sa modelami Pydantic, a nie obiektami ORM. Powod praktyczny: `Product`
ma kolumne `embedding` (384 floaty) i kolumny `*_raw`, ktorych nie chcemy wysylac
przypadkiem, a takze zaleznosc od zywej sesji — serializacja modelu ORM po jej
zamknieciu potrafi wybuchnac przy pierwszym leniwym dostepie do atrybutu.
"""

from __future__ import annotations

from collections.abc import Iterator
from decimal import Decimal
from typing import Annotated, Any

from fastapi import Depends, FastAPI, HTTPException, Path, Query
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select
from sqlalchemy.orm import Session

from harvester.db import SessionLocal
from harvester.models import Product
from harvester.search import search as search_products

app = FastAPI(
    title="Product Data Harvester",
    version="0.1.0",
    description=(
        "Znormalizowany katalog produktow, wzbogacony o snapshot producenta, "
        "z wyszukiwarka hybrydowa (numer katalogowy + semantyka)."
    ),
)


# --------------------------------------------------------------------------- #
# Sesja
# --------------------------------------------------------------------------- #


def get_session() -> Iterator[Session]:
    """Jedna sesja na zadanie HTTP, zamykana zawsze — takze gdy handler rzuci wyjatek.

    Bez `commit`: wszystkie endpointy sa tylko do odczytu, a ETL robi CLI.
    """
    with SessionLocal() as session:
        yield session


SessionDep = Annotated[Session, Depends(get_session)]


# --------------------------------------------------------------------------- #
# Modele odpowiedzi
# --------------------------------------------------------------------------- #


class HealthResponse(BaseModel):
    status: str


class SearchHitOut(BaseModel):
    """Jedno trafienie wyszukiwarki — odwzorowanie `search.SearchHit`."""

    model_config = ConfigDict(from_attributes=True)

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
    #: czytelne uzasadnienie po polsku, nie sama liczba
    explanation: str
    #: skladowe score'u — pozwalaja audytowac ranking programowo
    signals: dict[str, Any]


class DuplicateOut(BaseModel):
    """Inny wiersz zrodla wskazujacy na ten sam produkt kanoniczny."""

    model_config = ConfigDict(from_attributes=True)

    sku: str
    source_row: int
    is_canonical: bool
    dedup_reason: str | None
    dedup_confidence: float | None


class ProductOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    sku: str
    source_row: int
    name: str
    manufacturer: str
    category: str | None
    #: mapped | inferred_from_name | unknown — skad wzielismy kategorie
    category_source: str
    pack_size: int | None
    pack_unit: str | None
    #: jednostka opakowania w postaci surowej i BEZ interpretacji: w tym zrodle
    #: bywa fizycznie niemozliwa ("50 kg" probowek), wiec wiarygodna jest tylko liczba
    pack_unit_raw: str | None
    price_pln: Decimal | None
    attributes: dict[str, Any]
    #: ostrzezenia normalizatora, np. ["price_missing", "pack_unit_implausible"]
    notes: list[str]

    # --- deduplikacja ---
    canonical_sku: str
    is_canonical: bool
    dedup_reason: str | None
    dedup_confidence: float | None
    duplicates: list[DuplicateOut] = Field(
        default_factory=list,
        description="pozostale wiersze zrodla o tym samym numerze kanonicznym",
    )

    # --- wzbogacenie ze snapshotu producenta ---
    mfr_name: str | None
    mfr_description: str | None
    mfr_storage: str | None
    mfr_applications: str | None
    #: exact | repaired_typo | null gdy produktu nie bylo w snapshocie
    mfr_match_type: str | None

    # --- slad audytowy: wartosci dokladnie takie, jak przyszly ze zrodla ---
    name_raw: str
    category_raw: str | None
    pack_raw: str | None
    price_raw: str | None
    attributes_raw: str | None


# --------------------------------------------------------------------------- #
# Endpointy
# --------------------------------------------------------------------------- #


@app.get("/health", response_model=HealthResponse, summary="Zywotnosc procesu")
def health() -> HealthResponse:
    """Nie dotyka bazy — ma odpowiadac takze wtedy, gdy Postgres jeszcze wstaje."""
    return HealthResponse(status="ok")


@app.get("/search", response_model=list[SearchHitOut], summary="Wyszukiwanie hybrydowe")
def search_endpoint(
    session: SessionDep,
    q: Annotated[str, Query(min_length=1, description="numer katalogowy albo opis produktu")],
    manufacturer: Annotated[str | None, Query(description="filtr po producencie")] = None,
    category: Annotated[str | None, Query(description="filtr po kategorii")] = None,
    limit: Annotated[int, Query(ge=1, le=50, description="maksymalna liczba wynikow")] = 10,
) -> list[SearchHitOut]:
    """Zwraca trafienia posortowane malejaco po score, kazde z uzasadnieniem.

    Pusta lista to poprawna odpowiedz (nic nie pasuje), a nie blad — stad 200, nie 404.
    """
    hits = search_products(
        session, q, manufacturer=manufacturer, category=category, limit=limit
    )
    return [SearchHitOut.model_validate(hit) for hit in hits]


@app.get(
    "/products/{sku}",
    response_model=ProductOut,
    summary="Produkt po numerze katalogowym",
    responses={404: {"description": "Numer katalogowy nieznany"}},
)
def get_product(session: SessionDep, sku: Annotated[str, Path(description="numer katalogowy")]) -> ProductOut:
    """Pelny produkt: normalizacja, wzbogacenie od producenta i decyzje dedupu.

    Ten sam numer katalogowy potrafi wystapic w zrodle dwa razy, wiec zwracamy wiersz
    kanoniczny (a przy jego braku najwczesniejszy), a pozostale kopie wymieniamy
    w `duplicates` — uzytkownik API ma widziec, ze zrodlo bylo niejednoznaczne.
    """
    # SKU w bazie sa zapisane wielkimi literami z myslnikiem; w URL-u ludzie wpisuja
    # roznie, wiec przycinamy i podnosimy wielkosc liter zamiast zwracac 404.
    wanted = sku.strip().upper()

    product = session.scalars(
        select(Product)
        .where(Product.sku == wanted)
        .order_by(Product.is_canonical.desc(), Product.source_row)
        .limit(1)
    ).first()

    if product is None:
        raise HTTPException(status_code=404, detail=f"Nie znam numeru katalogowego {wanted}")

    out = ProductOut.model_validate(product)
    out.duplicates = _siblings(session, product)
    return out


def _siblings(session: Session, product: Product) -> list[DuplicateOut]:
    """Pozostale wiersze zrodla wskazujace na ten sam produkt kanoniczny.

    Szukamy po `canonical_sku`, a nie po `sku`: wariant z sufiksem (PO-10093A) ma inny
    numer niz baza (PO-10093), a mimo to jest ta sama pozycja i ma sie tu pokazac.
    """
    rows = session.scalars(
        select(Product)
        .where(Product.canonical_sku == product.canonical_sku, Product.id != product.id)
        .order_by(Product.source_row)
    ).all()
    return [DuplicateOut.model_validate(row) for row in rows]

"""Docelowy schemat — jedna tabela produktow + tabela pozycji od producenta.

Zasada: kolumny `*_raw` trzymaja wartosc dokladnie tak, jak przyszla ze zrodla.
Nic nie jest nadpisywane w miejscu, wiec kazda decyzja normalizacyjna jest
odwracalna i mozliwa do zweryfikowania zapytaniem SQL.
"""

from datetime import datetime
from decimal import Decimal

from pgvector.sqlalchemy import Vector
from sqlalchemy import Boolean, DateTime, Float, Integer, Numeric, String, Text, func
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from harvester.config import settings


class Base(DeclarativeBase):
    pass


class Product(Base):
    __tablename__ = "products"

    # Klucz surogatowy, bo `sku` NIE jest unikalny w zrodle — 10 numerow
    # katalogowych wystepuje dwa razy. Obie kopie zostaja w bazie, rozstrzyga je
    # dopiero `is_canonical` (patrz dedup.py).
    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sku: Mapped[str] = mapped_column(String(32), index=True)
    #: numer wiersza w pliku zrodlowym (1 = pierwszy wiersz danych)
    source_row: Mapped[int] = mapped_column(Integer, unique=True)

    # --- surowe wartosci ze zrodla (audyt) ---
    name_raw: Mapped[str] = mapped_column(Text)
    category_raw: Mapped[str | None] = mapped_column(Text)
    pack_raw: Mapped[str | None] = mapped_column(Text)
    price_raw: Mapped[str | None] = mapped_column(Text)
    attributes_raw: Mapped[str | None] = mapped_column(Text)

    # --- po normalizacji ---
    name: Mapped[str] = mapped_column(Text)
    manufacturer: Mapped[str] = mapped_column(Text, index=True)
    category: Mapped[str | None] = mapped_column(Text, index=True)
    #: mapped | inferred_from_name | unknown
    category_source: Mapped[str] = mapped_column(String(24))
    pack_size: Mapped[int | None] = mapped_column(Integer)
    #: jednostka doslownie ze zrodla (audyt)
    pack_unit_raw: Mapped[str | None] = mapped_column(String(24))
    #: jednostka po sprowadzeniu rodziny liczacej do wspolnego zapisu; masy
    #: i objetosci zostaja bez zmian (patrz normalize.canonical_unit)
    pack_unit: Mapped[str | None] = mapped_column(String(24))
    price_pln: Mapped[Decimal | None] = mapped_column(Numeric(10, 2))
    attributes: Mapped[dict] = mapped_column(JSONB, default=dict)
    #: ostrzezenia normalizatora, np. ["price_missing", "pack_unit_implausible"]
    notes: Mapped[list] = mapped_column(JSONB, default=list)

    # --- deduplikacja ---
    canonical_sku: Mapped[str] = mapped_column(String(32), index=True)
    is_canonical: Mapped[bool] = mapped_column(Boolean, default=True, index=True)
    dedup_reason: Mapped[str | None] = mapped_column(Text)
    dedup_confidence: Mapped[float | None] = mapped_column(Float)

    # --- wzbogacenie z harvestera producenta ---
    mfr_name: Mapped[str | None] = mapped_column(Text)
    mfr_description: Mapped[str | None] = mapped_column(Text)
    mfr_storage: Mapped[str | None] = mapped_column(Text)
    mfr_applications: Mapped[str | None] = mapped_column(Text)
    #: exact | repaired_typo | NULL gdy brak pary
    mfr_match_type: Mapped[str | None] = mapped_column(String(24))

    # --- indeks semantyczny ---
    search_text: Mapped[str | None] = mapped_column(Text)
    embedding: Mapped[list[float] | None] = mapped_column(Vector(settings.embedding_dim))

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class ManufacturerItem(Base):
    """Kazda karta ze snapshotu producenta — takze te bez pary w katalogu."""

    __tablename__ = "manufacturer_items"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    source: Mapped[str] = mapped_column(Text, default="novagen_snapshot")
    sku_raw: Mapped[str] = mapped_column(String(32))
    #: SKU po naprawie literowki; NULL gdy nie udalo sie dopasowac
    sku_resolved: Mapped[str | None] = mapped_column(String(32), index=True)
    name: Mapped[str | None] = mapped_column(Text)
    description: Mapped[str | None] = mapped_column(Text)
    storage: Mapped[str | None] = mapped_column(Text)
    applications: Mapped[str | None] = mapped_column(Text)
    #: exact | repaired_typo | unmatched
    match_type: Mapped[str] = mapped_column(String(24), index=True)
    #: czytelne uzasadnienie decyzji dopasowania
    match_note: Mapped[str | None] = mapped_column(Text)

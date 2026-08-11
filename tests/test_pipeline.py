"""Test end-to-end na zywej bazie: CSV -> normalizacja -> dedup -> harvester -> indeks -> szukanie.

Pomijany automatycznie, gdy Postgres nie odpowiada, zeby `pytest` przechodzil takze
bez `docker compose up`. Testy jednostkowe pozostalych modulow bazy nie potrzebuja.
"""

from decimal import Decimal

import pytest
from sqlalchemy import func, select

pytest.importorskip("psycopg")

from harvester import index, ingest, search  # noqa: E402
from harvester.db import SessionLocal, engine, init_schema  # noqa: E402
from harvester.models import ManufacturerItem, Product  # noqa: E402


def _database_available() -> bool:
    try:
        with engine.connect():
            return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _database_available(),
    reason="Postgres niedostepny — uruchom `docker compose up -d db`",
)


@pytest.fixture(scope="module")
def session():
    """Buduje caly stan raz na modul — pelny przebieg pipeline'u."""
    init_schema(drop=True)
    with SessionLocal() as s:
        ingest.ingest_catalog(s)
        ingest.harvest_manufacturer(s)
        index.build_index(s)
        yield s


def test_wszystkie_wiersze_csv_trafily_do_bazy(session):
    # Nic nie jest po cichu wyrzucane — 228 wierszy zrodla = 228 rekordow.
    assert session.scalar(select(func.count()).select_from(Product)) == 228


def test_duplikaty_sa_oznaczone_a_nie_usuniete(session):
    exact = session.scalars(
        select(Product).where(Product.dedup_reason == "exact_duplicate_sku")
    ).all()
    assert len(exact) == 10
    for produkt in exact:
        assert produkt.is_canonical is False
        # kopia kanoniczna tego samego SKU musi istniec
        assert session.scalar(
            select(func.count())
            .select_from(Product)
            .where(Product.sku == produkt.canonical_sku, Product.is_canonical.is_(True))
        ) == 1


def test_warianty_z_sufiksem_wskazuja_na_baze(session):
    warianty = session.scalars(
        select(Product).where(Product.sku.in_(["PO-10093A", "CH-10248A", "BI-10220-1", "BI-10282-1"]))
    ).all()
    assert len(warianty) == 4
    for produkt in warianty:
        assert produkt.canonical_sku == produkt.sku.rstrip("A").removesuffix("-1")
        assert produkt.dedup_reason is not None


def test_kategorie_sa_kanoniczne_i_uzupelnione(session):
    kategorie = set(session.scalars(select(Product.category).distinct()))
    assert None not in kategorie
    assert len(kategorie) == 5
    assert session.scalar(
        select(func.count()).select_from(Product).where(Product.category_source == "inferred_from_name")
    ) == 46


def test_ceny_znormalizowane_do_pln(session):
    # 5 pustych cen w zrodle zostaje NULL-em, reszta jest liczba dodatnia.
    assert session.scalar(
        select(func.count()).select_from(Product).where(Product.price_pln.is_(None))
    ) == 5
    assert session.scalar(select(func.min(Product.price_pln))) > Decimal("0")


def test_harvester_rozpoznal_kazda_karte(session):
    pozycje = session.scalars(select(ManufacturerItem)).all()
    assert len(pozycje) == 11
    wg_typu = {}
    for pozycja in pozycje:
        wg_typu.setdefault(pozycja.match_type, []).append(pozycja.sku_raw)
    assert len(wg_typu["exact"]) == 8
    assert wg_typu["repaired_typo"] == ["NO-103l6"]
    assert sorted(wg_typu["unmatched"]) == ["NO-10500", "NO-99999"]


def test_literowka_w_sku_wzbogacila_wlasciwy_produkt(session):
    produkt = session.scalar(select(Product).where(Product.sku == "NO-10316"))
    assert produkt.mfr_match_type == "repaired_typo"
    assert produkt.mfr_description


def test_nazwa_z_csv_ma_pierwszenstwo_nad_nazwa_producenta(session):
    # NO-10064: CSV mowi "Mix do PCR 2x", snapshot "Mix PCR 2x Universal".
    produkt = session.scalar(
        select(Product).where(Product.sku == "NO-10064", Product.is_canonical.is_(True))
    )
    assert produkt.name == "Mix do PCR 2x"
    assert produkt.mfr_name == "Mix PCR 2x Universal"


def test_indeks_pokrywa_tylko_produkty_kanoniczne(session):
    zaindeksowane = session.scalars(
        select(Product).where(Product.embedding.is_not(None))
    ).all()
    assert zaindeksowane
    assert all(produkt.is_canonical for produkt in zaindeksowane)


def test_szukanie_po_numerze_katalogowym_zwraca_jeden_wynik(session):
    wyniki = search.search(session, "NO-10064")
    assert len(wyniki) == 1
    assert wyniki[0].sku == "NO-10064"
    assert wyniki[0].match_type == "sku_exact"
    assert wyniki[0].score == 1.0


def test_szukanie_naprawia_literowke_w_zapytaniu(session):
    wyniki = search.search(session, "NO-103l6")
    assert len(wyniki) == 1
    assert wyniki[0].sku == "NO-10316"
    assert wyniki[0].match_type == "sku_repaired"


def test_szukanie_semantyczne_zwraca_uzasadnienie(session):
    wyniki = search.search(session, "odczynniki do reakcji PCR", limit=5)
    assert wyniki
    for trafienie in wyniki:
        assert trafienie.match_type == "semantic"
        assert 0.0 <= trafienie.score <= 1.0
        # uzasadnienie to zdanie, nie sama liczba
        assert len(trafienie.explanation) > 20
        assert "cosine" in trafienie.signals


def test_filtr_zawezanie_wynikow(session):
    wyniki = search.search(session, "probowki", manufacturer="BioPrime", limit=10)
    assert wyniki
    assert {trafienie.manufacturer for trafienie in wyniki} == {"BioPrime"}

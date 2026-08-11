"""Budowa indeksu semantycznego: tekst do zaindeksowania + embeddingi + indeks HNSW."""

from __future__ import annotations

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from harvester.embeddings import embed_documents
from harvester.models import Product

#: Separator pol w `search_text`. Kropka/przecinek sugerowalyby zdanie, a to jest
#: sklejka niezaleznych fragmentow — pionowa kreska nie wnosi wlasnej semantyki.
_SEPARATOR = " | "

# Przy 228 wierszach skan sekwencyjny i tak wygrywa — ten indeks nie zmieni czasu
# odpowiedzi i nie po to go tworzymy. To przygotowanie pod skale (dziesiatki tysiecy
# SKU), gdzie roznica jest jakosciowa; HNSW jest tworzony PO zapisaniu wektorow,
# bo budowa na gotowym zbiorze jest tansza niz dokladanie wierszy do zywego indeksu.
HNSW_INDEX_DDL = (
    "CREATE INDEX IF NOT EXISTS products_embedding_idx "
    "ON products USING hnsw (embedding vector_cosine_ops)"
)


def build_search_text(product: Product) -> str:
    """Skleja pola produktu w jeden tekst, ktory trafia do embeddingu.

    Dlaczego wzbogacenie z harvestera (mfr_description / mfr_applications /
    mfr_storage) jest tu obowiazkowe: snapshot producenta to JEDYNE zrodlo opisu
    produktu w calym zbiorze — CSV ma tylko nazwe, kategorie i atrybuty techniczne.
    Bez tych pol wyszukiwanie semantyczne opieraloby sie faktycznie na samej nazwie,
    czyli na kilku slowach, i zapytanie w rodzaju "odczynnik do izolacji RNA z krwi"
    nie mialoby sie do czego dopasowac. To jest praktyczny zwrot z etapu harvestera:
    wzbogacone produkty sa wyszukiwalne opisowo, niewzbogacone tylko z nazwy.

    Kolejnosc pol idzie od najbardziej do najmniej znaczacego. Ma to znaczenie
    praktyczne przy dlugich tekstach (obcinanie do okna modelu ucina koniec) oraz
    przy usrednianiu tokenow — to, co powtarza sie na poczatku, wazy wiecej.
    Puste pola sa pomijane, zeby nie wprowadzac szumu w postaci pustych etykiet.
    """
    parts: list[str] = [product.name]

    # Nazwa od producenta bywa inna dla tego samego SKU (np. NO-10064:
    # "Mix do PCR 2x" w CSV vs "Mix PCR 2x Universal" w snapshocie). Obie nazwy
    # sa realnymi frazami, ktorymi ktos moze szukac, wiec indeksujemy obie —
    # ale tylko gdy faktycznie sie roznia, zeby nie dublowac tych samych slow.
    mfr_name = product.mfr_name
    if mfr_name and mfr_name.strip().casefold() != product.name.strip().casefold():
        parts.append(mfr_name)

    parts.extend(
        [
            product.category,
            product.manufacturer,
            product.mfr_description,
            product.mfr_applications,
            product.mfr_storage,
            # Atrybuty w postaci surowej: sa juz zapisane jako czytelne pary
            # "klucz: wartosc", a znormalizowany dict po serializacji wnosilby
            # do tekstu tylko nawiasy i cudzyslowy.
            product.attributes_raw,
        ]
    )

    # SKU na samym koncu i celowo jako najslabszy sygnal: tokenizator rozbija
    # "NO-10316" na kawalki, wiec dopasowanie po numerze katalogowym robi
    # leksykalna galaz wyszukiwarki, a nie embedding. Tu jest tylko po to, by
    # zapytanie zawierajace SKU obok slow nie tracilo go calkiem.
    parts.append(f"SKU: {product.sku}")

    return _SEPARATOR.join(part.strip() for part in parts if part and part.strip())


def build_index(session: Session) -> int:
    """Liczy i zapisuje `search_text` + `embedding` dla produktow kanonicznych.

    Zwraca liczbe zaindeksowanych produktow.
    """
    # Indeksujemy WYLACZNIE produkty kanoniczne. Duplikaty i near-duplikaty zostaja
    # w bazie (audyt decyzji dedup), ale wyszukiwarka nie ma prawa zwrocic dwoch
    # rekordow tego samego produktu — to samo dopasowanie dwa razy na liscie wynikow
    # jest dla uzytkownika bledem, a nie dodatkowa informacja. Kopie niekanoniczne
    # zostaja wiec bez embeddingu i zapytanie po `embedding IS NOT NULL` ich nie widzi.
    products = list(
        session.scalars(
            select(Product).where(Product.is_canonical.is_(True)).order_by(Product.id)
        )
    )
    if not products:
        return 0

    texts = [build_search_text(product) for product in products]

    # Jedno wywolanie na cala liste — patrz embeddings.embed_documents.
    vectors = embed_documents(texts)

    for product, search_text, vector in zip(products, texts, vectors, strict=True):
        product.search_text = search_text
        product.embedding = vector

    session.commit()

    # Dopiero teraz, gdy kolumna jest wypelniona.
    session.execute(text(HNSW_INDEX_DDL))
    session.commit()

    return len(products)

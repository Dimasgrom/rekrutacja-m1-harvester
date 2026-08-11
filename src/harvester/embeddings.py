"""Embeddingi tekstowe (fastembed / ONNX, lokalnie — bez wywolan do API).

Dwie decyzje warte uzasadnienia:

1. Model ladowany jest LENIWIE i cache'owany (`functools.lru_cache`). Inicjalizacja
   `TextEmbedding` to pobranie/otwarcie sesji ONNX i trwa kilka sekund; przy imporcie
   modulu placilby za to kazdy proces (takze testy, ktore embeddingow nie potrzebuja),
   a przy kazdym wywolaniu — kazde zapytanie wyszukiwarki. Cache trzyma jedna instancje
   na nazwe modelu.

2. Wektory wychodza ZNORMALIZOWANE do dlugosci 1. Dzieki temu podobienstwo cosinusowe
   jest zwyklym iloczynem skalarnym, a operator pgvector `cosine_distance` (`<=>`) daje
   wprost `1 - cosine`, wiec `score = 1 - distance` jest liczba z zakresu [0, 1] i mozna
   ja podac uzytkownikowi bez dalszego skalowania. Normalizacja po stronie Pythona jest
   celowa: nie polegamy na tym, ze konkretny checkpoint zwraca juz wektory jednostkowe.

Uzywamy numpy, ktore i tak jest zaleznoscia fastembed — nie dokladamy nic nowego.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from fastembed import TextEmbedding

from harvester.config import settings


@lru_cache(maxsize=1)
def _load_model(model_name: str) -> TextEmbedding:
    """Faktyczne (kosztowne) zaladowanie modelu. Klucz cache to nazwa modelu."""
    return TextEmbedding(model_name=model_name)


def get_model() -> TextEmbedding:
    """Wspoldzielona instancja modelu z `settings.embedding_model`."""
    return _load_model(settings.embedding_model)


def _to_unit_length(vectors: np.ndarray) -> np.ndarray:
    """Skaluje kazdy wiersz do dlugosci 1 (patrz uzasadnienie w docstringu modulu)."""
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    # Wektor zerowy nie ma kierunku — dzielimy przez 1 zamiast produkowac NaN,
    # ktore w bazie zatrulyby kazde porownanie odlegloscia.
    norms[norms == 0.0] = 1.0
    return vectors / norms


def embed_documents(texts: list[str]) -> list[list[float]]:
    """Liczy embeddingi dla listy tekstow — JEDNYM przejsciem przez model.

    Wsadowo, bo narzut na wywolanie (tokenizacja + sesja ONNX) dominuje nad samym
    liczeniem przy krotkich tekstach; 228 osobnych wywolan bylo by o rzad wielkosci
    wolniejsze niz jedno na 228 tekstach.
    """
    if not texts:
        # fastembed nie lubi pustego wejscia, a i tak nie ma czego liczyc.
        return []

    vectors = np.asarray(list(get_model().embed(texts)), dtype=np.float32)

    # Kolumna `products.embedding` ma sztywny wymiar (settings.embedding_dim);
    # niezgodnosc lepiej zlapac tu niz jako blad zapisu do Postgresa.
    if vectors.shape[1] != settings.embedding_dim:
        raise ValueError(
            f"Model {settings.embedding_model} zwraca wymiar {vectors.shape[1]}, "
            f"a schemat oczekuje {settings.embedding_dim}"
        )

    return _to_unit_length(vectors).tolist()


def embed_query(text: str) -> list[float]:
    """Embedding zapytania.

    Ten sam model i ta sama normalizacja co dla dokumentow — inaczej zapytanie
    i indeks lezalyby w dwoch roznych przestrzeniach i score nie mialby sensu.
    """
    return embed_documents([text])[0]

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="HARVESTER_", env_file=".env", extra="ignore")

    database_url: str = "postgresql+psycopg://harvester:harvester@localhost:5433/harvester"
    embedding_model: str = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    embedding_dim: int = 384

    catalog_csv: Path = REPO_ROOT / "dane" / "katalog_probka.csv"
    manufacturer_html: Path = REPO_ROOT / "dane" / "producent_novagen_snapshot.html"


settings = Settings()

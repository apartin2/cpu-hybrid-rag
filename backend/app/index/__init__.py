from ..config import Settings
from .base import HybridStore


def build_store(settings: Settings) -> HybridStore:
    if settings.vector_store == "local":
        from .local import LocalHybridStore

        return LocalHybridStore(settings)
    # Stubs: implement HybridStore (add/search/count) for these backends.
    #  - qdrant:   dense via Qdrant, BM25 via sparse vectors (or keep local BM25)
    #  - pgvector: dense via pgvector, lexical via Postgres tsvector / ParadeDB pg_search
    raise NotImplementedError(f"vector_store={settings.vector_store!r} is not implemented yet")

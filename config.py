from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent

GROQ_MODEL = "openai/gpt-oss-120b"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
TOP_K = 4
HISTORY_LIMIT = 6   # past messages sent to the model

INDEX_PATH = BASE_DIR / "vector_store" / "index.faiss"
CHUNKS_PATH = BASE_DIR / "vector_store" / "chunks.json"
ORDERS_PATH = BASE_DIR / "data" / "orders.csv"
PRODUCTS_PATH = BASE_DIR / "data" / "products.csv"
SYSTEM_PROMPT_PATH = BASE_DIR / "data" / "system_prompt.md"

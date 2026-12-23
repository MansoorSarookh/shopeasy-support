import json
import re

import faiss
import pandas as pd
import streamlit as st
from sentence_transformers import SentenceTransformer

import config

ORDER_ID_PATTERN = re.compile(r"\bSE-\d+\b", re.IGNORECASE)

# Personal columns that are never sent to the model
PRIVATE_WORDS = ("customer", "phone", "mobile", "email", "address", "card", "cnic")


@st.cache_resource
def load_resources():
    index = faiss.read_index(str(config.INDEX_PATH))
    with open(config.CHUNKS_PATH, encoding="utf-8") as f:
        chunks = json.load(f)
    if index.ntotal != len(chunks):
        raise ValueError("index.faiss and chunks.json do not match. Rebuild them.")
    model = SentenceTransformer(config.EMBEDDING_MODEL)
    return index, chunks, model


def search(question, k=config.TOP_K):
    """Return the top k chunks. Staff chunks are never returned."""
    index, chunks, model = load_resources()
    q = model.encode([question], normalize_embeddings=True).astype("float32")
    scores, ids = index.search(q, index.ntotal)

    results = []
    for score, i in zip(scores[0], ids[0]):
        chunk = chunks[i]
        if chunk["audience"] == "staff":
            continue
        results.append({"text": chunk["text"], "source": chunk["source"],
                        "section": chunk["section"], "score": float(score)})
        if len(results) == k:
            break
    return results


def read_csv(path):
    return pd.read_csv(path, dtype=str, keep_default_na=False, encoding="utf-8-sig")


def clean(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def product_names(order):
    """Turn the product ID(s) or name(s) in an order row into product names."""
    products = read_csv(config.PRODUCTS_PATH)
    columns = {clean(c): c for c in products.columns}
    name_col = next((columns[c] for c in ("name", "productname", "product", "title")
                     if c in columns), None)
    id_col = next((columns[c] for c in ("productid", "id", "sku") if c in columns), None)

    lookup = {}
    if name_col and id_col:
        lookup = {row[id_col].strip().lower(): row[name_col] for _, row in products.iterrows()}

    names = []
    for column, value in order.items():
        key = clean(column)
        if not any(word in key for word in ("product", "item", "sku")):
            continue
        for part in re.split(r"[;,|]", value):
            part = part.strip()
            if part.lower() in lookup:
                names.append(lookup[part.lower()])
            elif "name" in key or key in ("product", "item"):
                names.append(part)
    return list(dict.fromkeys(n for n in names if n))


def lookup_order(order_id):
    """Exact, case-insensitive match. Returns a context chunk."""
    order_id = order_id.upper()
    orders = read_csv(config.ORDERS_PATH)
    mask = orders.apply(lambda col: col.str.strip().str.upper() == order_id).any(axis=1)

    if not mask.any():
        text = f"Order lookup: no order with ID {order_id} was found."
    else:
        order = orders[mask].iloc[0].to_dict()
        lines = [f"{k}: {v}" for k, v in order.items()
                 if not any(word in clean(k) for word in PRIVATE_WORDS)]
        names = product_names(order)
        if names:
            lines.append("Product name: " + ", ".join(names))
        text = f"Order record for {order_id}:\n" + "\n".join(lines)

    return {"text": text, "source": "orders.csv", "section": order_id, "score": 1.0}


def find_order_ids(question, history=()):
    """IDs in this message, otherwise the last one the user mentioned."""
    ids = ORDER_ID_PATTERN.findall(question)
    if not ids:
        for message in reversed(list(history)):
            if message["role"] == "user":
                ids = ORDER_ID_PATTERN.findall(message["content"])
                if ids:
                    break
    return list(dict.fromkeys(i.upper() for i in ids))


def retrieve(question, history=()):
    orders = [lookup_order(i) for i in find_order_ids(question, history)]
    return orders + search(question)

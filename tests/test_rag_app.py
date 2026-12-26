"""Search logic tests. The embedding model is faked, so nothing is downloaded."""

import sys
import types
from pathlib import Path

import faiss
import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TEXT_DIM, IMAGE_DIM = 384, 512  # MiniLM text + CLIP image


class FakeModel:
    def __init__(self, *_args, **_kwargs):
        pass

    def encode(self, _text):
        vector = np.zeros(TEXT_DIM, dtype="float32")
        vector[0] = 1.0
        return vector


sys.modules["sentence_transformers"] = types.SimpleNamespace(SentenceTransformer=FakeModel)

import rag_app  # noqa: E402


@pytest.fixture(autouse=True)
def fake_index(monkeypatch):
    """50 places, ranked in order; only the last one is in Queens or says 'matcha'."""
    vectors = np.zeros((50, TEXT_DIM + IMAGE_DIM), dtype="float32")
    vectors[:, 0] = np.linspace(0.9, 0.7, 50)
    index = faiss.IndexFlatIP(TEXT_DIM + IMAGE_DIM)
    index.add(vectors)
    places = [
        {"place_id": f"p{i}", "name": f"Place {i}", "neighborhood": "SoHo", "latitude": 40.7,
         "longitude": -74.0, "emoji": "x", "tags": [], "vibe_tags": []}
        for i in range(50)
    ]
    places[-1].update(name="Matcha Corner", neighborhood="Queens")
    monkeypatch.setattr(rag_app, "index", index)
    monkeypatch.setattr(rag_app, "metadata", places)
    monkeypatch.setattr(rag_app, "embedding_model", FakeModel())


def test_query_matches_index_dimension():
    assert len(rag_app.search_places("anything", limit=3)) == 3


@pytest.mark.parametrize("query", ["delicious pizza", "public garden", "queso dip", "blues bar"])
def test_words_containing_an_abbreviation_are_not_a_neighborhood(query):
    assert rag_app.extract_neighborhood(query) is None


def test_neighborhood_abbreviations_still_work():
    assert rag_app.extract_neighborhood("ramen in LIC") == "queens"


def test_filter_searches_past_the_first_candidates():
    results = rag_app.search_places("food", limit=2, neighborhood_filter="queens")
    assert [r["name"] for r in results] == ["Matcha Corner"]


def test_strict_mode_ranks_before_cutting_to_limit():
    results = rag_app.search_places("matcha", limit=13, match_mode="strict")
    assert results[0]["name"] == "Matcha Corner"


def test_no_model_returns_nothing_rather_than_random_places(monkeypatch):
    monkeypatch.setattr(rag_app, "embedding_model", None)
    assert rag_app.search_places("coffee") == []


@pytest.mark.parametrize("limit", [None, 0, -1, 100000])
def test_bad_limit_is_rejected(limit):
    response = TestClient(rag_app.app).post("/api/search", json={"query": "q", "limit": limit})
    assert response.status_code == 422


def test_home_page_renders_the_search_ui():
    page = TestClient(rag_app.app).get("/")
    assert 'id="search-input"' in page.text

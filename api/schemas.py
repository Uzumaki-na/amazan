"""Pydantic request/response models for the search API (OpenAPI-typed, FR-1.x)."""

from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class SortKey(str, Enum):
    """FR-4.4 — sort by similarity, price, review count, or popularity."""

    similarity = "similarity"
    price_asc = "price_asc"
    price_desc = "price_desc"
    review_count = "review_count"
    popularity = "popularity"


class SearchRequest(BaseModel):
    """POST /api/v1/search body (text-query form; Story 3.6).

    Filters are applied pre-rerank (at the ANN stage); sort is applied to the
    final ranked list. All filter fields are optional.
    """

    query: str = Field(min_length=1, max_length=2000, examples=["walnut armchair mid-century"])
    category_id: int | list[int] | None = Field(
        default=None, description="Restrict to one category or several (match-any)"
    )
    price_min: float | None = Field(default=None, ge=0)
    price_max: float | None = Field(default=None, ge=0)
    min_stars: float | None = Field(default=None, ge=0, le=5)
    isBestSeller: bool | None = None
    sort: SortKey = SortKey.similarity
    top_k: int = Field(default=50, ge=1, le=100, description="Candidate pool size")


class ProductOut(BaseModel):
    """A single candidate with display + signal data (payload-enriched)."""

    asin: str
    title: str | None = None
    price: float | None = None
    image_url: str | None = None
    category_id: int | str | None = None
    category: str | None = None
    score: float
    ann_score: float | None = Field(
        default=None, description="Original ANN similarity when reranked (provenance)"
    )
    stars: float | None = None
    reviews: int | None = None
    is_best_seller: bool | None = None
    bought_in_last_month: int | None = None


class SearchResponse(BaseModel):
    """FR-1.1/1.3 — found + confidence-gated shortlist + ranked similar list."""

    found: ProductOut | None = Field(
        default=None, description="Top-1 match; None when confidence is below threshold"
    )
    confidence: float = Field(ge=0.0, le=1.0)
    shortlist: list[ProductOut] = Field(
        default_factory=list, description="Disambiguation candidates when below threshold"
    )
    similar: list[ProductOut] = Field(default_factory=list)
    total: int = Field(description="Candidate count before rerank")

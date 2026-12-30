"""Pydantic request/response models for the search API (OpenAPI-typed, FR-1.x)."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class SortKey(str, Enum):
    """FR-4.4 — sort by similarity, price, review count, or popularity."""

    similarity = "similarity"
    price_asc = "price_asc"
    price_desc = "price_desc"
    review_count = "review_count"
    popularity = "popularity"


class SimilarAxis(str, Enum):
    """FR-2.1 — named similarity axes, mapped to Qdrant named vectors."""

    textual = "textual"
    visual = "visual"
    bought_together = "bought-together"


AXIS_VECTOR_NAME = {
    SimilarAxis.textual: "text_dense",
    SimilarAxis.visual: "image",
    SimilarAxis.bought_together: "graph",
}


class ValidFilters(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, allow_inf_nan=False)
    price_min: float | None = Field(default=None, ge=0)
    price_max: float | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def _range(self):
        if (
            self.price_min is not None
            and self.price_max is not None
            and self.price_min > self.price_max
        ):
            raise ValueError("price_min exceeds price_max")
        return self


class SearchRequest(ValidFilters):
    """POST /api/v1/search body (text form 3.6; image form 3.7 — FR-1.2).

    Supply text, one image (base64 or URL), or both text and one image.
    Joint search blends cosine similarities using image_weight.
    Filters are applied pre-rerank (at the ANN stage); sort is applied to the
    final ranked list. All fields are optional except the input triage rule.
    """

    query: str | None = Field(
        default=None, min_length=1, max_length=2000, examples=["walnut armchair mid-century"]
    )
    image: str | None = Field(
        default=None, description="base64-encoded image bytes (JPEG/PNG/WEBP, max 10MB decoded)"
    )
    image_url: str | None = Field(
        default=None, description="http(s) URL fetched server-side (15s timeout)"
    )
    category_id: int | list[int] | None = Field(
        default=None, description="Restrict to one category or several (match-any)"
    )
    min_stars: float | None = Field(default=None, ge=0, le=5)
    isBestSeller: bool | None = None
    sort: SortKey = SortKey.similarity
    title_model: bool = Field(
        default=False, description="Rank dense and lexical results with ESCI title trees"
    )
    title_lookup: bool = Field(
        default=False,
        description="Prioritize matching title phrases without cross-encoder reranking",
    )
    lexical: bool = Field(default=False, description="Merge BM25 title matches into text retrieval")
    rerank_k: int | None = Field(
        default=None, ge=0, le=100, description="Text-only reranking budget. Zero skips reranking."
    )
    image_weight: float | None = Field(
        default=None, gt=0, lt=1, description="Joint search only. Defaults to 0.5"
    )
    top_k: int = Field(default=50, ge=1, le=100, description="Candidate pool size")

    @model_validator(mode="after")
    def _require_one_input(self) -> "SearchRequest":
        if self.image is not None and self.image_url is not None:
            raise ValueError("Choose image or image_url")
        if self.image == "" or self.image_url == "":
            raise ValueError("Image input cannot be empty")
        if self.title_model and (
            self.title_lookup or not self.query or self.image or self.image_url or self.rerank_k
        ):
            raise ValueError(
                "title_model requires text alone, no title_lookup or positive rerank budget"
            )
        if self.title_lookup and (not self.query or self.image or self.image_url or self.rerank_k):
            raise ValueError("title_lookup requires text alone and no positive rerank budget")
        if self.lexical and (not self.query or self.image or self.image_url):
            raise ValueError("lexical is only available for text search")
        if self.category_id == []:
            raise ValueError("Empty category list")
        if self.rerank_k is not None and (not self.query or self.image or self.image_url):
            raise ValueError("rerank_k is only available for text search")
        if self.image_weight is not None and not (self.query and (self.image or self.image_url)):
            raise ValueError("image_weight requires both text and an image")
        if not (self.query or self.image or self.image_url):
            raise ValueError("one of 'query', 'image', or 'image_url' is required")
        return self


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
    evidence: dict[str, float] | None = None
    similar_link: str | None = Field(
        default=None,
        description="Recursive /similar navigation URL (FR-2.3); null on /search",
    )


class SearchResponse(BaseModel):
    """FR-1.1/1.3 — found + confidence-gated shortlist + ranked similar list."""

    found: ProductOut | None = Field(
        default=None, description="Top-1 match; None when confidence is below threshold"
    )
    confidence: float = Field(
        ge=0.0, le=1.0, description="Winner retrieval similarity, not a calibrated probability"
    )
    shortlist: list[ProductOut] = Field(
        default_factory=list, description="Disambiguation candidates when below threshold"
    )
    similar: list[ProductOut] = Field(default_factory=list)
    total: int = Field(description="Candidate count before rerank")
    degraded: list[Literal["reranker"]] = Field(
        default_factory=list,
        exclude_if=lambda v: not v,
        description="Unavailable optional stages skipped during search",
    )


class SimilarParams(ValidFilters):
    """Query parameters for GET /api/v1/similar/{asin} (Story 3.8).

    Same filters/sorts as search, plus axis selection (FR-2.1), category
    scoping (FR-2.4), and recursive navigation (FR-2.3).
    """

    axis: SimilarAxis | None = Field(
        default=None, description="Defaults to search.default_axis (shared.yaml, FR-2.2)"
    )
    partner_model: Literal["hybrid", "pairwise", "listwise"] | None = Field(
        default=None, description="Bought-together policy. Listwise always excludes known partners."
    )
    learned: bool = Field(default=False, description="Alias for partner_model=pairwise")
    unseen_only: bool = Field(
        default=False, description="Exclude observed graph partners of the anchor"
    )
    diversity: float = Field(default=0, ge=0, le=1)
    limit: int = Field(default=20, ge=1, le=100)
    search_all: bool = Field(
        default=False, description="Disable the default same-category scoping (FR-2.4)"
    )
    category_id: list[int] | None = Field(default=None, min_length=1)
    min_stars: float | None = Field(default=None, ge=0, le=5)
    isBestSeller: bool | None = None
    sort: SortKey = SortKey.similarity


class BundleResponse(BaseModel):
    asin: str
    budget_cents: int
    estimated_total_cents: int
    items: list[ProductOut]
    note: str = "Estimated add-on prices only. Compatibility is unverified."


class SimilarResponse(BaseModel):
    """FR-2.1/2.3/2.4 — axis-aware similar products for an anchor ASIN."""

    asin: str = Field(description="The anchor product")
    axis: SimilarAxis = Field(description="Active similarity axis (echoed for the UI)")
    total: int = Field(description="Candidate count after scoping, before the limit trim")
    results: list[ProductOut] = Field(
        default_factory=list,
        description="Ranked similar products; each carries a similar_link for recursion",
    )


class CategoryMatch(BaseModel):
    """Leaf-category match between anchor and candidate (FR-3.1)."""

    name: str | None = Field(description="Candidate's category name")
    score: float = Field(description="1.0 same leaf category, 0.0 different (no taxonomy online)")


class PriceRange(BaseModel):
    anchor: float | None = None
    candidate: float | None = None


class BudgetFit(BaseModel):
    percent_under: int = Field(description="Candidate % under the anchor price; negative = over")


class ExplainSignals(BaseModel):
    """Why-this-candidate signals; null where data is unavailable (AC)."""

    same_brand: bool | None = Field(
        default=None, description="Always null: the corpus has no brand data (2.5 rescope)"
    )
    same_category: bool | None = None
    price_range: PriceRange | None = None
    budget_fit: BudgetFit | None = None
    graph_similarity: float | None = Field(
        default=None,
        description=(
            "GraphSAGE embedding cosine similarity "
            "(learned co-purchase signal, not raw purchase frequency)"
        ),
    )
    visual_similarity: float | None = Field(
        default=None, description="Image-vector cosine; null when either image vector is missing"
    )
    text_similarity: float | None = None
    rerank_score: float | None = Field(
        default=None, description="Supplementary title logit. Not used to order /similar results."
    )


class ExplainResponse(BaseModel):
    """FR-3.1/3.2/3.3 — structured, axis-aware, human-legible rationale."""

    asin: str
    anchor_asin: str
    axis: SimilarAxis
    category_match: CategoryMatch
    signals: ExplainSignals
    summary: str = Field(description="One-sentence human-legible rationale (FR-3.3)")

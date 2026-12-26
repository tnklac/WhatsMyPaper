"""Search OpenAlex with user-supplied filters."""

import json
from datetime import date
from pathlib import Path
from typing import Literal, NotRequired, TypedDict

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field, model_validator

from tools.search_openalex import search_papers


class Venue(BaseModel):
    type: Literal["conference", "journal"]
    name: str = Field(min_length=1)


class Hardware(BaseModel):
    device: str = Field(min_length=1)
    count: int = Field(default=1, ge=1)
    vram_gb_per_device: float | None = Field(default=None, gt=0)
    ram_gb: float | None = Field(default=None, gt=0)


TARGET_HARDWARE = Hardware(device="NVIDIA T4", count=2, vram_gb_per_device=16)
DEFAULT_LOOKBACK_YEARS = 5

ResearchField = Literal["ML", "CV", "NLP", "mmAI"]

TOPIC_QUERIES: dict[ResearchField, dict[str, str]] = {
    "ML": {
        "classification": '"classification" AND "machine learning"',
        "regression": '"regression" AND "machine learning"',
        "clustering": '"clustering"',
        "dimensionality reduction": '"dimensionality reduction"',
    },
    "CV": {
        "classification": '"image classification"',
        "object detection": '"object detection"',
        "segmentation": '"image segmentation" OR "semantic segmentation" OR "instance segmentation"',
        "image generation": '"image generation"',
    },
    "NLP": {
        "classification": '"text classification"',
        "sentiment analysis": '"sentiment analysis"',
        "named entity recognition": '"named entity recognition"',
        "rag": '"retrieval-augmented generation" OR "retrieval augmented generation"',
        "llm fine-tuning": '("language model" OR "language models" OR "LLM") AND ("fine-tuning" OR "instruction tuning")',
        "peft": '"parameter-efficient fine-tuning" OR "PEFT" OR "LoRA" OR "QLoRA"',
    },
    "mmAI": {
        "visual question answering": '"visual question answering"',
        "image captioning": '"image captioning"',
        "image-text retrieval": '"image-text retrieval" OR "cross-modal retrieval"',
        "vision-language models": '"vision-language model" OR "vision-language models"',
        "text-to-image generation": '"text-to-image generation" OR "text-guided image generation"',
    },
}

FIELD_QUERIES: dict[ResearchField, str] = {
    "ML": '"machine learning" OR "statistical learning"',
    "CV": '"computer vision" OR "image" OR "video" OR "visual"',
    "NLP": (
        '"natural language processing" OR "natural language understanding" OR "natural language generation" '
        'OR "language model" OR "language models" OR "text classification" OR "sentiment analysis" '
        'OR "sentiment classification" OR "named entity recognition" OR "machine translation" '
        'OR "text summarization" OR "GLUE benchmark"'
    ),
    "mmAI": '"multimodal" OR "cross-modal" OR "vision-language"',
}

RESOURCE_QUERIES = {
    "hardware": '"Tesla T4" OR "NVIDIA T4" OR "single GPU" OR "two GPUs" OR "A100"',
    "memory": '"peak memory" OR "GPU memory" OR "VRAM" OR "memory footprint"',
    "compute": '"GPU-hours" OR "GPU hours" OR "training time" OR "wall-clock time" OR "compute budget"',
    "experiments": (
        '"experimental setup" OR "implementation details" OR "we fine-tune" '
        'OR "training configuration" OR "batch size"'
    ),
    "artifacts": '"github.com" OR "huggingface" OR "code is available" OR "code available"',
}


class PaperSearchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str | None = None
    field: ResearchField | None = None
    topic: str | None = Field(default=None, max_length=200)
    venue: Venue | None = None
    start_year: int | None = Field(default=None, ge=1)
    end_year: int | None = Field(default=None, ge=1)
    top_k: int = Field(default=10, ge=1, le=100)

    @model_validator(mode="after")
    def validate_topic_selection(self):
        if (self.field is None) != (self.topic is None):
            raise ValueError("Choose both a field and a task or method.")
        if self.topic is not None:
            self.topic = self.topic.strip()
            if not self.topic:
                raise ValueError("The task or method cannot be blank.")
            if self.query is not None:
                raise ValueError("Use either a field and topic or a keyword query.")
        return self


class Paper(TypedDict):
    id: str
    doi: str | None
    pdf_url: str | None
    landing_page_url: NotRequired[str | None]
    title: str | None
    venue: str | None
    year: int | None
    abstract: str | None
    code_urls: NotRequired[list[str]]


def paper_search_node(request: PaperSearchInput) -> dict:
    """Return OpenAlex results with the fixed reproduction hardware."""
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    venue = request.venue
    query = request.query
    field_query = None
    semantic_query = None
    if request.field is not None and request.topic is not None:
        field_query = FIELD_QUERIES[request.field]
        query = TOPIC_QUERIES[request.field].get(request.topic.casefold())
        if query is None:
            query = json.dumps(request.topic, ensure_ascii=False)
        semantic_query = (
            f"{request.topic} in {request.field} with publicly available code, "
            "detailed experimental setup, hardware or memory requirements, "
            f"suitable for full reproduction on {TARGET_HARDWARE.count}x {TARGET_HARDWARE.device} "
            f"{int(TARGET_HARDWARE.vram_gb_per_device)}GB GPUs"
        )
    start_year = request.start_year
    if start_year is None and request.end_year is None:
        start_year = date.today().year - DEFAULT_LOOKBACK_YEARS + 1
    result = search_papers(
        query=query,
        field_query=field_query,
        resource_queries=RESOURCE_QUERIES if request.field is not None else None,
        semantic_query=semantic_query,
        open_access_only=request.field is not None,
        require_code_links=request.field is not None,
        conference=venue.name if venue and venue.type == "conference" else None,
        journal=venue.name if venue and venue.type == "journal" else None,
        start_year=start_year,
        end_year=request.end_year,
        limit=request.top_k,
    )
    if request.field is not None:
        result.update(field=request.field, topic=request.topic)
    result["hardware"] = TARGET_HARDWARE.model_dump(exclude_none=True)
    return result

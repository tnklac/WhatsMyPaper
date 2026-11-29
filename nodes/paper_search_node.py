"""Search OpenAlex with user-supplied filters."""

from pathlib import Path
from typing import Literal, TypedDict

from dotenv import load_dotenv
from pydantic import BaseModel, ConfigDict, Field

from tools.search_openalex import search_papers


class Venue(BaseModel):
    type: Literal["conference", "journal"]
    name: str = Field(min_length=1)


class Hardware(BaseModel):
    device: str = Field(min_length=1)
    count: int = Field(default=1, ge=1)
    vram_gb_per_device: float | None = Field(default=None, gt=0)
    ram_gb: float | None = Field(default=None, gt=0)


class PaperSearchInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str | None = None
    venue: Venue | None = None
    start_year: int | None = Field(default=None, ge=1)
    end_year: int | None = Field(default=None, ge=1)
    hardware: Hardware | None = None
    top_k: int = Field(default=10, ge=1, le=100)


class Paper(TypedDict):
    id: str
    doi: str | None
    pdf_url: str | None
    title: str | None
    venue: str | None
    year: int | None
    abstract: str | None


def paper_search_node(request: PaperSearchInput) -> dict:
    """Return OpenAlex results and carry hardware details into the next stage."""
    load_dotenv(Path(__file__).resolve().parents[1] / ".env")
    venue = request.venue
    result = search_papers(
        query=request.query,
        conference=venue.name if venue and venue.type == "conference" else None,
        journal=venue.name if venue and venue.type == "journal" else None,
        start_year=request.start_year,
        end_year=request.end_year,
        limit=request.top_k,
    )
    if request.hardware is not None:
        result["hardware"] = request.hardware.model_dump(exclude_none=True)
    return result

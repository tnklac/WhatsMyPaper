"""Search OpenAlex for candidate research papers."""

import argparse
import json
import os
import re
import ssl
from datetime import date
from pathlib import Path
from time import sleep
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen


class SearchArgumentError(ValueError):
    """The search received invalid filter arguments."""


class VenueLookupError(LookupError):
    """OpenAlex could not resolve the requested conference or journal."""


def retry_after_seconds(error: HTTPError) -> int | None:
    value = error.headers.get("Retry-After", "").strip() if error.headers else ""
    if value.isascii() and value.isdecimal():
        return int(value)
    return None


def openalex_error_message(error: URLError | TimeoutError) -> str:
    if isinstance(error, HTTPError):
        message = f"OpenAlex returned HTTP {error.code}."
        if error.code in (401, 403):
            message += " Check whether OPENALEX_API_KEY is valid and active."
        elif error.code == 429:
            message += " The request exceeded an OpenAlex rate limit or quota."
            retry_after = retry_after_seconds(error)
            if retry_after is not None:
                message += f" Retry after {retry_after} seconds."
        return message
    reason = error.reason if isinstance(error, URLError) else error
    if isinstance(reason, TimeoutError):
        return "The OpenAlex request timed out."
    return f"Could not connect to OpenAlex. {reason}"


def get_results(endpoint, **params):
    return get_openalex_json(endpoint, **params)["results"]


def get_openalex_json(endpoint, **params):
    api_key = os.getenv("OPENALEX_API_KEY")
    if api_key:
        params["api_key"] = api_key
    url = f"https://api.openalex.org/{endpoint}?{urlencode(params)}"
    context = ssl.create_default_context()
    system_ca = Path("/etc/ssl/certs/ca-certificates.crt")
    if not os.getenv("SSL_CERT_FILE") and system_ca.is_file():
        context.load_verify_locations(cafile=str(system_ca))
    for attempt in range(3):
        try:
            with urlopen(url, timeout=30, context=context) as response:
                return json.load(response)
        except HTTPError as exc:
            if attempt == 2 or exc.code != 429:
                raise
            delay = retry_after_seconds(exc)
            if delay is None:
                delay = 1.5 * (attempt + 1)
            elif delay > 30:
                raise
            exc.close()
            sleep(delay)


def conference_proceedings(name, year_filter):
    acl_name = "Annual Meeting of the Association for Computational Linguistics"
    is_acl = name.casefold() in ("acl", acl_name.casefold())
    if is_acl:
        name = acl_name
    filters = ["child_works_count:>0", f"title.search:{name}"]
    if year_filter:
        filters.append(year_filter)
    candidates = get_results(
        "works", filter=",".join(filters),
        select="id,display_name,publication_year", per_page=100,
    )
    term = name.casefold()
    if " " in term:
        pattern = rf"(?<!\w){re.escape(term)}(?!\w)"
    else:
        pattern = rf"\({re.escape(term)}\)\s*[.,:]?\s*$"
    return [
        work for work in candidates
        if re.search(pattern, work["display_name"].casefold())
        and not re.search(r"\b(workshops?|challenge|findings)\b", work["display_name"].casefold())
        and (not is_acl or re.search(r"\b(?:long|short) papers\b", work["display_name"], re.IGNORECASE))
    ]


REVIEW_TITLE = re.compile(
    r"\b(?:a|an)\s+(?:(?:systematic|comprehensive|critical|scoping|narrative)\s+)?"
    r"(?:literature\s+)?(?:survey|review)\b(?:\s+(?:of|on|from|about|for|and)\b|\s*(?:[:—–-]|$))"
    r"|\b(?:systematic(?:\s+literature)?|comprehensive|scoping|narrative|critical)\s+(?:review|survey)\b"
    r"|\bsystematic\s+mapping\s+study\b"
    r"|\b(?:a\s+)?roadmap\s+(?:on|for|to)\b"
    r"|\b(?:a\s+)?tutorial\b(?:\s*(?:[:—–-]|$)|\s+(?:on|for)\b)",
    re.IGNORECASE,
)

CODE_SIGNAL = re.compile(
    r"github\.com|gitlab\.com|huggingface\.co|\bcode\s+(?:is\s+)?available\b",
    re.IGNORECASE,
)

CODE_URL_RE = re.compile(
    r"(?<![\w.-])(?:https?://)?(?:www\.)?"
    r"(github\.com|gitlab\.com|huggingface\.co)/([^\s<>\"'{}]+)",
    re.IGNORECASE,
)


def decode_abstract(inverted_index: dict | None) -> str | None:
    if not inverted_index:
        return None
    words = sorted((pos, word) for word, positions in inverted_index.items() for pos in positions)
    return " ".join(word for _, word in words) or None


def extract_code_urls(text: str | None) -> list[str]:
    """Extract normalized https:// code repository URLs from text."""
    if not text:
        return []
    urls: list[str] = []
    seen: set[str] = set()
    for match in CODE_URL_RE.finditer(text):
        host = match.group(1).lower()
        path = match.group(2).rstrip(".,);:]'\"/")
        parts = [part for part in path.split("/") if part]
        if len(parts) < 2:
            continue
        url = f"https://{host}/{'/'.join(parts)}"
        if url not in seen:
            seen.add(url)
            urls.append(url)
    return urls


def _work_code_urls(work: dict) -> list[str]:
    return extract_code_urls(decode_abstract(work.get("abstract_inverted_index")))


def _is_eligible_work(work: dict, require_code_links: bool = False) -> bool:
    if work.get("type") == "review" or REVIEW_TITLE.search(work.get("display_name") or ""):
        return False
    if require_code_links and not _work_code_urls(work):
        return False
    return True


def semantic_results(
    semantic_query: str,
    limit: int,
    select: str,
    filters: list[str],
    *,
    require_code_links: bool = False,
):
    params = {
        "search.semantic": semantic_query[:2000],
        "select": select,
        "per_page": min(limit, 50),
    }
    sem_filters = [flt for flt in filters if not flt.startswith("abstract.search:")]
    if sem_filters:
        params["filter"] = ",".join(sem_filters)
    works = []
    for rank, work in enumerate(get_results("works", **params), start=1):
        if not _is_eligible_work(work, require_code_links=require_code_links):
            continue
        works.append((rank, work))
    return works


def _rrf_rank_map(variants: dict[str, list[tuple[int, dict]]], k: int = 60) -> dict[str, int]:
    scores: dict[str, float] = {}
    for matches in variants.values():
        for rank, work in matches:
            wid = work["id"]
            scores[wid] = scores.get(wid, 0.0) + 1.0 / (k + rank)
    return {
        wid: pos
        for pos, (wid, _) in enumerate(sorted(scores.items(), key=lambda item: item[1], reverse=True), start=1)
    }


def research_results(limit, *, require_code_links: bool = False, max_pages: int = 3, **params):
    """Return eligible works with their original ranks within the query."""
    page_size = min(limit * 2, 100)
    works = []
    page_cap = min(max_pages, 10_000 // page_size)
    for page in range(1, page_cap + 1):
        matches = get_results("works", per_page=page_size, page=page, **params)
        for rank, work in enumerate(matches, start=(page - 1) * page_size + 1):
            if not _is_eligible_work(work, require_code_links=require_code_links):
                continue
            works.append((rank, work))
            if len(works) == limit:
                return works
        if len(matches) < page_size:
            break
    return works


def search_papers(
    query: str | None = None,
    *,
    field_query: str | None = None,
    resource_queries: dict[str, str] | None = None,
    semantic_query: str | None = None,
    open_access_only: bool = False,
    require_code_links: bool = False,
    conference: str | None = None,
    journal: str | None = None,
    years: int | None = None,
    start_year: int | None = None,
    end_year: int | None = None,
    limit: int = 10,
    include_abstract: bool = True,
) -> dict:
    """Retrieve candidate papers from OpenAlex and return a JSON-serializable result.

    Args:
        query: Topic keywords. Omit to browse by venue or year.
        field_query: Research field terms to require in titles, abstracts, or keywords.
        resource_queries: Named resource or experiment terms to search alongside the topic.
        conference: Conference name or acronym. Use an OpenAlex ID only if it is known.
        journal: Full journal name or known OpenAlex source ID. Use at most one venue filter.
        years: Number of calendar years to include, counting the current year. Explicit year bounds take precedence.
        start_year: First publication year to include in an explicit year range.
        end_year: Last publication year to include in an explicit year range.
        limit: Maximum number of papers to return, between 1 and 100.
        include_abstract: Include abstracts when available.

    Returns:
        Candidate papers and the applied search scope, including any proceedings
        years identified by the conference lookup.
    """
    if query is not None and not query.strip():
        raise SearchArgumentError("Search terms cannot be blank.")
    if any(name is not None and not name.strip() for name in (conference, journal)):
        raise SearchArgumentError("The conference or journal name cannot be blank.")
    if conference is not None and journal is not None:
        raise SearchArgumentError(
            "Use only one venue filter. For a conference, keep conference and omit journal. "
            "For a journal, keep journal and omit conference."
        )
    if not 1 <= limit <= 100:
        raise SearchArgumentError("The result limit must be between 1 and 100.")
    current_year = date.today().year

    fields = "id,display_name,type,publication_year,doi,best_oa_location,primary_location,parent_works"
    if include_abstract or require_code_links:
        fields += ",abstract_inverted_index"
    params = {"select": fields}
    if query is not None:
        query = query.strip()
        params["search"] = query
    if field_query is not None:
        params["search.title_abstract_keywords"] = (
            f"({field_query}) AND ({query})" if query is not None else field_query
        )

    filters = []
    year_filter = None
    year_range = None
    if years is not None and start_year is None and end_year is None:
        if not 1 <= years <= current_year:
            raise SearchArgumentError(f"The number of years must be between 1 and {current_year}.")
        start_year, end_year = current_year - years + 1, current_year
    if start_year is not None or end_year is not None:
        first_year = 1 if start_year is None else start_year
        last_year = current_year if end_year is None else end_year
        if not 1 <= first_year <= last_year <= current_year:
            raise SearchArgumentError(f"The publication year range must be ordered and within 1 and {current_year}.")
        year_range = {"from": first_year, "to": last_year}
        year_value = str(first_year) if first_year == last_year else f"{first_year}-{last_year}"
        year_filter = f"publication_year:{year_value}"
        filters.append(year_filter)

    proceedings_years = None
    if conference is not None:
        conference = conference.strip()
        if re.fullmatch(r"S\d+", conference, re.IGNORECASE):
            filters.append(f"primary_location.source.id:{conference.upper()}")
        elif re.fullmatch(r"W\d+", conference, re.IGNORECASE):
            filters.append(f"parent_works.id:{conference.upper()}")
        else:
            proceedings = conference_proceedings(conference, year_filter)
            if proceedings:
                proceedings_ids = [work["id"].rsplit("/", 1)[-1] for work in proceedings]
                proceedings_years = sorted({
                    work["publication_year"] for work in proceedings if work.get("publication_year") is not None
                })
                filters.append(f"parent_works.id:{'|'.join(proceedings_ids)}")
            else:
                sources = get_results(
                    "sources", search=conference, filter="type:conference",
                    select="id,display_name,works_count", per_page=10,
                )
                exact = [s for s in sources if (s.get("display_name") or "").casefold() == conference.casefold()]
                chosen = exact[0] if exact else (sources[0] if sources else None)
                if chosen is None:
                    raise VenueLookupError(
                        f"No proceedings found for '{conference}'. "
                        "Use the conference name or acronym, or a verified OpenAlex ID."
                    )
                source_id = chosen["id"].rsplit("/", 1)[-1]
                filters.append(f"primary_location.source.id:{source_id}")
    elif journal is not None:
        journal = journal.strip()
        if re.fullmatch(r"S\d+", journal, re.IGNORECASE):
            journal_id = journal.upper()
        else:
            sources = get_results(
                "sources", search=journal, filter="type:journal", select="id,display_name", per_page=20,
            )
            matches = [source for source in sources if source["display_name"].casefold() == journal.casefold()]
            if len(matches) != 1:
                raise VenueLookupError(
                    f"Could not identify journal '{journal}'. Use the full journal name or an OpenAlex S ID."
                )
            journal_id = matches[0]["id"].rsplit("/", 1)[-1]
        filters.append(f"primary_location.source.id:{journal_id}")
    if open_access_only:
        filters.extend(("type:article|preprint|conference-paper", "is_oa:true"))
    if require_code_links:
        filters.append("abstract.search:github.com|gitlab.com|huggingface.co")
    if filters:
        params["filter"] = ",".join(filters)

    pool_limit = min(max(limit * 2, 10), 50) if (resource_queries or semantic_query) else limit
    matches = research_results(pool_limit, require_code_links=require_code_links, **params)
    works = [work for _, work in matches]
    retrieval_ranks: dict[str, dict[str, int]] = {}
    code_signals: dict[str, bool] = {}
    if resource_queries and query is not None:
        lexical_variants = {"topic": matches}
        for name, terms in resource_queries.items():
            lexical_variants[name] = research_results(
                pool_limit,
                require_code_links=require_code_links,
                **{**params, "search": f"({query}) AND ({terms})"},
            )
        all_works: dict[str, dict] = {}
        for name, variant_matches in lexical_variants.items():
            for rank, work in variant_matches:
                all_works.setdefault(work["id"], work)
                retrieval_ranks.setdefault(work["id"], {})[name] = rank
        lexical_ranks = _rrf_rank_map(lexical_variants)

        sem_ranks: dict[str, int] = {}
        if semantic_query:
            sem_matches = semantic_results(
                semantic_query.strip(),
                pool_limit,
                fields,
                filters,
                require_code_links=require_code_links,
            )
            for rank, work in sem_matches:
                all_works.setdefault(work["id"], work)
                retrieval_ranks.setdefault(work["id"], {})["semantic"] = rank
                sem_ranks[work["id"]] = rank

        # Balanced 2-channel RRF (lexical + semantic), favoring papers with public code signals.
        def _hybrid_score(wid: str) -> float:
            work = all_works[wid]
            abstract = decode_abstract(work.get("abstract_inverted_index"))
            has_code = "artifacts" in retrieval_ranks.get(wid, {}) or bool(abstract and CODE_SIGNAL.search(abstract))
            code_signals[wid] = has_code
            score = 0.0
            if wid in lexical_ranks:
                score += 1.0 / (60 + lexical_ranks[wid])
            if wid in sem_ranks:
                score += 1.0 / (60 + sem_ranks[wid])
            if has_code:
                score += 0.005
            if (work.get("best_oa_location") or {}).get("pdf_url"):
                score += 0.004
            return score

        ranked_ids = sorted(all_works, key=_hybrid_score, reverse=True)
        works = [all_works[wid] for wid in ranked_ids[:limit]]

    papers = []
    for work in works:
        location = work.get("best_oa_location") or {}
        source = (work.get("primary_location") or {}).get("source") or {}
        parents = work.get("parent_works") or []
        venue = source.get("display_name") if source.get("type") in ("journal", "conference") else None
        if parents and (conference is not None or venue is None):
            venue = parents[0].get("display_name") or venue
        paper = {
            "id": work["id"],
            "title": work.get("display_name"),
            "venue": venue,
            "year": work.get("publication_year"),
            "doi": work.get("doi"),
            "pdf_url": location.get("pdf_url"),
            "landing_page_url": location.get("landing_page_url") or (work.get("primary_location") or {}).get("landing_page_url"),
        }
        if include_abstract:
            paper["abstract"] = decode_abstract(work.get("abstract_inverted_index"))
        code_urls = _work_code_urls(work)
        if code_urls or require_code_links:
            paper["code_urls"] = code_urls
        if work["id"] in retrieval_ranks:
            paper["retrieval_ranks"] = retrieval_ranks[work["id"]]
        if work["id"] in code_signals:
            paper["has_code_signal"] = code_signals[work["id"]]
        papers.append(paper)

    return {
        "query": query,
        "conference": conference,
        "journal": journal,
        "year_range": year_range,
        "proceedings_years": proceedings_years,
        "papers": papers,
    }


def main():
    parser = argparse.ArgumentParser(description="Search for research papers using OpenAlex.")
    parser.add_argument("query", nargs="?", help="Search terms for the paper topic.")
    venue = parser.add_mutually_exclusive_group()
    venue.add_argument("--conference", help="Conference name, acronym, proceedings ID (W), or source ID (S).")
    venue.add_argument("--journal", help="Full journal name or source ID (S).")
    parser.add_argument("--years", type=int, help="Number of calendar years to include, counting the current year.")
    parser.add_argument("--limit", type=int, default=10, help="Maximum number of results (default: 10).")
    parser.add_argument("--abstract", action="store_true", help="Include paper abstracts.")
    args = parser.parse_args()
    query = args.query
    if query is None and args.conference is None and args.journal is None and args.years is None:
        query = "Vietnamese sentiment analysis"

    try:
        result = search_papers(
            query, conference=args.conference, journal=args.journal, years=args.years,
            limit=args.limit, include_abstract=args.abstract,
        )
    except ValueError as exc:
        parser.error(str(exc))
    except LookupError as exc:
        parser.exit(1, f"{exc}\n")
    except (URLError, TimeoutError) as exc:
        parser.exit(1, openalex_error_message(exc) + "\n")

    if result["proceedings_years"] is not None:
        years = ", ".join(str(year) for year in result["proceedings_years"])
        print(f"Năm có proceedings trên OpenAlex cho {result['conference']}: {years}.")
    papers = result["papers"]
    scope = f' cho "{result["query"]}"' if result["query"] else ""
    print(f"Tìm được {len(papers)} kết quả trong lượt này{scope}.")
    for number, paper in enumerate(papers, start=1):
        year = paper["year"] or "chưa rõ năm"
        title = paper["title"] or "Chưa rõ tiêu đề"
        print(f"\n{number}. {title} ({year})")
        print(f"   Bài báo: {paper.get('doi') or paper['id']}")
        if paper["pdf_url"]:
            print(f"   PDF mở: {paper['pdf_url']}")
        if args.abstract:
            print(f"   Tóm tắt: {paper['abstract'] or 'OpenAlex chưa có tóm tắt.'}")


if __name__ == "__main__":
    main()

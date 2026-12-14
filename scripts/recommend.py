# scripts/recommend.py

import argparse
import os
import json
import shutil
import time
import re
from pathlib import Path
from datetime import datetime, timezone
from collections import Counter, defaultdict
from jinja2 import Environment, FileSystemLoader
from config import (
    ARXIV_CATEGORIES, EMBEDDING_MODEL, TASTE_PROFILE_PATH,
    RECOMMENDATION_LIMIT,
    DMRG_URL, DMRG_SOURCE_TAG, DMRG_SITE_LIMIT, ARCHIVE_START_DATE,
)
from archive_store import load_archive, paper_rank_key, save_archive

# Heavy data-fetching/ML deps (arxiv, requests, bs4, torch, sentence-transformers)
# are imported lazily inside the functions that use them. This lets generate_site
# — and the "nothing new to process" early-exit — run without importing or even
# installing torch, which matters for the lightweight site-only regen workflow.

FOLLOWED_AUTHORS_PATH = 'followed_authors.json'
LLM_FAILURE_REASON = "Could not be analyzed by LLM."

START_DATE = datetime.strptime(ARCHIVE_START_DATE, '%Y-%m-%d').replace(tzinfo=timezone.utc)

# --- arXiv client configuration ---
# A single, shared client with gentle defaults. Shared CI runner IPs get
# rate-limited (HTTP 429) easily, so we use a longer inter-request delay and
# more internal retries than the library defaults (3s / 3 retries).
ARXIV_PAGE_DELAY = 5.0     # seconds between paginated requests
ARXIV_NUM_RETRIES = 5      # library-level retries per page
ARXIV_ID_CHUNK_SIZE = 20   # max IDs per id_list request (large lists trigger 429s)

_ARXIV_CLIENT = None

def get_arxiv_client():
    """Lazily build and cache the shared arXiv client (defers the arxiv import)."""
    global _ARXIV_CLIENT
    if _ARXIV_CLIENT is None:
        import arxiv
        _ARXIV_CLIENT = arxiv.Client(
            page_size=100,
            delay_seconds=ARXIV_PAGE_DELAY,
            num_retries=ARXIV_NUM_RETRIES,
        )
    return _ARXIV_CLIENT

def fetch_papers_by_ids(ids, chunk_size=ARXIV_ID_CHUNK_SIZE, max_retries=4):
    """Fetch arXiv metadata for a list of (versionless) IDs.

    Requests are split into small chunks and retried with exponential backoff.
    A chunk that keeps failing (e.g. persistent HTTP 429) is skipped rather than
    crashing the whole job — those papers simply stay flagged for the next run.

    Parameters
    ----------
    ids : iterable of str
        Versionless arXiv IDs (e.g. ``2606.01234``).
    chunk_size : int
        Maximum number of IDs per ``id_list`` request.
    max_retries : int
        Attempts per chunk before giving up on that chunk.

    Returns
    -------
    list
        arXiv ``Result`` objects that were successfully retrieved.
    """
    import arxiv
    client = get_arxiv_client()
    results = []
    ids = list(ids)
    for start in range(0, len(ids), chunk_size):
        chunk = ids[start:start + chunk_size]
        delay = 10.0  # seconds; doubled after each failed attempt
        for attempt in range(max_retries):
            try:
                batch = list(client.results(arxiv.Search(id_list=chunk)))
                results.extend(batch)
                break
            except Exception as e:
                if attempt == max_retries - 1:
                    print(f"🔴 Giving up on {len(chunk)} IDs after {max_retries} "
                          f"attempts ({e}). They remain flagged for the next run.")
                else:
                    print(f"⚠️ arXiv id_list fetch failed ({e}); retrying in "
                          f"{delay:.0f}s [attempt {attempt + 1}/{max_retries}]...")
                    time.sleep(delay)
                    delay *= 2
    return results

def _ensure_utc(dt):
    if dt is None:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)

def is_on_or_after_start_datetime(dt):
    """Returns True if the datetime is on/after the configured start date."""
    normalized = _ensure_utc(dt)
    if normalized is None:
        return False
    return normalized >= START_DATE

def is_on_or_after_start_date_str(date_str):
    if not date_str:
        return False
    try:
        parsed = datetime.strptime(date_str, '%Y-%m-%d').replace(tzinfo=timezone.utc)
    except ValueError:
        return False
    return is_on_or_after_start_datetime(parsed)

def filter_arxiv_categories(categories):
    """Filters a list of strings to only include valid arXiv category formats."""
    if not categories:
        return []
    arxiv_category_pattern = re.compile(r'^[a-z\-]+\.[A-Za-z\-]+$')
    return [cat for cat in categories if arxiv_category_pattern.match(cat)]

def get_recent_papers():
    """Fetches the most recent papers from specified arXiv categories."""
    import arxiv
    print(f"🔍 Fetching recent papers from categories: {', '.join(ARXIV_CATEGORIES)}")
    all_papers = {}
    client = get_arxiv_client()
    skipped_old = 0
    for category in ARXIV_CATEGORIES:
        print(f"Querying category '{category}'...")
        search = arxiv.Search(
            query=f"cat:{category}",
            max_results=150,
            sort_by=arxiv.SortCriterion.SubmittedDate,
            sort_order=arxiv.SortOrder.Descending,
        )
        try:
            for paper in client.results(search):
                if not is_on_or_after_start_datetime(_ensure_utc(getattr(paper, 'published', None))):
                    skipped_old += 1
                    continue
                paper_id = paper.entry_id.split('/abs/')[-1]
                if paper_id not in all_papers:
                    all_papers[paper_id] = paper
        except Exception as e:
            print(f"🔴 Error fetching from {category}: {e}")
    if skipped_old:
        print(f"⚠️ Skipped {skipped_old} papers published before {ARCHIVE_START_DATE} while fetching categories.")
    print(f"✅ Found a total of {len(all_papers)} unique recent papers.")
    return list(all_papers.values())

def get_papers_from_followed_authors():
    """Fetches recent papers from authors in followed_authors.json."""
    if not os.path.exists(FOLLOWED_AUTHORS_PATH) or os.path.getsize(FOLLOWED_AUTHORS_PATH) == 0:
        return []

    try:
        with open(FOLLOWED_AUTHORS_PATH, 'r') as f:
            followed_authors = json.load(f)
    except json.JSONDecodeError:
        print(f"⚠️  Could not decode {FOLLOWED_AUTHORS_PATH}, treating as empty.")
        return []

    if not followed_authors:
        return []

    import arxiv
    print(f"🔍 Fetching papers from {len(followed_authors)} followed author(s)...")
    author_papers = {}
    client = get_arxiv_client()
    skipped_old = 0
    for author in followed_authors:
        query = f"au:\"{author['name']}\""
        search = arxiv.Search(
            query=query,
            max_results=10,
            sort_by=arxiv.SortCriterion.SubmittedDate,
            sort_order=arxiv.SortOrder.Descending,
        )
        try:
            for paper in client.results(search):
                if not is_on_or_after_start_datetime(_ensure_utc(getattr(paper, 'published', None))):
                    skipped_old += 1
                    continue
                paper_id = paper.entry_id.split('/abs/')[-1]
                author_papers[paper_id] = paper
        except Exception as e:
            print(f"🔴 Error fetching for author {author['name']}: {e}")

    if skipped_old:
        print(f"⚠️ Skipped {skipped_old} older papers from followed authors (before {ARCHIVE_START_DATE}).")
    print(f"✅ Found {len(author_papers)} papers from followed authors.")
    return list(author_papers.values())

def get_papers_from_dmrg_site():
    """
    Scrapes the DMRG site for arXiv paper IDs from the current and previous month,
    and caps the result to the most recent ones.
    """
    import requests
    from bs4 import BeautifulSoup
    print(f" scraping {DMRG_URL} for recent paper IDs...")

    today = datetime.now()
    current_month_prefix = today.strftime('%y%m.')

    prev_month_year = today.year
    prev_month = today.month - 1
    if prev_month == 0:
        prev_month = 12
        prev_month_year -= 1
    previous_month_prefix = f"{str(prev_month_year)[-2:]}{prev_month:02d}."

    print(f"  -> Filtering for prefixes: {current_month_prefix}, {previous_month_prefix}")

    try:
        response = requests.get(DMRG_URL, timeout=30)
        response.raise_for_status()
        soup = BeautifulSoup(response.content, 'html.parser')

        paper_ids = []
        for a_tag in soup.find_all('a', href=True):
            href = a_tag['href']
            if 'arxiv.org/abs/' in href:
                paper_id = href.split('/abs/')[-1]
                if paper_id.startswith(current_month_prefix) or paper_id.startswith(previous_month_prefix):
                    paper_ids.append(paper_id)

        paper_ids.sort(reverse=True)
        limited_ids = paper_ids[:DMRG_SITE_LIMIT]

        print(f"✅ Found {len(limited_ids)} most recent paper IDs from DMRG site (capped at {DMRG_SITE_LIMIT}).")
        return set(limited_ids)
    except requests.exceptions.RequestException as e:
        print(f"🔴 Failed to scrape DMRG site: {e}")
        return set()


def match_taste(papers, taste_profile):
    """Compute the references for each paper before asking Gemini to rank it."""
    for paper in papers:
        paper["vector_matches"] = []
    if not taste_profile or not papers:
        return

    import torch
    from sentence_transformers import SentenceTransformer, util

    os.environ.pop('TRANSFORMERS_CACHE', None)
    model = SentenceTransformer(EMBEDDING_MODEL)
    liked = torch.tensor([item["vector"] for item in taste_profile])
    texts = [f"Title: {p['title']}\nAbstract: {p['summary']}" for p in papers]
    embeddings = model.encode(texts, convert_to_tensor=True, batch_size=64)
    scores = util.cos_sim(embeddings, liked.to(embeddings.device))
    values, indices = torch.topk(scores, k=min(3, len(taste_profile)))
    for paper, row, ids in zip(papers, values.tolist(), indices.tolist()):
        paper["vector_matches"] = [
            {"score": value, "liked_paper_id": taste_profile[idx]["id"]}
            for value, idx in zip(row, ids)
        ]


def analyze_new_papers(papers, taste_profile):
    from paper_analysis import FreeGemini, enrich_papers, rank_papers

    client = FreeGemini(os.environ.get("GEMINI_FREE_API_KEY"))
    liked_titles = {item["id"]: item["title"][:350] for item in taste_profile}
    rank_papers(papers, liked_titles, client)
    enrich_papers(papers, client)
    counts = Counter(p["analysis_model"] for p in papers)
    notes = sum("reading_note" in p for p in papers)
    print(f"Ranked {len(papers)} papers using {dict(counts)}. Verified {notes} PDF passages.")


def refresh_reading_list():
    """Refresh a small existing selection without creating a new notification."""
    from feishu_notify import format_messages

    archive = load_archive()
    latest = max(p["published_date"][:7] for p in archive.values() if p.get("published_date"))
    selected = sorted(
        (p for p in archive.values() if (p.get("published_date") or "").startswith(latest)),
        key=paper_rank_key,
    )[:5]
    records = [p.copy() for p in selected]
    for paper in records:
        for field in ("reading_note", "finding", "method"):
            paper.pop(field, None)
    taste = json.loads(Path(TASTE_PROFILE_PATH).read_text()) if Path(TASTE_PROFILE_PATH).exists() else []
    match_taste(records, taste)
    analyze_new_papers(records, taste)
    # A temporary outage must never replace an existing analysis with a fallback.
    enhanced = [p for p in records if p.get("finding")]
    if not enhanced:
        raise RuntimeError("No model results available for refresh. Keeping the original archive.")
    archive.update({p["id"]: p for p in enhanced})
    save_archive(archive)
    print(f"Previewed {len(format_messages(enhanced))} digest parts. No notifications requested.")
    return archive


def update_archive():
    """Fetch, rank and archive new papers even when the API is unavailable."""
    archive = load_archive()
    taste_profile = json.load(open(TASTE_PROFILE_PATH)) if os.path.exists(TASTE_PROFILE_PATH) else []
    taste_profile_exists = bool(taste_profile)

    try:
        with open('keywords.json', 'r') as f:
            KEYWORDS = json.load(f)
    except FileNotFoundError:
        print("🔴 keywords.json not found. Assuming empty list."); KEYWORDS = []

    dmrg_paper_ids = get_papers_from_dmrg_site()

    retry_ids = {
        pid for pid, p_data in archive.items()
        if is_on_or_after_start_date_str(p_data.get('published_date')) and (
            (p_data.get('reasoning') == LLM_FAILURE_REASON or p_data.get('reasoning') is None) or
            (taste_profile_exists and not p_data.get('vector_matches')) or
            (pid.split('v')[0] in dmrg_paper_ids and DMRG_SOURCE_TAG not in p_data.get('discovery_sources', []))
        )
    }
    if retry_ids:
        print(f"🔍 Found {len(retry_ids)} papers in archive to re-evaluate.")

    category_papers = get_recent_papers()
    author_papers = get_papers_from_followed_authors()

    all_candidate_papers = {p.entry_id.split('/abs/')[-1]: p for p in category_papers}
    all_candidate_papers.update({p.entry_id.split('/abs/')[-1]: p for p in author_papers})

    author_paper_base_ids = {p.entry_id.split('/abs/')[-1].split('v')[0] for p in author_papers}

    new_paper_ids = {
        pid for pid, p in all_candidate_papers.items()
        if pid not in archive and (
            any(kw.lower() in (p.title + p.summary).lower() for kw in KEYWORDS) or
            pid.split('v')[0] in author_paper_base_ids or
            pid.split('v')[0] in dmrg_paper_ids
        )
    }

    archive_base_ids = {pid.split('v')[0] for pid in archive.keys()}
    candidate_base_ids = {pid.split('v')[0] for pid in all_candidate_papers.keys()}
    new_from_dmrg = dmrg_paper_ids - archive_base_ids - candidate_base_ids

    if new_paper_ids:
        print(f"🔍 Found {len(new_paper_ids)} new papers to process from feeds.")

    ids_to_process = retry_ids.union(new_paper_ids).union(new_from_dmrg)

    if not ids_to_process:
        print("✅ No new or failed papers to process. Exiting."); return [], archive

    versionless_ids = {pid.split('v')[0] for pid in ids_to_process}

    # Reuse Result objects we already fetched this run (category/author feeds)
    # instead of re-downloading them by ID — this roughly halves arXiv traffic
    # and is the main driver of the 429 rate-limiting that was failing the job.
    candidate_by_base = {
        pid.split('v')[0]: p for pid, p in all_candidate_papers.items()
    }
    papers_to_analyze = []
    ids_needing_fetch = []
    for vid in versionless_ids:
        cached = candidate_by_base.get(vid)
        if cached is not None:
            papers_to_analyze.append(cached)
        else:
            ids_needing_fetch.append(vid)

    print(f"📡 {len(papers_to_analyze)} papers reused from feeds; "
          f"fetching {len(ids_needing_fetch)} more from arXiv by ID...")
    if ids_needing_fetch:
        papers_to_analyze.extend(fetch_papers_by_ids(ids_needing_fetch))
    print(f"✅ Have data for {len(papers_to_analyze)} papers to analyze.")

    # Re-fetching an older arXiv ID can return an already processed newer version.
    # Update its discovery metadata without ranking it or notifying a second time.
    incoming = {}
    for paper in papers_to_analyze:
        paper_id = paper.entry_id.split('/abs/')[-1]
        if not is_on_or_after_start_datetime(paper.published):
            continue
        existing = archive.get(paper_id, {})
        sources = list(existing.get('discovery_sources', []))
        if paper_id.split('v')[0] in dmrg_paper_ids and DMRG_SOURCE_TAG not in sources:
            sources.append(DMRG_SOURCE_TAG)
        if existing.get("reasoning") and existing["reasoning"] != LLM_FAILURE_REASON:
            if sources != existing.get("discovery_sources", []):
                existing["discovery_sources"] = sources
            if taste_profile and not existing.get("vector_matches"):
                incoming[paper_id] = existing
            continue
        incoming[paper_id] = {
            "id": paper_id, "title": paper.title,
            "authors": [{"name": a.name, "affiliation": getattr(a, "affiliation", None)}
                        for a in paper.authors if a],
            "summary": paper.summary.replace("\n", " "),
            "published_date": paper.published.strftime("%Y-%m-%d"),
            "categories": filter_arxiv_categories(paper.categories), "doi": paper.doi,
            "matching_keywords": [kw for kw in KEYWORDS if kw.lower() in (paper.title + paper.summary).lower()],
            "discovery_sources": sources,
        }

    records = sorted(incoming.values(), key=lambda p: (p["published_date"], p["id"]), reverse=True)
    match_taste(records, taste_profile)
    new_records = [p for p in records if "reasoning" not in p]
    analyze_new_papers(new_records, taste_profile)
    newly_added_ids = [p["id"] for p in new_records]
    archive.update(incoming)

    print(f"💾 Saving archive with {len(archive)} total papers (monthly shards)...")
    save_archive(archive)

    return newly_added_ids, archive

def format_authors_filter(authors):
    """
    A robust Jinja2 filter to format author lists, handling both
    old (list of strings) and new (list of dicts) formats.
    """
    if not authors:
        return "Unknown"

    if isinstance(authors[0], dict):
        names = [a.get('name', '') for a in authors]
    else:
        names = authors

    if len(names) > 2:
        return f"{names[0]}, {names[-1]} et al."
    else:
        return ' and '.join(names)

def generate_site(new_paper_ids, archive=None):
    """Generates the static site from the archive.

    Parameters
    ----------
    new_paper_ids : list
        IDs newly added this run, reported in the build log.
    archive : dict, optional
        The in-memory archive from ``update_archive``. When omitted (e.g. the
        standalone "regenerate site" workflow) it is loaded from the monthly
        shards on disk — avoiding a redundant multi-megabyte re-parse otherwise.
    """
    if archive is None:
        archive = load_archive()
    if not archive:
        print("🔴 Archive is empty or not found."); return

    archive_for_render = {
        pid: paper for pid, paper in archive.items()
        if is_on_or_after_start_date_str(paper.get('published_date'))
    }
    skipped_old = len(archive) - len(archive_for_render)
    if skipped_old:
        print(f"⚠️ Skipping {skipped_old} papers published before {ARCHIVE_START_DATE} while generating the site.")
    if not archive_for_render:
        archive_for_render = archive  # fallback to avoid empty site if data is malformed

    # Load taste profile and create a lookup map for rendering vector matches
    taste_profile = json.load(open(TASTE_PROFILE_PATH)) if os.path.exists(TASTE_PROFILE_PATH) else []
    liked_paper_details = {item['id']: item for item in taste_profile}
    liked_paper_ids = set(liked_paper_details.keys())

    papers_by_month = defaultdict(list)
    for paper in archive_for_render.values():
        date_key = (paper.get('published_date') or '0000-00-00')[:7]
        papers_by_month[date_key].append(paper)

    if not papers_by_month: print("No papers in archive to generate."); return

    valid_months = [m for m in papers_by_month.keys() if re.match(r'^\d{4}-\d{2}$', m)]
    sorted_months = sorted(valid_months, reverse=True)

    year_to_months = defaultdict(list)
    for month in sorted_months:
        year_to_months[month[:4]].append(month)
    year_sections = [
        {"year": year, "months": months}
        for year, months in sorted(
            ((year, sorted(months, reverse=True)) for year, months in year_to_months.items()),
            key=lambda ym: ym[0],
            reverse=True
        )
    ]
    env = Environment(loader=FileSystemLoader('templates'))
    env.filters['format_byl_authors'] = format_authors_filter
    template = env.get_template('index.html')
    github_repo = os.environ.get('GITHUB_REPOSITORY', 'yilu/arxiv-curator')

    output_dir = 'dist'
    if os.path.exists(output_dir): shutil.rmtree(output_dir)
    os.makedirs(output_dir, exist_ok=True)

    print(f"📄 Generating monthly archive pages ({len(new_paper_ids)} papers added this run)...")
    for month in sorted_months:
        papers_of_month = sorted(
            papers_by_month[month],
            key=paper_rank_key,
        )
        total_in_month = len(papers_of_month)
        latest_paper_date = max(p.get('published_date') or '' for p in papers_of_month)
        papers_to_render = papers_of_month[:RECOMMENDATION_LIMIT] if RECOMMENDATION_LIMIT > 0 else papers_of_month

        unique_categories_in_month = sorted(list(set(cat for p in papers_to_render for cat in p.get('categories', []))))
        unique_keywords_in_month = sorted(list(set(kw for p in papers_to_render for kw in p.get('matching_keywords', []))))

        html_content = template.render(
            papers=papers_to_render, current_month=month, year_sections=year_sections,
            github_repo=github_repo,
            liked_paper_ids=liked_paper_ids,
            liked_paper_details=liked_paper_details, # Pass the lookup map to the template
            latest_paper_date=latest_paper_date,
            num_not_shown=max(0, total_in_month - len(papers_to_render)),
            total_in_month=total_in_month,
            filter_categories=unique_categories_in_month,
            filter_keywords=unique_keywords_in_month,
            dmrg_source_tag=DMRG_SOURCE_TAG
        )
        with open(f"{output_dir}/{month}.html", 'w', encoding='utf-8') as f:
            f.write(html_content)
        print(f"  -> Created {output_dir}/{month}.html")

    if sorted_months:
        redirect = env.get_template("redirect.html").render(latest_month=sorted_months[0])
        with open(f"{output_dir}/index.html", 'w', encoding='utf-8') as f:
            f.write(redirect)

    print("✅ Site generation complete.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh-reading-list", action="store_true")
    if parser.parse_args().refresh_reading_list:
        newly_added_ids, archive = [], refresh_reading_list()
    else:
        newly_added_ids, archive = update_archive()
    generate_site(newly_added_ids, archive)
    notification_path = os.environ.get('CURATOR_NEW_PAPERS_PATH')
    if notification_path and newly_added_ids:
        papers = [archive[paper_id] for paper_id in dict.fromkeys(newly_added_ids)]
        Path(notification_path).write_text(json.dumps(papers, ensure_ascii=False), encoding='utf-8')

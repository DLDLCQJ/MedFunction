"""PubMed literature fetcher for infant FFR, EEG denoising & early neurodevelopmental outcomes.

Mirrors `CIcode-main/rag/pubmed.py` using NCBI E-utilities directly and saves structured
JSON abstracts into `rag/papers/` for FAISS / TF-IDF retrieval.

Usage:
    python3 -m rag.pubmed --max_results 15
"""
from __future__ import annotations

import argparse
import json
import time
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Optional

import requests

from config import Settings

ESEARCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
EFETCH_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"

DEFAULT_FFR_QUERIES: List[str] = [
    "infant frequency following response speech language development Bayley",
    "infant auditory brainstem response FFR cognition working memory",
    "infant pitch tracking prosody auditory EEG communication development",
    "preterm infant auditory brainstem speech encoding neurodevelopment",
]


def search_pubmed_ids(query: str, max_results: int = 10, email: str = "") -> List[str]:
    params = {
        "db": "pubmed",
        "term": query,
        "retmax": max_results,
        "retmode": "json",
        "sort": "relevance",
        "email": email,
    }
    resp = requests.get(ESEARCH_URL, params=params, timeout=15)
    resp.raise_for_status()
    return resp.json().get("esearchresult", {}).get("idlist", [])


def fetch_pubmed_articles(pmids: List[str], email: str = "") -> List[Dict]:
    if not pmids:
        return []
    params = {"db": "pubmed", "id": ",".join(pmids), "retmode": "xml", "email": email}
    resp = requests.get(EFETCH_URL, params=params, timeout=20)
    resp.raise_for_status()

    root = ET.fromstring(resp.text)
    articles: List[Dict] = []
    for art in root.findall(".//PubmedArticle"):
        pmid = art.findtext(".//MedlineCitation/PMID", default="").strip()
        title_el = art.find(".//ArticleTitle")
        title = "".join(title_el.itertext()).strip() if title_el is not None else ""
        abstract_parts = ["".join(el.itertext()).strip() for el in art.findall(".//Abstract/AbstractText")]
        abstract = " ".join(p for p in abstract_parts if p)
        year = art.findtext(".//Journal/JournalIssue/PubDate/Year", default="")
        journal = art.findtext(".//Journal/Title", default="")
        authors = [
            " ".join(filter(None, [a.findtext("LastName"), a.findtext("Initials")]))
            for a in art.findall(".//AuthorList/Author")
        ]
        doi = ""
        for aid in art.findall(".//ArticleIdList/ArticleId"):
            if aid.attrib.get("IdType") == "doi" and aid.text:
                doi = aid.text.strip()
                break

        if title and abstract:
            articles.append(
                {
                    "pmid": pmid,
                    "title": title,
                    "abstract": abstract,
                    "authors": authors[:6],
                    "journal": journal,
                    "year": year,
                    "doi": doi,
                }
            )
    return articles


def try_download_oa_pdf(doi: str, out_path: Path, email: str) -> Optional[Path]:
    if not doi:
        return None
    try:
        r = requests.get(f"https://api.unpaywall.org/v2/{doi}", params={"email": email}, timeout=10)
        if not r.ok:
            return None
        pdf_url = (r.json().get("best_oa_location") or {}).get("url_for_pdf")
        if not pdf_url:
            return None
        pdf_resp = requests.get(pdf_url, timeout=20)
        if pdf_resp.ok and "pdf" in pdf_resp.headers.get("Content-Type", "").lower():
            out_path.write_bytes(pdf_resp.content)
            return out_path
    except Exception:
        return None
    return None


def scrape_ffr_literature(
    cfg: Settings,
    queries: Optional[List[str]] = None,
    max_results: int = 10,
    download_pdfs: bool = False,
) -> Path:
    """Fetch infant FFR & neurodevelopment abstracts from PubMed and save as JSON."""
    cfg.papers_dir.mkdir(parents=True, exist_ok=True)
    seen: Dict[str, Dict] = {}

    for q in queries or DEFAULT_FFR_QUERIES:
        print(f"[PubMed] Searching: {q}")
        pmids = search_pubmed_ids(q, max_results=max_results, email=cfg.pubmed_email)
        new_ids = [pid for pid in pmids if pid not in seen]
        for art in fetch_pubmed_articles(new_ids, email=cfg.pubmed_email):
            art["query"] = q
            seen[art["pmid"]] = art
            if download_pdfs and art.get("doi"):
                pdf_file = cfg.papers_dir / f"pmid_{art['pmid']}.pdf"
                if not pdf_file.exists():
                    try_download_oa_pdf(art["doi"], pdf_file, cfg.pubmed_email)
        time.sleep(0.4)

    out_json = cfg.papers_dir / "pubmed_ffr_abstracts.json"
    out_json.write_text(json.dumps(list(seen.values()), indent=2), encoding="utf-8")
    print(f"[PubMed] Saved {len(seen)} unique infant FFR articles -> {out_json}")
    return out_json


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch infant FFR neurodevelopment literature from PubMed.")
    parser.add_argument("--max_results", type=int, default=10)
    parser.add_argument("--download_pdfs", action="store_true")
    args = parser.parse_args()
    scrape_ffr_literature(Settings(), max_results=args.max_results, download_pdfs=args.download_pdfs)

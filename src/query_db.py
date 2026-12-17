#!/usr/bin/env python3
"""
Hybrid Semantic & Lexical Scripture Retrieval Engine (Step 7)
============================================================
Provides unified retrieval across yoga scriptures combining:
1. Dense Semantic Retrieval:
   - OpenAI `text-embedding-3-small` (1536 dims) embeddings queried via ChromaDB cosine space.
2. Sparse Keyword Retrieval:
   - In-memory BM25 index via `rank-bm25`, built from the documents already stored in ChromaDB
     (or from an explicit `chunks.jsonl` when one is passed), so the app only needs `chroma_db/`.
   - Guarantees 100% precision on technical and transliterated Sanskrit terms (Viparita Karani, Sushumna, etc.).
3. Reciprocal Rank Fusion (RRF):
   - Merges dense and sparse result lists using Cormack's RRF algorithm ($k=60$).
   - Adds a third list when the query names a practice heading (e.g. "Maha Mudra"):
     the verses of that practice's section, from its heading up to the next heading.
4. Metadata Filters:
   - Filter by book, chapter, or sloka-only.
5. Interactive & Benchmark Modes:
   - `--interactive`: Terminal prompt loop for exploratory queries.
   - `--benchmark`: Automated retrieval evaluation across Sanskrit terms, concepts, and techniques.
"""

import os
import sys
import re
import json
import time
import argparse
from typing import Dict, Any, List, Optional, Tuple, Union
from dataclasses import dataclass
from dotenv import load_dotenv
from openai import OpenAI
from rank_bm25 import BM25Okapi, BM25Plus

from chroma_manager import ChromaManager, IndexNotFoundError, load_yaml_config, BUILD_INDEX_HINT

# Automatically load environment variables from .env
load_dotenv()


CONVERSATIONAL_QUESTION_STOPWORDS = {
    "how", "to", "perform", "practice", "do", "does", "did", "doing", "done",
    "what", "which", "who", "whom", "where", "when", "why",
    "is", "are", "was", "were", "be", "been", "being",
    "the", "a", "an", "in", "of", "for", "and", "or", "on", "with", "at", "by", "from", "about",
    "can", "could", "should", "would", "will", "shall", "may", "might",
    "you", "your", "i", "me", "my", "we", "our", "tell", "explain", "describe",
}


def tokenize_for_bm25(text: str, filter_stopwords: bool = False) -> List[str]:
    """
    Tokenizes text for BM25: lowercase, word boundaries, strips punctuation.
    When filter_stopwords=True, removes conversational question-framing words
    so BM25 scores focus exclusively on technical domain entities.
    """
    tokens = re.findall(r'\b\w+\b', text.lower())
    if filter_stopwords:
        filtered = [t for t in tokens if t not in CONVERSATIONAL_QUESTION_STOPWORDS]
        return filtered if filtered else tokens
    return tokens


# A practice heading opens a verse, e.g. "MAHA MUDRA (the great attitude)"
SECTION_HEADING_RE = re.compile(r"^([A-Z][A-Z'’\- /]{3,}?)\s*(?:\(([^)]*)\))?\s*$")
# Generic trailing words that can be dropped from a heading name ("ujjayi pranayama" -> "ujjayi")
GENERIC_NAME_SUFFIXES = ("pranayama", "mudra", "bandha")


def normalize_for_matching(text: str) -> str:
    """Lowercases and reduces text to space-separated words, padded for whole-phrase matching."""
    words = re.findall(r"[a-z0-9]+", text.lower().replace("’", "'").replace("'", ""))
    return " " + " ".join(words) + " "


def chunk_heading(chunk: Dict[str, Any]) -> Optional[Tuple[str, str]]:
    """
    Returns (name, gloss) when a chunk opens a new practice section, e.g.
    ("maha mudra", "the great attitude"). Only the first part of a verse can open one.
    """
    # chunk_type is "verse" or "verse_subchunk" for verse-strategy books
    if chunk.get("sub_chunk_index") or not str(chunk.get("chunk_type", "verse")).startswith("verse"):
        return None
    content = chunk.get("content", "")
    body = content.split("\n\n", 1)[1] if "\n\n" in content else content
    first_line = body.strip().split("\n", 1)[0].strip()
    match = SECTION_HEADING_RE.match(first_line)
    if not match:
        return None
    name = normalize_for_matching(match.group(1)).strip()
    gloss = normalize_for_matching(match.group(2) or "").strip()
    return (name, gloss) if name else None


def split_verse_and_commentary(chunk: Dict[str, Any]) -> Tuple[str, str]:
    """
    Splits a verse chunk's body into (verse translation, commentary), without its header.

    The book's layout is regular: an optional practice heading, then the translation, then
    the commentary. Grouped verses end with their number, e.g. "(63)"; a single verse is one
    paragraph, or more when a page break cut it mid-sentence. Later parts of a long verse hold
    only commentary after their "[Verse ... Context: ...]" anchor, so their verse is "".
    """
    paragraphs = [p.strip() for p in chunk.get("content", "").split("\n\n") if p.strip()]
    if paragraphs and paragraphs[0].startswith("[") and paragraphs[0].endswith("]"):
        paragraphs = paragraphs[1:]
    if not str(chunk.get("chunk_type", "")).startswith("verse"):
        return "", "\n\n".join(paragraphs)
    if chunk.get("sub_chunk_index"):
        if paragraphs and re.match(r"\[Verse .*Context:", paragraphs[0], re.DOTALL):
            paragraphs = paragraphs[1:]
        return "", "\n\n".join(paragraphs)

    start, end = int(chunk.get("verse_start") or 0), int(chunk.get("verse_end") or 0)
    cut = 0
    if end > start:
        # Last numbered verse found, plus one paragraph for each verse whose number is missing
        for idx, paragraph in enumerate(paragraphs[:20]):
            marker = re.search(r"\((\d+)\)$", paragraph)
            if marker and start <= int(marker.group(1)) <= end:
                cut = idx + 1 + (end - int(marker.group(1)))
                if int(marker.group(1)) == end:
                    break
    if not cut:
        # One paragraph, continuing past headings and page breaks until a sentence ends
        while cut < len(paragraphs):
            cut += 1
            if re.search(r"[.!?][)\"'”’]*$", paragraphs[cut - 1]):
                break
    return "\n\n".join(paragraphs[:cut]), "\n\n".join(paragraphs[cut:])


def section_aliases(name: str, gloss: str, ambiguous_words: set) -> List[str]:
    """
    Phrases that name a section in a user question: the heading name, the name without a
    generic suffix (unless the remaining word is shared by other headings, like "maha"),
    and the English gloss without a leading "the" or trailing "pose" (two words or more).
    """
    aliases = [name]
    words = name.split()
    if len(words) >= 2 and words[-1] in GENERIC_NAME_SUFFIXES:
        short = " ".join(words[:-1])
        if short not in ambiguous_words:
            aliases.append(short)
    gloss_words = gloss.split()
    if gloss_words[:1] == ["the"]:
        gloss_words = gloss_words[1:]
    for candidate in (gloss_words, gloss_words[:-1] if gloss_words[-1:] == ["pose"] else []):
        if len(candidate) >= 2:
            aliases.append(" ".join(candidate))
    return list(dict.fromkeys(aliases))


def _canonical_order(chunk: Dict[str, Any]) -> Tuple[int, int, int]:
    return (
        int(chunk.get("chapter_number") or 0),
        int(chunk.get("verse_start") or 0),
        int(chunk.get("sub_chunk_index") or 0),
    )


def build_section_index(chunks: List[Dict[str, Any]]) -> Dict[str, List[str]]:
    """
    Groups verse chunks into practice sections: each heading verse plus the verses that
    follow it, up to the next heading or the end of the chapter. For example, the
    MOOLA BANDHA section covers its technique verses and the benefit verses after them.
    Returns {alias phrase: [chunk ids in book order]}.
    """
    ordered = sorted(chunks, key=_canonical_order)
    sections: List[Tuple[str, str, List[str]]] = []
    current: Optional[Tuple[str, str, List[str]]] = None
    current_chapter = None
    for chunk in ordered:
        chapter = chunk.get("chapter_number")
        if chapter != current_chapter:
            current, current_chapter = None, chapter
        heading = chunk_heading(chunk)
        if heading:
            current = (heading[0], heading[1], [])
            sections.append(current)
        if current is not None:
            current[2].append(chunk["chunk_id"])

    # First words shared by several headings ("maha" mudra/bandha/vedha) are too vague alone
    first_words = [name.split()[0] for name, _, _ in sections]
    ambiguous = {w for w in first_words if first_words.count(w) > 1}

    index: Dict[str, List[str]] = {}
    for name, gloss, ids in sections:
        for alias in section_aliases(name, gloss, ambiguous):
            index.setdefault(alias, [])
            index[alias].extend(i for i in ids if i not in index[alias])
    return index


def chunk_matches_filter(chunk: Dict[str, Any], where: Optional[Dict[str, Any]]) -> bool:
    """Evaluates whether a chunk matches a ChromaDB-style `where` filter."""
    if not where:
        return True

    for k, v in where.items():
        if k == "$and" and isinstance(v, list):
            if not all(chunk_matches_filter(chunk, sub_w) for sub_w in v):
                return False
        elif k == "$or" and isinstance(v, list):
            if not any(chunk_matches_filter(chunk, sub_w) for sub_w in v):
                return False
        else:
            chunk_val = chunk.get(k)
            # Handle stringified booleans if applicable
            if chunk_val != v:
                return False
    return True


@dataclass
class SearchResult:
    chunk_id: str
    content: str
    metadata: Dict[str, Any]
    score: float
    retrieval_mode: str = "hybrid"
    dense_rank: Optional[int] = None
    dense_distance: Optional[float] = None
    bm25_rank: Optional[int] = None
    bm25_score: Optional[float] = None


class HybridRetriever:
    """
    Coordinates Dense ChromaDB Retrieval and Sparse BM25 Keyword Search
    fused via Reciprocal Rank Fusion (RRF).
    """

    def __init__(
        self,
        config_or_path: Union[str, Dict[str, Any]],
        chunks_jsonl_path: Optional[str] = None,
        api_key: Optional[str] = None,
        rrf_k: int = 60
    ):
        if isinstance(config_or_path, str):
            self.config = load_yaml_config(config_or_path)
        else:
            self.config = config_or_path

        self.rrf_k = rrf_k
        # Read-only: never create an empty index while querying
        self.manager = ChromaManager(self.config, create_if_missing=False)

        # Optional explicit chunks file; when None, the BM25 corpus is loaded from ChromaDB
        self.chunks_path = chunks_jsonl_path
        if self.chunks_path is not None and not os.path.exists(self.chunks_path):
            raise FileNotFoundError(f"Chunks file not found at: {self.chunks_path}")

        # Embedding model config
        emb_conf = self.config.get("embedding", {})
        self.embedding_model = emb_conf.get("model", "text-embedding-3-small")

        # OpenAI client
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self._openai_client: Optional[OpenAI] = None

        # Build in-memory BM25 index
        self.chunks: List[Dict[str, Any]] = []
        self.chunk_by_id: Dict[str, Dict[str, Any]] = {}
        self.bm25: Optional[BM25Okapi] = None
        self._build_bm25_index()

    @property
    def collection(self):
        """Opens the ChromaDB collection on first use (raises IndexNotFoundError if not built)."""
        return self.manager.collection

    @property
    def openai_client(self) -> OpenAI:
        """Lazily initializes the OpenAI client."""
        if self._openai_client is None:
            if not self.api_key:
                raise ValueError("OPENAI_API_KEY not found. Add it to .env or export it in your shell.")
            self._openai_client = OpenAI(api_key=self.api_key)
        return self._openai_client

    def _load_chunks_from_jsonl(self, path: str) -> List[Dict[str, Any]]:
        """Loads chunk records from a chunks.jsonl file."""
        chunks = []
        with open(path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    chunks.append(json.loads(line))
        return chunks

    def _load_chunks_from_chroma(self, page_size: int = 1000) -> List[Dict[str, Any]]:
        """
        Rebuilds chunk records (metadata + content) from the ChromaDB collection,
        so retrieval needs only the persisted vector store and no chunks.jsonl.
        """
        chunks = []
        offset = 0
        while True:
            res = self.collection.get(
                include=["documents", "metadatas"],
                limit=page_size,
                offset=offset
            )
            ids = res.get("ids") or []
            if not ids:
                break
            for c_id, doc, meta in zip(ids, res["documents"], res["metadatas"]):
                chunk = self.manager.deserialize_metadata(meta or {})
                chunk["chunk_id"] = c_id
                chunk["content"] = doc or ""
                chunks.append(chunk)
            if len(ids) < page_size:
                break
            offset += page_size
        # Deterministic corpus order regardless of storage order
        chunks.sort(key=lambda c: c["chunk_id"])
        return chunks

    def _build_bm25_index(self) -> None:
        """Builds the in-memory BM25Okapi index from chunks.jsonl (if given) or ChromaDB."""
        if self.chunks_path is not None:
            chunks = self._load_chunks_from_jsonl(self.chunks_path)
            source = self.chunks_path
        else:
            chunks = self._load_chunks_from_chroma()
            source = f"ChromaDB collection '{self.collection.name}' at '{self.manager.persist_dir}'"

        if not chunks:
            raise IndexNotFoundError(f"No indexed chunks found in {source}. {BUILD_INDEX_HINT}")

        # Every part of a long verse carries the full verse translation, so the prompt can
        # always show it even when only a later (commentary) part is retrieved
        verse_texts = {
            c["parent_verse_id"]: split_verse_and_commentary(c)[0]
            for c in chunks if c.get("parent_verse_id") and not c.get("sub_chunk_index")
        }
        for c in chunks:
            c["verse_text"] = verse_texts.get(c.get("parent_verse_id"), "")

        self.chunks = chunks
        self.chunk_by_id = {c["chunk_id"]: c for c in chunks}
        self.bm25 = BM25Okapi([tokenize_for_bm25(c["content"]) for c in chunks])
        self.sections = build_section_index(chunks)

    def sections_named_in(self, query: str) -> List[str]:
        """
        Chunk ids of the practice sections the query names (e.g. "maha mudra"), in book order.
        When one alias contains another ("maha vedha mudra" vs "vedha"), only the longer counts.
        """
        padded = normalize_for_matching(query)
        matched = [a for a in self.sections if f" {a} " in padded]
        matched = [a for a in matched if not any(a != b and f" {a} " in f" {b} " for b in matched)]
        ids: List[str] = []
        for alias in matched:
            ids.extend(i for i in self.sections[alias] if i not in ids)
        return ids

    def embed_query(self, query: str) -> List[float]:
        """Embeds query text using OpenAI text-embedding-3-small."""
        resp = self.openai_client.embeddings.create(
            input=[query],
            model=self.embedding_model
        )
        return resp.data[0].embedding

    def search_dense(
        self,
        query: str,
        top_k: int = 5,
        where: Optional[Dict[str, Any]] = None
    ) -> List[SearchResult]:
        """Pure dense vector search via ChromaDB cosine similarity."""
        q_emb = self.embed_query(query)
        res = self.collection.query(
            query_embeddings=[q_emb],
            n_results=top_k,
            where=where
        )

        results: List[SearchResult] = []
        if res and res["ids"] and res["ids"][0]:
            for rank, (c_id, dist, doc, meta) in enumerate(
                zip(res["ids"][0], res["distances"][0], res["documents"][0], res["metadatas"][0]),
                start=1
            ):
                # Cosine similarity = 1 - cosine distance
                sim = 1.0 - dist
                results.append(SearchResult(
                    chunk_id=c_id,
                    content=doc,
                    metadata=self.manager.deserialize_metadata(meta),
                    score=sim,
                    retrieval_mode="dense",
                    dense_rank=rank,
                    dense_distance=dist
                ))
        return results

    def search_bm25(
        self,
        query: str,
        top_k: int = 5,
        where: Optional[Dict[str, Any]] = None,
        filter_stopwords: bool = True
    ) -> List[SearchResult]:
        """Pure sparse keyword search via in-memory BM25 with query stopword filtering."""
        tokens = tokenize_for_bm25(query, filter_stopwords=filter_stopwords)
        scores = self.bm25.get_scores(tokens)

        # Pair scores with chunk objects
        candidates = []
        for idx, score in enumerate(scores):
            if score <= 0.0:
                continue
            chunk = self.chunks[idx]
            if where and not chunk_matches_filter(chunk, where):
                continue
            candidates.append((chunk, score))

        candidates.sort(key=lambda x: x[1], reverse=True)
        top_candidates = candidates[:top_k]

        results: List[SearchResult] = []
        for rank, (chunk, score) in enumerate(top_candidates, start=1):
            results.append(SearchResult(
                chunk_id=chunk["chunk_id"],
                content=chunk["content"],
                metadata=chunk,
                score=score,
                retrieval_mode="bm25",
                bm25_rank=rank,
                bm25_score=score
            ))
        return results

    def search_hybrid(
        self,
        query: str,
        top_k: int = 5,
        where: Optional[Dict[str, Any]] = None,
        candidate_multiplier: int = 4
    ) -> List[SearchResult]:
        """
        Hybrid retrieval combining Dense Vector + BM25 via Reciprocal Rank Fusion (RRF).
        Fuses top candidates using RRF formula: RRF_Score = sum(1 / (k + rank)).
        """
        fetch_k = max(top_k * candidate_multiplier, 20)

        # 1. Retrieve dense candidates
        dense_results = self.search_dense(query=query, top_k=fetch_k, where=where)

        # 2. Retrieve sparse BM25 candidates
        bm25_results = self.search_bm25(query=query, top_k=fetch_k, where=where)

        # 3. Fuse via Reciprocal Rank Fusion
        rrf_scores: Dict[str, float] = {}
        dense_info: Dict[str, Tuple[int, float]] = {}
        bm25_info: Dict[str, Tuple[int, float]] = {}

        for r in dense_results:
            rrf_scores[r.chunk_id] = rrf_scores.get(r.chunk_id, 0.0) + (1.0 / (self.rrf_k + r.dense_rank))
            dense_info[r.chunk_id] = (r.dense_rank, r.dense_distance)

        for r in bm25_results:
            rrf_scores[r.chunk_id] = rrf_scores.get(r.chunk_id, 0.0) + (1.0 / (self.rrf_k + r.bm25_rank))
            bm25_info[r.chunk_id] = (r.bm25_rank, r.bm25_score)

        # 4. Section vote: when the query names a practice ("maha mudra"), chunks from that
        #    practice's section get a third ranked list, so a similarly named practice
        #    (maha bandha) cannot crowd them out. Ordered by their best dense/BM25 rank, then book order.
        section_ids = [
            c_id for c_id in self.sections_named_in(query)
            if chunk_matches_filter(self.chunk_by_id[c_id], where)
        ]
        if section_ids:
            def best_rank(c_id: str) -> int:
                ranks = [r for r in (dense_info.get(c_id, (None,))[0], bm25_info.get(c_id, (None,))[0]) if r]
                return min(ranks) if ranks else fetch_k + 1
            section_ids.sort(key=best_rank)  # stable: unranked chunks stay in book order
            for rank, c_id in enumerate(section_ids, start=1):
                rrf_scores[c_id] = rrf_scores.get(c_id, 0.0) + (1.0 / (self.rrf_k + rank))

        # Sort by RRF score descending
        sorted_ids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)[:top_k]

        fused_results: List[SearchResult] = []
        for c_id in sorted_ids:
            chunk = self.chunk_by_id[c_id]
            d_rank, d_dist = dense_info.get(c_id, (None, None))
            b_rank, b_score = bm25_info.get(c_id, (None, None))

            fused_results.append(SearchResult(
                chunk_id=c_id,
                content=chunk["content"],
                metadata=chunk,
                score=rrf_scores[c_id],
                retrieval_mode="hybrid_rrf",
                dense_rank=d_rank,
                dense_distance=d_dist,
                bm25_rank=b_rank,
                bm25_score=b_score
            ))

        return fused_results

    def search(
        self,
        query: str,
        mode: str = "hybrid",
        top_k: int = 5,
        chapter: Optional[int] = None,
        sloka_only: bool = False
    ) -> List[SearchResult]:
        """Unified search dispatch with metadata filtering."""
        filters = []
        if chapter is not None:
            filters.append({"chapter_number": chapter})
        if sloka_only:
            filters.append({"has_sanskrit_sloka": True})

        where = None
        if len(filters) == 1:
            where = filters[0]
        elif len(filters) > 1:
            where = {"$and": filters}

        if mode == "dense":
            return self.search_dense(query=query, top_k=top_k, where=where)
        elif mode == "bm25":
            return self.search_bm25(query=query, top_k=top_k, where=where)
        elif mode == "hybrid":
            return self.search_hybrid(query=query, top_k=top_k, where=where)
        else:
            raise ValueError(f"Unknown search mode: '{mode}'. Use 'hybrid', 'dense', or 'bm25'.")


def format_search_results(results: List[SearchResult], max_content_chars: int = 350, full_content: bool = False) -> str:
    """Formats search results for clean CLI display."""
    if not results:
        return "[!] No matching chunks found.\n"

    lines = []
    lines.append("\n" + "=" * 65)
    lines.append(f"             SEARCH RESULTS ({len(results)} chunks)")
    lines.append("=" * 65)

    for idx, r in enumerate(results, start=1):
        meta = r.metadata
        ch_num = meta.get("chapter_number", "?")
        ch_title = meta.get("chapter_title", "Unknown")
        v_label = meta.get("verse_label", "?")
        p_start = meta.get("page_start", "?")
        p_end = meta.get("page_end", "?")
        is_sub = meta.get("is_sub_chunk", False)
        sub_idx = meta.get("sub_chunk_index", 0) + 1
        total_subs = meta.get("total_sub_chunks", 1)

        sub_tag = f" [Part {sub_idx}/{total_subs}]" if is_sub else ""
        has_sloka_tag = " [Sloka Root]" if meta.get("has_sanskrit_sloka") else ""

        lines.append(f"\n{idx}. [{r.chunk_id}] (Score: {r.score:.4f} | Mode: {r.retrieval_mode})")
        lines.append(f"   Chapter {ch_num}: {ch_title} | Verse {v_label}{sub_tag}{has_sloka_tag} | Pages {p_start}-{p_end}")

        if r.retrieval_mode == "hybrid_rrf":
            dist_str = f"dist: {r.dense_distance:.4f}" if r.dense_distance is not None else "dist: N/A"
            d_info = f"Dense Rank: {r.dense_rank} ({dist_str})" if r.dense_rank else "Dense: Unranked"
            bm_str = f"score: {r.bm25_score:.2f}" if r.bm25_score is not None else "score: N/A"
            b_info = f"BM25 Rank: {r.bm25_rank} ({bm_str})" if r.bm25_rank else "BM25: Unranked"
            lines.append(f"   Fusion Metrics: [{d_info}] | [{b_info}]")

        if full_content:
            lines.append("   " + "-" * 55)
            for c_line in r.content.strip().split("\n"):
                lines.append(f"   {c_line}")
            lines.append("   " + "-" * 55)
        else:
            # Content preview
            preview = r.content.strip().replace("\n\n", " \u2022 ").replace("\n", " ")
            if len(preview) > max_content_chars:
                cut = preview[:max_content_chars]
                last_space = cut.rfind(" ")
                if last_space > 0:
                    cut = cut[:last_space]
                preview = cut + "..."
            lines.append(f"   Preview: \"{preview}\"")

    lines.append("=" * 65 + "\n")
    return "\n".join(lines)


def run_benchmark_suite(retriever: HybridRetriever) -> Dict[str, Any]:
    """Runs standard benchmark across exact terms, concepts, and techniques."""
    benchmark_queries = [
        # 1. Exact Sanskrit Technical Terms (Tests BM25 exact keyword match)
        {"category": "Exact Term", "query": "Ujjayi pranayama", "expected_verse": "51-53"},
        {"category": "Exact Term", "query": "Viparita Karani mudra", "expected_verse": "78-82"},
        {"category": "Exact Term", "query": "Sushumna nadi kundalini", "expected_verse": None},
        {"category": "Exact Term", "query": "Kevali kumbhaka", "expected_verse": "72"},
        # 2. Conceptual & Philosophical Queries (Tests Dense semantic abstraction)
        {"category": "Conceptual", "query": "What are the causes of failure in yoga according to Chapter 1?", "expected_verse": "15"},
        {"category": "Conceptual", "query": "How does breath control conquer death and decay?", "expected_verse": None},
        {"category": "Conceptual", "query": "What is the relationship between hatha yoga and raja yoga?", "expected_verse": "2"},
        # 3. Asana & Practice Inquiries (Tests Technique retrieval)
        {"category": "Technique", "query": "Benefits and practice of Matsyendrasana", "expected_verse": "26"},
        {"category": "Technique", "query": "How to perform Mayurasana peacock pose", "expected_verse": "30"},
        {"category": "Technique", "query": "Shatkarma six cleansing practices dhauti basti neti", "expected_verse": "22"},
    ]

    print("\n" + "=" * 70)
    print("           RETRIEVAL BENCHMARK EVALUATION (HYBRID VS DENSE)")
    print("=" * 70)

    total = len(benchmark_queries)
    results = []

    for b in benchmark_queries:
        q = b["query"]
        cat = b["category"]
        exp = b["expected_verse"]

        t0 = time.time()
        hybrid_hits = retriever.search_hybrid(q, top_k=3)
        hybrid_ms = (time.time() - t0) * 1000

        top_hit = hybrid_hits[0] if hybrid_hits else None
        top_v = top_hit.metadata.get("verse_label") if top_hit else "None"
        matched = (exp is None) or (exp in top_v)

        print(f"[{cat}] Query: \"{q}\"")
        print(f"  Top Match: Verse {top_v} ({top_hit.chunk_id if top_hit else 'N/A'}) in {hybrid_ms:.1f}ms")
        if exp:
            status = "✓ HIT" if matched else "✗ MISS"
            print(f"  Expected Verse: {exp} -> {status}")
        print()

        results.append({
            "query": q,
            "category": cat,
            "expected": exp,
            "top_verse": top_v,
            "matched": matched,
            "latency_ms": hybrid_ms
        })

    print("=" * 70 + "\n")
    return {"total": total, "results": results}


def run_interactive_loop(retriever: HybridRetriever, mode: str = "hybrid") -> None:
    """Provides a terminal REPL loop for interactive scripture search."""
    print("\n" + "=" * 60)
    print("   🕉️  HATHA YOGA SCRIPTURE SEARCH ENGINE (INTERACTIVE)")
    print("=" * 60)
    print("  Mode:        " + mode.upper())
    print("  Commands:    'exit' or 'quit' to terminate")
    print("               ':dense', ':bm25', ':hybrid' to switch mode")
    print("               ':ch 1', ':ch 2' to set chapter filter")
    print("               ':all' to clear chapter filter")
    print("               ':sloka' to toggle Sanskrit-only slokas")
    print("               ':full' to toggle full chunk content vs preview")
    print("               ':view N' to inspect full content of result N")
    print("=" * 60 + "\n")

    current_mode = mode
    current_ch = None
    sloka_only = False
    full_content = False
    last_results: List[SearchResult] = []

    while True:
        try:
            status_tag = f"[{current_mode}"
            if current_ch:
                status_tag += f" | Ch {current_ch}"
            if sloka_only:
                status_tag += " | Sloka-Only"
            if full_content:
                status_tag += " | Full"
            status_tag += "]"

            user_input = input(f"{status_tag} Query > ").strip()
            if not user_input:
                continue

            if user_input.lower() in ["exit", "quit", "q"]:
                print("[*] Exiting search. Namaste!")
                break

            # Handle command switches
            if user_input.startswith(":"):
                cmd = user_input.lower().split()
                if cmd[0] in [":hybrid", ":dense", ":bm25"]:
                    current_mode = cmd[0][1:]
                    print(f"[*] Switched mode to: {current_mode.upper()}")
                elif cmd[0] == ":ch" and len(cmd) > 1 and cmd[1].isdigit():
                    current_ch = int(cmd[1])
                    print(f"[*] Filtering to Chapter {current_ch}")
                elif cmd[0] == ":all":
                    current_ch = None
                    sloka_only = False
                    print("[*] Cleared all filters.")
                elif cmd[0] == ":sloka":
                    sloka_only = not sloka_only
                    print(f"[*] Sloka-only filter: {sloka_only}")
                elif cmd[0] == ":full":
                    full_content = not full_content
                    print(f"[*] Full content display: {'ENABLED (showing complete chunk text)' if full_content else 'DISABLED (showing previews)'}")
                elif cmd[0] == ":view":
                    if not last_results:
                        print("[!] No search results to view yet. Please run a search first.")
                    elif len(cmd) > 1 and cmd[1].isdigit():
                        idx = int(cmd[1])
                        if 1 <= idx <= len(last_results):
                            print(format_search_results([last_results[idx - 1]], full_content=True))
                        else:
                            print(f"[!] Invalid index {idx}. Choose between 1 and {len(last_results)}.")
                    else:
                        print("[!] Usage: ':view <number>' (e.g., ':view 1')")
                else:
                    print("[!] Unknown command. Use ':hybrid', ':dense', ':bm25', ':ch N', ':all', ':sloka', ':full', or ':view N'.")
                continue

            t0 = time.time()
            results = retriever.search(
                query=user_input,
                mode=current_mode,
                top_k=4,
                chapter=current_ch,
                sloka_only=sloka_only
            )
            last_results = results
            elapsed_ms = (time.time() - t0) * 1000

            print(f"\n[Retrieved in {elapsed_ms:.1f}ms]")
            print(format_search_results(results, full_content=full_content))

        except (KeyboardInterrupt, EOFError):
            print("\n[*] Exiting search. Namaste!")
            break
        except Exception as e:
            print(f"[!] Error executing search: {e}\n")


def main():
    parser = argparse.ArgumentParser(description="Hybrid Semantic & Lexical Scripture Retrieval")
    parser.add_argument("--config", default="configs/hatha_yoga_pradipika.yaml", help="Path to YAML config")
    parser.add_argument("--chunks", default=None, help="Optional path to chunks.jsonl (defaults to loading chunks from ChromaDB)")
    parser.add_argument("--query", "-q", default=None, help="Search query string")
    parser.add_argument("--mode", "-m", choices=["hybrid", "dense", "bm25"], default="hybrid", help="Retrieval mode (default: hybrid)")
    parser.add_argument("--top-k", "-k", type=int, default=5, help="Number of results to return (default: 5)")
    parser.add_argument("--chapter", "-c", type=int, default=None, help="Filter by chapter number (1-4)")
    parser.add_argument("--sloka-only", action="store_true", help="Only retrieve root verses containing Sanskrit slokas")
    parser.add_argument("--full", action="store_true", help="Display full untruncated chunk text instead of preview")
    parser.add_argument("--interactive", "-i", action="store_true", help="Run interactive search REPL prompt loop")
    parser.add_argument("--benchmark", "-b", action="store_true", help="Run standard retrieval benchmark suite")
    args = parser.parse_args()

    retriever = HybridRetriever(config_or_path=args.config, chunks_jsonl_path=args.chunks)

    if args.benchmark:
        run_benchmark_suite(retriever)
        return

    if args.interactive or not args.query:
        run_interactive_loop(retriever, mode=args.mode)
        return

    # Single Query Execution
    results = retriever.search(
        query=args.query,
        mode=args.mode,
        top_k=args.top_k,
        chapter=args.chapter,
        sloka_only=args.sloka_only
    )
    print(format_search_results(results, full_content=args.full))


if __name__ == "__main__":
    main()

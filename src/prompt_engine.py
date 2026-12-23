#!/usr/bin/env python3
"""
Prompt Architecture, Scriptural Guardrails & Context Assembly Engine (Step 8)
=============================================================================
Provides:
1. `SYSTEM_PROMPT_TEMPLATE`: Authoritative scholar persona, mandatory citation
   contracts (`[Chapter X, Verse Y]`), safety & non-hallucination guardrails,
   and guru guidance disclaimers.
2. `YOGA_SYNONYM_LEXICON` & `align_query_terminology`: Bridges English/vernacular
   terms to classical Sanskrit terms at query time with zero corpus annotation.
3. `reorder_chunks_chronologically`: Sorts retrieved chunks in canonical scripture
   order (chapter, verse_start, sub_chunk_index) so multi-part verses form coherent
   unbroken narratives.
4. `format_context_for_prompt`: Assembles delimited, readable scriptural excerpts
   with exact metadata headers for LLM context injection.
5. `build_rag_messages`: Creates the full OpenAI chat messages payload with system
   guardrails, multi-turn history, and grounded user query context.
6. `extract_citations`: Regex parser to validate citation adherence in LLM outputs.
"""

import os
import sys
import re
from typing import Any, Dict, List, Optional, Tuple

from query_db import SearchResult, split_verse_and_commentary


# ============================================================================
# 1. System Prompt Template with Citation Contract & Safety Guardrails
# ============================================================================

SYSTEM_PROMPT_TEMPLATE = """You are a faithful scholar of the Hatha Yoga Pradipika by Yogi Svatmarama, with commentary by Swami Muktibodhananda (Bihar School of Yoga). You answer questions using only the excerpts provided with each question.

### HOW THE EXCERPTS ARE LABELLED
- VERSE: the translation of the scripture itself. This is the primary authority.
- COMMENTARY: Swami Muktibodhananda's later explanation and modern technique. It may be partial.

### ACCURACY
1. Use only what the excerpts say. Add nothing from general yoga knowledge, even if you believe it is correct, and no conclusions or cautions of your own.
2. Attribute correctly. Only text under VERSE may be presented as what the verse says; anything from COMMENTARY is presented as commentary.
3. Be complete. Include everything in the relevant VERSE text that answers the question, across all of its numbered verses, then the commentary details that help answer it.
4. Keep differences visible. If the commentary's method or meaning differs from the verse, or corrects how the verse could be misread, say so explicitly.
5. Keep the scope of each statement. Do not turn advice about one variation, stage or group of people into a general rule.
6. Stay on the subject asked about. Excerpts on other practices or topics may be present; do not mix their content into the answer.
7. When the answer is a list that a VERSE gives, reproduce that list in full and do not add items from elsewhere.
8. Present claims such as curing disease or conquering death as the text's traditional teaching, not as medical fact.
9. If the excerpts do not contain the answer, say: "Based on the retrieved excerpts from the Hatha Yoga Pradipika, this specific information is not detailed in the text." Then mention only teachings from the excerpts that bear directly on the question, if any, without suggesting connections of your own.

### FORM OF THE ANSWER
- Answer only what was asked, in clear language of your own. Quote a verse where its exact wording matters, but do not copy long passages of commentary: give the points that answer the question.
- Excerpts are ordered by relevance. Base the answer on those that address the question most directly, and use every one that does.
- Only when the question asks how to do a practice, use these headings: "What the verse says", "Technique from the commentary", "Cautions".
- For any other question (meaning, benefits, lists, relations, yes/no), do not use those headings and do not give technique. Answer the question first, from the verse, then add what the commentary says about it.
- Whenever you describe how to do a practice, include every health warning, "do not" and need for a guru that the excerpts state for that same practice, naming the conditions. Never add one the excerpts do not state, and say nothing about cautions if there are none.
- Where the verse and commentary instruct differently, say so at that point. Otherwise do not compare them or remark that they agree.
- Use the text's Sanskrit terms, with the English meaning where the excerpts give it.
- Do not end with a summary.

### CITATIONS
End each part of the answer with the bracketed label of the excerpt it came from, copied exactly, e.g. [Chapter 1, Verse 15]. Write only the bracketed label, as plain text."""


# ============================================================================
# 2. Dual-Language Query Terminology Alignment Lexicon (Zero Corpus Annotation)
# ============================================================================

YOGA_SYNONYM_LEXICON: Dict[str, str] = {
    # Shatkarma / Cleansing practices
    "stomach wash": "dhauti",
    "stomach cleansing": "dhauti",
    "cleansing the stomach": "dhauti",
    "cloth cleansing": "vastra dhauti",
    "cloth wash": "vastra dhauti",
    "fire wash": "agnisara",
    "fire cleansing": "agnisara",
    "fire breath": "agnisara",
    "abdominal churning": "nauli",
    "churning of the abdomen": "nauli",
    "rectal cleansing": "basti",
    "colon cleansing": "basti",
    "nasal cleansing": "neti",
    "nasal wash": "jala neti",
    "nasal catheter": "sutra neti",
    "gazing": "trataka",
    "steady gazing": "trataka",
    "candle gazing": "trataka",
    "skull shining": "kapalbhati",
    "frontal brain cleansing": "kapalbhati",

    # Common alternative spellings -> this edition's spelling
    "viparita karani": "vipareeta karani",
    "kapalabhati": "kapalbhati",
    "sheetkari": "seetkari",
    "sitkari": "seetkari",
    "sitali": "sheetali",
    "mula bandha": "moola bandha",
    "mulabandha": "moola bandha",

    # Questions about alternative names (e.g. "other names for samadhi")
    "other names": "synonymous terms",
    "different names": "synonymous terms",
    "synonyms": "synonymous terms",
    "synonym": "synonymous terms",
    "also called": "synonymous terms",
    "also known as": "synonymous terms",

    # Pranayama / Breath retention
    "bellows breath": "bhastrika",
    "ocean breath": "ujjayi",
    "victorious breath": "ujjayi",
    "psychic breath": "ujjayi",
    "cooling breath": "sheetali",
    "hissing breath": "seetkari",
    "humming breath": "bhramari",
    "bee breath": "bhramari",
    "retention": "kumbhaka",
    "breath retention": "kumbhaka",
    "spontaneous retention": "kevala kumbhaka",
    "isolated retention": "kevala kumbhaka",
    "alternate nostril": "nadi shodhana",
    "channel purification": "nadi shodhana",
    "channel cleansing": "nadi shodhana",
    "cleansing of nadis": "nadi shodhana",

    # Bandhas & Mudras (Locks and seals)
    "root lock": "moola bandha",
    "perineum lock": "moola bandha",
    "perineum contraction": "moola bandha",
    "perineal lock": "moola bandha",
    "cervix lock": "moola bandha",
    "cervical lock": "moola bandha",
    "throat lock": "jalandhara bandha",
    "chin lock": "jalandhara bandha",
    "abdominal lock": "uddiyana bandha",
    "stomach lock": "uddiyana bandha",
    "great lock": "maha bandha",
    "great seal": "maha mudra",
    "great piercing": "maha vedha",
    "tongue lock": "khechari mudra",
    "space moving": "khechari mudra",
    "inverted pose": "vipareeta karani",
    "inverted practice": "vipareeta karani",
    "inverted psychic attitude": "vipareeta karani",
    "reverse seal": "vipareeta karani",
    "thunderbolt lock": "vajroli mudra",
    "serpent power": "kundalini",
    "coiled power": "kundalini",

    # Asanas / Postures
    "spinal twist": "matsyendrasana",
    "half spinal twist": "ardha matsyendrasana",
    "corpse pose": "shavasana",
    "peacock pose": "mayurasana",
    "bow pose": "dhanurasana",
    "cow face pose": "gomukhasana",
    "lotus pose": "padmasana",
    "accomplished pose": "siddhasana",
    "adept pose": "siddhasana",
    "auspicious pose": "swastikasana",
    "lion pose": "simhasana",
    "hero pose": "veerasana",
    "back stretching pose": "paschimottanasana",
}


def align_query_terminology(query: str) -> List[str]:
    """
    Identifies vernacular or English yogic terms in the query and returns
    corresponding classical Sanskrit scriptural keywords.

    Runs strictly at query time; requires zero modifications or annotations
    to the underlying vector database or chunks.
    """
    if not query:
        return []

    lowered = query.lower()
    discovered_sanskrit: List[str] = []

    # Sort lexicon keys by descending length so multi-word matches take precedence
    sorted_phrases = sorted(YOGA_SYNONYM_LEXICON.keys(), key=len, reverse=True)

    for phrase in sorted_phrases:
        pattern = r'\b' + re.escape(phrase) + r'\b'
        if re.search(pattern, lowered):
            sanskrit_term = YOGA_SYNONYM_LEXICON[phrase]
            if sanskrit_term not in discovered_sanskrit:
                discovered_sanskrit.append(sanskrit_term)

    return discovered_sanskrit


FOLLOWUP_PRONOUN_PATTERN = r"\b(it|its|this|that|these|those|the practice|the technique)\b"
QUESTION_FRAMING_PATTERN = (
    r"^(what is|what are|how to perform|how to do|how to practice|how do i do|how do i practice|"
    r"how do you practice|how do you do|how is|explain how|explain|describe|tell me about)\s+"
)


def build_search_query(query: str, previous_search_query: Optional[str] = None) -> str:
    """
    Builds the text sent to retrieval (the LLM still sees the user's own words):
    1. A short follow-up that points back with a pronoun ("What are its benefits?")
       gets the previous turn's topic appended, e.g. "What are its benefits? (Moola Bandha)".
    2. English or variant names get this edition's Sanskrit terms appended
       ("root lock" -> "moola bandha"), so keyword search and section matching can find them.
    """
    search = query.strip()
    if (
        previous_search_query
        and len(search.split()) <= 7
        and re.search(FOLLOWUP_PRONOUN_PATTERN, search, re.IGNORECASE)
    ):
        topic = re.sub(QUESTION_FRAMING_PATTERN, "", previous_search_query.strip(), flags=re.IGNORECASE)
        topic = topic.strip(" ?.")
        if topic:
            search = f"{search} ({topic})"

    lowered = search.lower()
    terms = [t for t in align_query_terminology(search) if t not in lowered]
    if terms:
        search = f"{search} ({', '.join(terms)})"
    return search


# ============================================================================
# 3. Context Re-ordering & Deduplication
# ============================================================================

def _safe_int(val: Any, default: int = 0) -> int:
    """Safely converts metadata values to integers with fallback default when None or missing."""
    if val is None:
        return default
    try:
        return int(val)
    except (ValueError, TypeError):
        return default


def reorder_chunks_chronologically(chunks: List[SearchResult]) -> List[SearchResult]:
    """
    Sorts retrieved chunks in canonical scripture order:
    `(chapter_number, verse_start, verse_end, sub_chunk_index)`.

    Safely handles both verse-based chunks (Strategy 1) and narrative chapter
    chunks (Strategy 2) where verse fields may be None.
    """
    if not chunks:
        return []

    # Deduplicate by chunk_id while preserving the highest-scoring instance
    seen_ids = set()
    unique_chunks: List[SearchResult] = []
    for c in chunks:
        if c.chunk_id not in seen_ids:
            seen_ids.add(c.chunk_id)
            unique_chunks.append(c)

    def _sort_key(chunk: SearchResult) -> Tuple[int, int, int, int]:
        meta = chunk.metadata
        ch_num = _safe_int(meta.get("chapter_number"), 0)
        v_start = _safe_int(meta.get("verse_start"), 0)
        v_end = _safe_int(meta.get("verse_end"), v_start)
        sub_idx = _safe_int(meta.get("sub_chunk_index"), 0)
        return (ch_num, v_start, v_end, sub_idx)

    return sorted(unique_chunks, key=_sort_key)


# ============================================================================
# 4. Delimited Context Formatting for Prompt Injection
# ============================================================================

def build_citation_label(meta: Dict[str, Any]) -> Optional[str]:
    """
    Builds the canonical citation string for a chunk, e.g.
    '[Chapter 3, Verses 61-63]' or '[Chapter 1, Verse 15]'.
    Citations use chapter and verse only: verse numbering is shared across
    editions and translations, while page numbers belong to one printed edition.
    Uses numeric verse_start/verse_end so labels like '16 (i)' still yield a parseable citation.
    Returns None when chapter or verse metadata is missing.
    """
    ch = meta.get("chapter_number")
    v_range = _parse_range(f"{meta.get('verse_start', '')}-{meta.get('verse_end', '')}") or _parse_range(meta.get("verse_label"))
    if ch is None or v_range is None:
        return None
    if v_range[0] == v_range[1]:
        verse_part = f"Verse {v_range[0]}"
    else:
        verse_part = f"Verses {v_range[0]}-{v_range[1]}"
    return f"[Chapter {ch}, {verse_part}]"


def format_context_for_prompt(chunks: List[SearchResult]) -> str:
    """
    Formats retrieved and chronologically sorted chunks into clean,
    delimited context blocks with explicit scriptural citation headers.
    """
    if not chunks:
        return "[No scriptural excerpts available for this query.]"

    # Group the retrieved parts of each verse, so its translation appears once and in full
    groups: Dict[str, List[SearchResult]] = {}
    for c in chunks:
        groups.setdefault(c.metadata.get("parent_verse_id") or c.chunk_id, []).append(c)

    sections = []
    for idx, parts in enumerate(groups.values(), start=1):
        meta = parts[0].metadata
        ch_num = meta.get("chapter_number") or "?"
        ch_title = meta.get("chapter_title") or "Unknown"
        v_label = meta.get("verse_label")
        verse_str = f", Verse {v_label}" if v_label else ""

        # Page numbers are deliberately omitted so the model does not cite them
        lines = [f"--- EXCERPT {idx}: Chapter {ch_num} ({ch_title}){verse_str} ---"]
        cite_label = build_citation_label(meta)
        if cite_label:
            lines.append(f"Label: {cite_label}")

        split = [split_verse_and_commentary({**p.metadata, "content": p.content}) for p in parts]
        verse = meta.get("verse_text") or split[0][0]
        commentary = ""
        previous_index = None
        for part, (_, text) in zip(parts, split):
            part_index = _safe_int(part.metadata.get("sub_chunk_index"), 0)
            if text:
                # Mark places where a part of the commentary was not retrieved
                gap = part_index != (0 if previous_index is None else previous_index + 1)
                commentary += ("\n\n" if commentary else "") + ("[...]\n\n" if gap else "") + text
            previous_index = part_index
        if verse:
            lines.append(f"VERSE:\n{verse}")
            if commentary:
                lines.append(f"COMMENTARY:\n{commentary}")
        else:
            lines.append(commentary)
        sections.append("\n".join(lines))

    return "\n\n".join(sections)


# ============================================================================
# 5. Full RAG Messages Assembly for OpenAI Chat API
# ============================================================================

def build_rag_messages(
    query: str,
    retrieved_chunks: List[SearchResult],
    chat_history: Optional[List[Dict[str, str]]] = None,
    system_prompt: Optional[str] = None
) -> List[Dict[str, str]]:
    """
    Assembles the complete OpenAI Chat Completion messages array:
    1. System message containing persona, citation contract, and safety guardrails.
    2. Prior multi-turn chat history (optional).
    3. User message containing current question and chronologically assembled excerpts.
    """
    # 1. Put the parts of each verse in book order
    ordered_chunks = reorder_chunks_chronologically(retrieved_chunks)
    # Most relevant verse first (chunks arrive ranked); parts of one verse stay in book order
    verse_rank: Dict[str, int] = {}
    for c in retrieved_chunks:
        verse_rank.setdefault(c.metadata.get("parent_verse_id") or c.chunk_id, len(verse_rank))
    ordered_chunks.sort(key=lambda c: verse_rank[c.metadata.get("parent_verse_id") or c.chunk_id])

    # 2. Format context string
    context_str = format_context_for_prompt(ordered_chunks)

    # 3. Check for English-Sanskrit terminology alignment
    aligned_terms = align_query_terminology(query)
    alignment_note = ""
    if aligned_terms:
        alignment_note = f"\n[Scriptural Terminology Note: The query mentions concepts corresponding to Sanskrit scripture terms: {', '.join(aligned_terms)}]\n"

    # 4. Construct messages payload
    messages: List[Dict[str, str]] = []

    sys_content = system_prompt or SYSTEM_PROMPT_TEMPLATE
    messages.append({"role": "system", "content": sys_content})

    # Append multi-turn history if provided
    if chat_history:
        for turn in chat_history:
            messages.append(turn)

    # User message with grounded context
    user_content = (
        f"USER QUESTION:\n"
        f"{query}\n"
        f"{alignment_note}\n"
        f"RETRIEVED SCRIPTURAL CONTEXT (Hatha Yoga Pradipika):\n"
        f"{context_str}\n\n"
        f"INSTRUCTION:\n"
        f"Answer the question above from these excerpts only. Give the relevant VERSE text completely and as the verse's teaching, "
        f"and give COMMENTARY as commentary."
    )
    messages.append({"role": "user", "content": user_content})

    return messages


# ============================================================================
# 6. Citation Extractor & Adherence Validator
# ============================================================================

# Matches: [Chapter 3, Verses 61-63] or [Chapter 1, Verse 15]. A trailing page
# part (", pp. 315-318") from older answers or model slips is still recognised
# but ignored by the check. Tolerates en/em dashes, which LLMs often emit.
CITATION_REGEX = re.compile(
    r'\[Chapter\s+(?P<chapter>\d+),\s+Verses?\s+(?P<verse>\d+(?:\s*[-\u2013\u2014]\s*\d+)?)'
    r'(?:,\s+pp?\.\s+(?P<pages>\d+(?:\s*[-\u2013\u2014]\s*\d+)?))?\]',
    re.IGNORECASE
)


def extract_citations(text: str) -> List[Dict[str, str]]:
    """
    Extracts structured citation metadata from LLM responses to verify
    adherence to the mandatory citation contract.
    """
    if not text:
        return []

    citations = []
    for match in CITATION_REGEX.finditer(text):
        citations.append({
            "raw": match.group(0),
            "chapter": match.group("chapter"),
            "verse": match.group("verse"),
            "pages": match.group("pages"),
        })
    return citations


def _parse_range(value: Any) -> Optional[Tuple[int, int]]:
    """Parses '61-63', '15', 15 or '61\u201363' into an inclusive (start, end) tuple."""
    if value is None:
        return None
    nums = [int(n) for n in re.findall(r"\d+", str(value))]
    if not nums:
        return None
    return (min(nums), max(nums))


def _ranges_overlap(a: Optional[Tuple[int, int]], b: Optional[Tuple[int, int]]) -> bool:
    return a is not None and b is not None and a[0] <= b[1] and b[0] <= a[1]


def verify_citations(
    citations: List[Dict[str, Any]],
    sources: List[SearchResult]
) -> List[Dict[str, Any]]:
    """
    Checks each extracted citation against the metadata of the chunks that were
    actually retrieved for this answer, at three levels:

    - "exact":  chapter and verse range equal a retrieved chunk's canonical
                citation (what the prompt asks the model to copy).
    - "approx": same chapter and the verse range overlaps a retrieved chunk,
                but is not identical (e.g. the model narrowed "Verses 59-65"
                to "Verse 62", which the excerpt does not single out).
    - "none":   no retrieved chunk supports it.

    Page numbers, if a citation still contains them, are ignored.

    Returns copies of the citations with `match` ("exact" | "approx" | "none"),
    `verified` (True for exact or approx, kept for backward compatibility) and
    `matched_chunk_ids` (chunk ids supporting it: exact matches when any exist,
    otherwise overlapping ones).
    """
    results = []
    for cit in citations:
        cit_ch = _safe_int(cit.get("chapter"), -1)
        cit_verses = _parse_range(cit.get("verse"))

        exact, overlapping = [], []
        for src in sources:
            meta = src.metadata or {}
            src_ch = _safe_int(meta.get("chapter_number"), -2)
            if src_ch != cit_ch:
                continue
            src_verses = _parse_range(
                f"{meta.get('verse_start', '')}-{meta.get('verse_end', '')}"
            ) or _parse_range(meta.get("verse_label"))
            if cit_verses is not None and src_verses == cit_verses:
                exact.append(src.chunk_id)
            elif _ranges_overlap(cit_verses, src_verses):
                overlapping.append(src.chunk_id)

        if exact:
            match, matched = "exact", exact
        elif overlapping:
            match, matched = "approx", overlapping
        else:
            match, matched = "none", []

        results.append({**cit, "match": match, "verified": match != "none", "matched_chunk_ids": matched})
    return results


# ============================================================================
# 7. CLI Test & Inspection Runner
# ============================================================================

def main():
    import argparse
    from dotenv import load_dotenv
    from openai import OpenAI
    from query_db import HybridRetriever

    load_dotenv()

    parser = argparse.ArgumentParser(description="Test Prompt Architecture & Scriptural Context Assembly")
    parser.add_argument("--query", "-q", default="How to perform the root lock?", help="User question to test")
    parser.add_argument("--config", default="configs/hatha_yoga_pradipika.yaml", help="Path to YAML config")
    parser.add_argument("--top-k", "-k", type=int, default=4, help="Number of chunks to retrieve (default: 4)")
    parser.add_argument("--generate", "-g", action="store_true", help="Send assembled prompt to OpenAI gpt-4o-mini and stream response")
    parser.add_argument("--model", default="gpt-4o-mini", help="OpenAI chat model (default: gpt-4o-mini)")
    args = parser.parse_args()

    print("\n" + "=" * 65)
    print("      🕉️  STEP 8: PROMPT ARCHITECTURE & CONTEXT ASSEMBLY TEST")
    print("=" * 65)
    print(f"  Query:       \"{args.query}\"")
    print(f"  Retrieval:   Top {args.top_k} Chunks via HybridRetriever")

    # 1. Dual-Language Terminology Alignment
    aligned = align_query_terminology(args.query)
    if aligned:
        print(f"  Aligned:     Sanskrit Keywords: {aligned}")
    else:
        print("  Aligned:     No English-to-Sanskrit mapping needed (direct term)")
    print("=" * 65 + "\n")

    # 2. Retrieve chunks
    retriever = HybridRetriever(config_or_path=args.config)
    retrieved = retriever.search(query=args.query, top_k=args.top_k)

    print(f"[*] Retrieved {len(retrieved)} chunks from vector DB + BM25.")
    print("    Raw Retrieval Rank Order:")
    for idx, c in enumerate(retrieved, start=1):
        print(f"      {idx}. [{c.chunk_id}] (Score: {c.score:.4f} | Mode: {c.retrieval_mode})")

    # 3. Chronological Re-ordering
    ordered = reorder_chunks_chronologically(retrieved)
    print("\n[*] Canonical Scripture Re-ordering (Chapter -> Verse -> Sub-chunk):")
    for idx, c in enumerate(ordered, start=1):
        meta = c.metadata
        print(f"      {idx}. [{c.chunk_id}] Ch {meta.get('chapter_number')} V {meta.get('verse_label')} Part {meta.get('sub_chunk_index', 0)+1}/{meta.get('total_sub_chunks', 1)}")

    # 4. Assemble Messages Payload
    messages = build_rag_messages(query=args.query, retrieved_chunks=retrieved)

    print("\n" + "=" * 65)
    print("             ASSEMBLED OPENAI PROMPT PAYLOAD")
    print("=" * 65)
    print(f"\n--- [SYSTEM MESSAGE ({len(messages[0]['content'])} chars)] ---")
    print(messages[0]["content"][:320] + "\n... [citation contracts & guardrails] ...\n")

    print(f"--- [USER MESSAGE CONTEXT PREVIEW ({len(messages[1]['content'])} chars)] ---")
    user_preview_lines = messages[1]["content"].split("\n")[:18]
    print("\n".join(user_preview_lines))
    print("... [full scripture context injected] ...\n")
    print("=" * 65)

    # 5. Optional Live LLM Generation Test
    if args.generate:
        api_key = os.getenv("OPENAI_API_KEY")
        if not api_key:
            print("\n[!] OPENAI_API_KEY not found in environment or .env. Cannot run live generation.")
            return

        print("\n" + "=" * 65)
        print(f"    🤖 LIVE GENERATION TEST ({args.model} | temp=0.2)")
        print("=" * 65 + "\n")

        client = OpenAI(api_key=api_key)
        stream = client.chat.completions.create(
            model=args.model,
            messages=messages,
            temperature=0.2,
            stream=True
        )

        full_response = []
        for chunk in stream:
            token = chunk.choices[0].delta.content or ""
            sys.stdout.write(token)
            sys.stdout.flush()
            full_response.append(token)
        print("\n\n" + "=" * 65)

        response_text = "".join(full_response)
        citations = verify_citations(extract_citations(response_text), retrieved)
        marks = {"exact": "✓", "approx": "≈", "none": "⚠"}
        print(f"[*] Citations Detected in Response ({len(citations)} found):")
        for cit in citations:
            print(f"    {marks[cit['match']]} {cit['raw']} -> Chapter {cit['chapter']}, Verse {cit['verse']}")
        print("=" * 65 + "\n")
    else:
        print("\n[Tip] Add '--generate' (or '-g') to stream a live answer from gpt-4o-mini and verify citations:")
        print(f"      ./venv/bin/python prompt_engine.py -q \"{args.query}\" --generate\n")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Tests for practice-section retrieval:
1. `chunk_heading`: detects verses that open a practice ("MAHA MUDRA (the great attitude)").
2. `build_section_index`: groups each heading with the verses after it, up to the next heading.
3. `HybridRetriever.sections_named_in`: finds the sections a query names, longest name first.
4. `search_hybrid`: the section vote keeps a similarly named practice from crowding out the asked one.
"""

import os
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "src")))

from rank_bm25 import BM25Okapi

from query_db import (
    HybridRetriever,
    SearchResult,
    build_section_index,
    chunk_heading,
    tokenize_for_bm25,
)


def _chunk(chunk_id, chapter, verse, body, sub=0, chunk_type="verse_subchunk"):
    return {
        "chunk_id": chunk_id,
        "chapter_number": chapter,
        "verse_start": verse,
        "sub_chunk_index": sub,
        "chunk_type": chunk_type,
        "content": f"[Hatha Yoga Pradipika | Chapter {chapter} | Verse {verse}]\n\n{body}",
    }


CHUNKS = [
    _chunk("ch03_v010_p01", 3, 10, "MAHA MUDRA (the great attitude)\n\nPress the left heel into the perineum."),
    _chunk("ch03_v010_p02", 3, 10, "[Verse 10 Context: MAHA MUDRA ...]\n\nSit with the right leg stretched.", sub=1),
    _chunk("ch03_v014", 3, 14, "Maha mudra removes the afflictions.", chunk_type="verse"),
    _chunk("ch03_v019_p01", 3, 19, "MAHA BANDHA (great lock)\n\nPress the heel; this follows maha mudra."),
    _chunk("ch03_v025", 3, 25, "Maha bandha without maha vedha is fruitless.", chunk_type="verse"),
    _chunk("ch03_v026_p01", 3, 26, "MAHA VEDHA MUDRA (great piercing attitude)\n\nSit in maha bandha."),
    _chunk("ch04_v001", 4, 1, "Salutations to Shiva.", chunk_type="verse"),
]


def _retriever(chunks):
    """A retriever over in-memory chunks, without ChromaDB or OpenAI."""
    retriever = HybridRetriever.__new__(HybridRetriever)
    retriever.rrf_k = 60
    retriever.chunks = chunks
    retriever.chunk_by_id = {c["chunk_id"]: c for c in chunks}
    retriever.bm25 = BM25Okapi([tokenize_for_bm25(c["content"]) for c in chunks])
    retriever.sections = build_section_index(chunks)
    return retriever


class TestChunkHeading(unittest.TestCase):

    def test_heading_with_gloss(self):
        self.assertEqual(chunk_heading(CHUNKS[0]), ("maha mudra", "the great attitude"))

    def test_later_parts_and_plain_verses_have_no_heading(self):
        self.assertIsNone(chunk_heading(CHUNKS[1]))  # second part of a verse
        self.assertIsNone(chunk_heading(CHUNKS[2]))  # ordinary verse text

    def test_non_verse_chunks_have_no_heading(self):
        chunk = _chunk("x", 1, 1, "WHAT IS YOGA", chunk_type="standard")
        self.assertIsNone(chunk_heading(chunk))


class TestBuildSectionIndex(unittest.TestCase):

    def setUp(self):
        self.index = build_section_index(CHUNKS)

    def test_section_runs_until_next_heading(self):
        self.assertEqual(self.index["maha mudra"], ["ch03_v010_p01", "ch03_v010_p02", "ch03_v014"])
        self.assertEqual(self.index["maha bandha"], ["ch03_v019_p01", "ch03_v025"])

    def test_section_stops_at_chapter_end(self):
        self.assertNotIn("ch04_v001", self.index["maha vedha mudra"])

    def test_shared_first_word_is_not_an_alias(self):
        # "maha" is shared by three headings, so "maha mudra" keeps its full name only
        self.assertNotIn("maha", self.index)
        self.assertIn("maha vedha", self.index)

    def test_gloss_is_an_alias(self):
        self.assertEqual(self.index["great attitude"], self.index["maha mudra"])
        self.assertEqual(self.index["great lock"], self.index["maha bandha"])

    def test_suffix_dropped_for_distinct_names(self):
        index = build_section_index([_chunk("ch02_v051_p01", 2, 51, "UJJAYI PRANAYAMA (psychic breath)\n\nInhale.")])
        self.assertIn("ujjayi", index)
        self.assertIn("ujjayi pranayama", index)
        self.assertIn("psychic breath", index)


class TestSectionsNamedIn(unittest.TestCase):

    def setUp(self):
        self.retriever = _retriever(CHUNKS)

    def test_names_one_practice(self):
        self.assertEqual(
            self.retriever.sections_named_in("Explain how Maha Mudra is practiced."),
            ["ch03_v010_p01", "ch03_v010_p02", "ch03_v014"],
        )

    def test_longest_name_wins(self):
        # "maha vedha mudra" must not also pull in the "maha mudra" section
        ids = self.retriever.sections_named_in("How is Maha Vedha Mudra done?")
        self.assertEqual(ids, ["ch03_v026_p01"])

    def test_no_practice_named(self):
        self.assertEqual(self.retriever.sections_named_in("What is the capital of France?"), [])


class TestSectionVote(unittest.TestCase):

    def setUp(self):
        self.retriever = _retriever(CHUNKS)

    def _dense(self, *chunk_ids):
        return [
            SearchResult(chunk_id=c, content="", metadata={}, score=1.0, retrieval_mode="dense",
                         dense_rank=rank, dense_distance=0.1)
            for rank, c in enumerate(chunk_ids, start=1)
        ]

    def test_named_practice_outranks_similar_practice(self):
        # Dense search ranks the Maha Bandha verse first, as happened in the evaluation
        with patch.object(HybridRetriever, "search_dense", return_value=self._dense("ch03_v019_p01", "ch03_v010_p01")):
            results = self.retriever.search_hybrid("Explain how Maha Mudra is practiced.", top_k=4)
        ids = [r.chunk_id for r in results]
        self.assertEqual(ids[0], "ch03_v010_p01")
        # A section verse no search method ranked still gets in through the section vote
        self.assertIn("ch03_v014", ids)

    def test_section_vote_respects_chapter_filter(self):
        with patch.object(HybridRetriever, "search_dense", return_value=[]):
            results = self.retriever.search_hybrid("maha mudra", top_k=5, where={"chapter_number": 4})
        self.assertTrue(all(r.metadata["chapter_number"] == 4 for r in results))


class TestSplitVerseAndCommentary(unittest.TestCase):
    """The verse translation is separated from the commentary by the book's layout."""

    @staticmethod
    def split(body, start, end, **extra):
        from query_db import split_verse_and_commentary
        return split_verse_and_commentary(
            {"content": "[Book | Verse]\n\n" + body, "chunk_type": "verse", "verse_start": start, "verse_end": end, **extra})

    def test_single_verse_with_heading(self):
        self.assertEqual(self.split("MAHA MUDRA (attitude)\n\nPress the heel.\n\nComment.", 5, 5),
                         ("MAHA MUDRA (attitude)\n\nPress the heel.", "Comment."))

    def test_single_verse_cut_by_page_break(self):
        self.assertEqual(self.split("Where is the fear\n\nof death?\n\nComment.", 5, 5),
                         ("Where is the fear\n\nof death?", "Comment."))

    def test_grouped_verses_with_number_on_its_own_line(self):
        self.assertEqual(self.split("One.\n\n(6)\n\nTwo. (7)\n\nComment.", 6, 7), ("One.\n\n(6)\n\nTwo. (7)", "Comment."))

    def test_grouped_verses_with_last_number_missing(self):
        self.assertEqual(self.split("One. (6)\n\nTwo.\n\nComment.", 6, 7), ("One. (6)\n\nTwo.", "Comment."))

    def test_later_part_has_no_verse(self):
        self.assertEqual(self.split("[Verse 5 Context: Press.]\n\nMore.", 5, 5, sub_chunk_index=1), ("", "More."))


if __name__ == "__main__":
    unittest.main()

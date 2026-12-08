# SPDX-FileCopyrightText: Copyright (c) 2026, COPYRIGHT-OWNER-TBC
# SPDX-License-Identifier: Apache-2.0

"""Make a discovered term findable by the reference term it is certified to.

When a person certifies that the ``clients`` table's term means the reference
term ``Legal Entity`` (synonyms: Counterparty), a question about "legal
entities" should reach that table. So the reference name and synonyms are added
to the text the term is embedded with, after its own; likewise the reference
attribute's name for an attribute. Only certified matches count: a suggestion
might be wrong, and a rejection says the opposite.

Two halves:

* :func:`with_reference_vocabulary` and :func:`add_reference_vocabulary` look
  the certified names up and attach them to the rows about to be embedded.
  Every embedding path goes through ``SemanticEmbedder.embed_term_rows``, which
  calls the first, so a later re-embed for any other reason keeps them. A term
  or attribute with no certified match is returned untouched, and its text is
  exactly what it was.
* :func:`refresh_reference_vocabulary` embeds terms and attributes again after
  their certified matches changed. It never raises: the decision is already
  stored, and a vector that could not be rebuilt is logged and keeps its old
  text until the next re-embed.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any

from auto_ontology.dal.attributes import fetch_column_attribute_columns_map
from auto_ontology.dal.reference_matches import (
    fetch_certified_attribute_references,
    fetch_certified_term_references,
    fetch_term_database_names,
)
from auto_ontology.dal.terms import (
    fetch_column_attribute_embedding_contexts_by_column_id,
    fetch_term_and_column_attributes_for_embedding,
)
from auto_ontology.semantic.embed import build_semantic_embedder
from auto_ontology.vdb.records import write_embedded_rows

logger = logging.getLogger(__name__)

#: The key a term carries its certified reference terms under, and an
#: attribute its certified reference attributes. Read by ``_build_rows``.
TERM_KEY = "reference_terms"
ATTRIBUTE_KEY = "reference_attributes"


def add_reference_vocabulary(
    terms: list[dict[str, Any]], attrs: list[dict[str, Any]]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """*terms* and *attrs*, each with its certified reference names attached.

    Two queries for any number of rows. Only a term with a ``name`` and an
    ``id``, and an attribute with both, is looked up, since only those are
    embedded; one that already carries its key keeps it. A row with nothing
    certified is passed through as the same object, unchanged.
    """
    term_ids = [
        t["id"] for t in terms if t.get("id") and t.get("name") and TERM_KEY not in t
    ]
    attribute_ids = [
        a["id"]
        for a in attrs
        if a.get("id") and a.get("name") and ATTRIBUTE_KEY not in a
    ]
    term_refs = fetch_certified_term_references(term_ids) if term_ids else {}
    attribute_refs = (
        fetch_certified_attribute_references(attribute_ids) if attribute_ids else {}
    )
    if not term_refs and not attribute_refs:
        return terms, attrs
    return (
        [
            {**t, TERM_KEY: term_refs[t["id"]]}
            if TERM_KEY not in t and t.get("id") in term_refs
            else t
            for t in terms
        ],
        [
            {**a, ATTRIBUTE_KEY: attribute_refs[a["id"]]}
            if ATTRIBUTE_KEY not in a and a.get("id") in attribute_refs
            else a
            for a in attrs
        ],
    )


def with_reference_vocabulary(
    term: dict[str, Any], attrs: list[dict[str, Any]]
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """One term and its attributes, as :func:`add_reference_vocabulary` does."""
    terms, attrs = add_reference_vocabulary([term], attrs)
    return terms[0], attrs


# ---------------------------------------------------------------------------
# Embedding again after a certified match changed
# ---------------------------------------------------------------------------


def refresh_reference_vocabulary(
    term_ids: Iterable[str] = (), attribute_ids: Iterable[str] = ()
) -> int:
    """Embed these discovered terms and attributes again, from what is stored now.

    For after a certified match was made, overturned or removed, or the
    reference term or attribute it points at was renamed. A term gets one
    vector in each database it represents a table in, as compilation gives it;
    an attribute is embedded with its term's synonyms, as an edit to it would
    be. Each is embedded before its old vectors are deleted, so a failed
    endpoint leaves the old text searchable rather than nothing.

    Returns how many vectors were written. Never raises: each term or
    attribute that fails is logged and the rest go on.
    """
    written = 0
    for term_id in dict.fromkeys(term_ids):
        try:
            written += _refresh_term(term_id)
        except Exception:
            logger.warning(
                "Could not re-embed term %r after its reference match changed",
                term_id,
                exc_info=True,
            )
    for attribute_id in dict.fromkeys(attribute_ids):
        try:
            written += _refresh_attribute(attribute_id)
        except Exception:
            logger.warning(
                "Could not re-embed attribute %r after its reference match changed",
                attribute_id,
                exc_info=True,
            )
    return written


def _refresh_term(term_id: str) -> int:
    term, _ = fetch_term_and_column_attributes_for_embedding(term_id)
    if term is None:
        return 0
    databases = fetch_term_database_names([term_id]).get(term_id) or [
        term.get("database_name") or ""
    ]
    vdb = None
    rows: list[dict[str, Any]] = []
    for database_name in databases:
        embedder = build_semantic_embedder(database_name, reset=False)
        if embedder is None:
            return 0
        vdb = embedder.vdb
        rows.extend(embedder.embed_term_rows(term, []))
    if not rows or vdb is None:
        logger.warning(
            "Re-embedding term %r produced no vectors; kept the old", term_id
        )
        return 0
    vdb.delete_by_id(term_id)
    return write_embedded_rows(vdb, rows)


def _refresh_attribute(attribute_id: str) -> int:
    column = (
        fetch_column_attribute_columns_map([attribute_id]).get(attribute_id) or {}
    ).get("primary_column")
    if column is None:
        # An attribute on no column has no vector to rebuild.
        return 0
    for term, attrs in fetch_column_attribute_embedding_contexts_by_column_id(
        column["id"]
    ):
        attribute = next((a for a in attrs if a.get("id") == attribute_id), None)
        if attribute is None:
            continue
        embedder = build_semantic_embedder(term.get("database_name") or "", reset=False)
        if embedder is None:
            return 0
        # The term's synonyms only, not its name: that would add a term row.
        rows = embedder.embed_term_rows(
            {"synonyms": term.get("synonyms") or []}, [attribute]
        )
        if not rows:
            logger.warning(
                "Re-embedding attribute %r produced no vectors; kept the old",
                attribute_id,
            )
            return 0
        embedder.vdb.delete_by_id(attribute_id)
        return write_embedded_rows(embedder.vdb, rows)
    return 0

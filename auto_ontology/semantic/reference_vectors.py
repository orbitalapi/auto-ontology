# SPDX-FileCopyrightText: Copyright (c) 2026, COPYRIGHT-OWNER-TBC
# SPDX-License-Identifier: Apache-2.0

"""Vectors for the terms of reference ontologies, and the search over them.

The match step finds the reference terms a discovered term might mean by
searching these vectors. They live in a collection of their own
(:data:`~auto_ontology.vdb.REFERENCE_VDB_COLLECTION`), which no existing search
reads and no reset clears; that collection's ``database_name`` column holds the
reference ontology's id, so a search covers one ontology.

A term's vector is written under its row id, so writing it again replaces it.
The import queues the terms it created or changed and the ids it removed, and
writes them once its transaction has committed (``flush_import_embeddings``).
:func:`embed_reference_ontology` rebuilds one ontology's vectors on demand, for
an ontology imported without embedding.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any

from sqlalchemy import update

from auto_ontology.dal import schema as s
from auto_ontology.dal.reference_ontologies import fetch_reference_terms
from auto_ontology.dal.session import store
from auto_ontology.utils import get_embed_params
from auto_ontology.utils.embedding import embed_rows
from auto_ontology.utils.model_config import resolve
from auto_ontology.vdb import get_reference_vdb
from auto_ontology.vdb.postgres import PostgresVDB
from auto_ontology.vdb.records import to_vdb_records

logger = logging.getLogger(__name__)

#: The ``label`` of a reference term's vector.
REFERENCE_TERM_LABEL = "ReferenceTerm"


def reference_term_text(name: str, synonyms: list[str], description: str) -> str:
    """The text a reference term is embedded as, and a discovered term searched by.

    Name, then synonyms, then description, so the two sides of a match read
    alike: ``Term: Legal Entity (Counterparty, Customer). A person or ...``.
    """
    synonym_part = f" ({', '.join(synonyms)})" if synonyms else ""
    return f"Term: {name}{synonym_part}. {description or ''}".strip()


def build_reference_term_row(
    *,
    term_id: str,
    ontology_id: str,
    name: str,
    description: str,
    synonyms: list[str],
) -> dict[str, Any]:
    """The row to embed for one reference term, keyed by its row id."""
    path = f"reference:term:{term_id}"
    fields: dict[str, Any] = {
        "id": term_id,
        "label": REFERENCE_TERM_LABEL,
        "name": name,
        # Promoted to a real column by the store; the search filters on it.
        "database_name": ontology_id,
        "reference_ontology_id": ontology_id,
        "source_path": path,
    }
    return {
        "text": reference_term_text(name, synonyms, description),
        "path": path,
        "page_number": -1,
        "metadata": {**fields, "content_metadata": dict(fields)},
    }


def write_reference_vectors(
    rows: list[dict[str, Any]],
    removed_ids: set[str],
    ontology_ids: Iterable[str] = (),
    vdb: PostgresVDB | None = None,
) -> int:
    """Embed *rows* and write them, then delete the vectors of *removed_ids*.

    Embedded before anything is deleted or written, so an endpoint failure
    leaves the old vectors searchable. Each row is written under its term's
    id, so a changed term's vector replaces the old one rather than sitting
    beside it. Returns the number of vectors written.

    The import writes these after its transaction has committed, and its
    commit already moved each ontology's revision on. A match run in between
    saw the new revision without these vectors, found too few candidates, and
    recorded its terms as checked. So once the vectors are in, the revision of
    every ontology they belong to (those of *rows*, and *ontology_ids*) moves
    on again, and those terms are checked once more.
    """
    if not rows and not removed_ids:
        return 0
    vdb = vdb or get_reference_vdb()
    embedded = embed_rows(rows, get_embed_params(), what="reference term")
    for term_id in sorted(removed_ids):
        vdb.delete_by_id(term_id)
    records = to_vdb_records(embedded)
    written = vdb.run(records, upsert=True) if records else 0
    touched = set(ontology_ids) | {
        row["metadata"]["reference_ontology_id"] for row in rows
    }
    if touched:
        store().query_write(
            update(s.reference_ontology)
            .where(s.reference_ontology.c.id.in_(sorted(touched)))
            .values(revision=s.reference_ontology.c.revision + 1)
        )
    return written


def embed_reference_ontology(ontology_id: str, vdb: PostgresVDB | None = None) -> int:
    """Rebuild every vector of one reference ontology; returns how many were written.

    For an ontology imported with embedding off, or one whose vectors were
    lost. The ontology's revision moves on afterwards, so the match step looks
    again at terms it checked while the vectors were missing. Raises when no
    embedding endpoint is configured, since nothing could be built.
    """
    if not resolve("EMBED", "API_KEY"):
        raise RuntimeError(
            "No embedding API key is set, so reference terms cannot be embedded"
        )
    vdb = vdb or get_reference_vdb()
    rows = [
        build_reference_term_row(
            term_id=term["id"],
            ontology_id=ontology_id,
            name=term["name"],
            description=term["description"] or "",
            synonyms=term["synonyms"],
        )
        for term in fetch_reference_terms(ontology_id)
    ]
    embedded = embed_rows(rows, get_embed_params(), what="reference term")
    # Every vector of the ontology goes, so one whose term was removed while
    # embedding was off does not linger.
    vdb.delete_by_database(ontology_id)
    records = to_vdb_records(embedded)
    written = vdb.run(records, upsert=True) if records else 0
    store().query_write(
        update(s.reference_ontology)
        .where(s.reference_ontology.c.id == ontology_id)
        .values(revision=s.reference_ontology.c.revision + 1)
    )
    logger.info(
        "embed_reference_ontology: %d vector(s) written for reference ontology %s",
        written,
        ontology_id,
    )
    return written


def search_reference_terms(
    vdb: PostgresVDB, vector: list[float], ontology_id: str, top_k: int
) -> list[str]:
    """The ids of the *top_k* reference terms of one ontology nearest *vector*."""
    hits = vdb.retrieval([vector], top_k=top_k, where={"database_name": ontology_id})[0]
    ids: list[str] = []
    for hit in hits:
        term_id = (hit.get("metadata") or {}).get("id")
        if term_id and term_id not in ids:
            ids.append(term_id)
    return ids

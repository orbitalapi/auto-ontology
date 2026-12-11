# SPDX-FileCopyrightText: Copyright (c) 2026, COPYRIGHT-OWNER-TBC
# SPDX-License-Identifier: Apache-2.0

"""Reads of the reference ontologies a model import stored, and their removal.

A reference ontology is a named, versioned vocabulary imported from outside.
Its terms and attributes belong to no table or column, so none of the term,
attribute or search reads elsewhere in the DAL return them. They are created
and changed only by the model import (``model_interchange.apply_import_model``);
:func:`delete_reference_ontology` is the one other write. The matches between
them and discovered terms are in ``reference_matches``.
"""

from __future__ import annotations

from typing import Any

from sqlalchemy import delete, func, select

from auto_ontology.dal import schema as s
from auto_ontology.dal.session import store, write_transaction


def _with_term_counts():
    ontology, term = s.reference_ontology, s.reference_term
    return (
        select(
            ontology.c.id,
            ontology.c.name,
            ontology.c.version,
            ontology.c.description,
            ontology.c.revision,
            func.count(term.c.id).label("term_count"),
        )
        .select_from(
            ontology.outerjoin(term, term.c.reference_ontology_id == ontology.c.id)
        )
        .group_by(ontology.c.id)
    )


def list_reference_ontologies() -> list[dict[str, Any]]:
    """Every reference ontology, by name, with the number of terms it holds.

    ``revision`` goes up whenever an import changes the ontology; the match
    step compares it with the revision each term was last checked against.
    """
    return store().query_read(_with_term_counts().order_by(s.reference_ontology.c.name))


def fetch_reference_ontology_by_id(ontology_id: str) -> dict[str, Any] | None:
    """One reference ontology by its row id, as :func:`list_reference_ontologies`
    gives it, or ``None`` when there is none."""
    rows = store().query_read(
        _with_term_counts().where(s.reference_ontology.c.id == ontology_id)
    )
    return rows[0] if rows else None


def fetch_reference_ontology(name: str) -> dict[str, Any] | None:
    """The reference ontology called *name*, or ``None`` when there is none."""
    ontology = s.reference_ontology
    rows = store().query_read(
        select(
            ontology.c.id,
            ontology.c.name,
            ontology.c.version,
            ontology.c.description,
            ontology.c.revision,
        ).where(ontology.c.name == name)
    )
    return rows[0] if rows else None


def fetch_reference_terms(
    ontology_id: str, *, skip: int = 0, limit: int | None = None
) -> list[dict[str, Any]]:
    """The terms of one reference ontology, by name, each with its attributes.

    ``imported_id`` is the id the document gave the term or attribute. It is
    unique within the ontology and stays the same between versions, unlike the
    row ``id``, which is this store's own.

    *skip* and *limit* select one page of that order; with neither, every term.
    """
    term, attribute = s.reference_term, s.reference_attribute
    statement = (
        select(
            term.c.id,
            term.c.imported_id,
            term.c.name,
            term.c.description,
            term.c.synonyms,
        )
        .where(term.c.reference_ontology_id == ontology_id)
        .order_by(term.c.name, term.c.id)
    )
    if skip:
        statement = statement.offset(skip)
    if limit is not None:
        statement = statement.limit(limit)
    terms = [
        {**row, "synonyms": list(row["synonyms"] or []), "attributes": []}
        for row in store().query_read(statement)
    ]
    by_id = {row["id"]: row for row in terms}
    if by_id:
        for row in store().query_read(
            select(
                attribute.c.id,
                attribute.c.imported_id,
                attribute.c.reference_term_id,
                attribute.c.name,
                attribute.c.description,
                attribute.c.datatype,
                attribute.c.required,
            )
            .where(attribute.c.reference_term_id.in_(list(by_id)))
            .order_by(attribute.c.name)
        ):
            by_id[row["reference_term_id"]]["attributes"].append(dict(row))
    return terms


def count_reference_terms(ontology_id: str) -> int:
    """How many terms one reference ontology holds."""
    term = s.reference_term
    rows = store().query_read(
        select(func.count().label("count"))
        .select_from(term)
        .where(term.c.reference_ontology_id == ontology_id)
    )
    return int(rows[0]["count"])


def fetch_reference_term_by_id(reference_term_id: str) -> dict[str, Any] | None:
    """One reference term by its row id, with its ontology's id, or ``None``."""
    term = s.reference_term
    rows = store().query_read(
        select(
            term.c.id,
            term.c.reference_ontology_id,
            term.c.imported_id,
            term.c.name,
        ).where(term.c.id == reference_term_id)
    )
    return rows[0] if rows else None


def fetch_reference_attribute_by_id(
    reference_attribute_id: str,
) -> dict[str, Any] | None:
    """One reference attribute by its row id, with its term's id, or ``None``."""
    attribute = s.reference_attribute
    rows = store().query_read(
        select(
            attribute.c.id,
            attribute.c.reference_term_id,
            attribute.c.imported_id,
            attribute.c.name,
        ).where(attribute.c.id == reference_attribute_id)
    )
    return rows[0] if rows else None


def delete_reference_ontology(ontology_id: str) -> dict[str, list[str]] | None:
    """Remove one reference ontology, its terms, attributes and every match to them.

    The terms, attributes, matches and the record of which discovered terms
    were checked against it go by cascade. Its vectors are not in this store's
    tables; the caller removes them.

    Returns the discovered terms (``term_ids``) and attributes
    (``attribute_ids``) that had a certified match into the ontology, since
    their embedded text named it and must be rebuilt, or ``None`` when there
    is no such ontology.
    """
    term_link = s.term__reference_term
    attribute_link = s.column_attribute__reference_attribute
    certified = s.MatchStatus.CERTIFIED.value
    in_ontology = select(s.reference_term.c.id).where(
        s.reference_term.c.reference_ontology_id == ontology_id
    )
    with write_transaction():
        if not store().query_read(
            select(s.reference_ontology.c.id).where(
                s.reference_ontology.c.id == ontology_id
            )
        ):
            return None
        term_ids = [
            row["term_id"]
            for row in store().query_read(
                select(term_link.c.term_id)
                .where(
                    term_link.c.status == certified,
                    term_link.c.reference_term_id.in_(in_ontology),
                )
                .distinct()
                .order_by(term_link.c.term_id)
            )
        ]
        attribute_ids = [
            row["attribute_id"]
            for row in store().query_read(
                select(attribute_link.c.attribute_id)
                .where(
                    attribute_link.c.status == certified,
                    attribute_link.c.reference_attribute_id.in_(
                        select(s.reference_attribute.c.id).where(
                            s.reference_attribute.c.reference_term_id.in_(in_ontology)
                        )
                    ),
                )
                .distinct()
                .order_by(attribute_link.c.attribute_id)
            )
        ]
        store().query_write(
            delete(s.reference_ontology).where(s.reference_ontology.c.id == ontology_id)
        )
    return {"term_ids": term_ids, "attribute_ids": attribute_ids}

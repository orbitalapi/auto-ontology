# SPDX-FileCopyrightText: Copyright (c) 2026, COPYRIGHT-OWNER-TBC
# SPDX-License-Identifier: Apache-2.0

"""Reference ontologies and matches: what the routes read, and what people decide.

A certified match adds the reference name to the text a discovered term or
attribute is embedded with (``auto_ontology.semantic.reference_vocabulary``).
So each decision here writes the store first and then embeds what it changed
again. The decision is what matters: a refresh that fails is logged, never
raised, and the old vector stays until the next re-embed, as after a term is
renamed.

Each decision takes the id of the user making the change, and raises
``LookupError`` for an id the store does not hold, as the DAL does.

The reads take the caller's zones the way the term reads do: ``None`` is
unscoped, and a term with any table outside the zones is not shown.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from typing import Any

from auto_ontology.dal import reference_matches as matches_dal
from auto_ontology.dal import reference_ontologies as ontologies_dal
from auto_ontology.dal import terms as terms_dal
from auto_ontology.dal.users import resolve_accessible_catalog_ids
from auto_ontology.semantic.reference_vectors import embed_reference_ontology
from auto_ontology.semantic.reference_vocabulary import refresh_reference_vocabulary
from auto_ontology.vdb import get_reference_vdb

logger = logging.getLogger(__name__)

#: What "where is this held" counts unless asked otherwise: a rejection says
#: the term does not hold it.
LIVE_STATUSES = (matches_dal.MatchStatus.SUGGESTED, matches_dal.MatchStatus.CERTIFIED)


def _refresh(
    *, term_ids: Sequence[str] = (), attribute_ids: Sequence[str] = ()
) -> None:
    try:
        refresh_reference_vocabulary(term_ids, attribute_ids)
    except Exception:
        logger.warning(
            "Failed to refresh embeddings after a reference match changed "
            "(terms=%r, attributes=%r)",
            term_ids,
            attribute_ids,
            exc_info=True,
        )


def set_term_match(
    term_id: str, reference_term_id: str, *, user_id: str | None = None
) -> None:
    """Match a term to a reference term by hand, as certified, and re-embed it."""
    matches_dal.set_term_match(term_id, reference_term_id, user_id=user_id)
    _refresh(term_ids=[term_id])


def certify_term_match(
    term_id: str, reference_term_id: str, *, user_id: str | None = None
) -> bool:
    """Certify a suggested match and re-embed the term.

    ``False``, and nothing re-embedded, when there was no such suggestion.
    """
    certified = matches_dal.certify_term_match(
        term_id, reference_term_id, user_id=user_id
    )
    if certified:
        _refresh(term_ids=[term_id])
    return certified


def reject_term_match(
    term_id: str, reference_term_id: str, *, user_id: str | None = None
) -> None:
    """Reject a match; re-embed the term when the match had been certified."""
    if matches_dal.reject_term_match(term_id, reference_term_id, user_id=user_id):
        _refresh(term_ids=[term_id])


def set_attribute_match(
    attribute_id: str, reference_attribute_id: str, *, user_id: str | None = None
) -> None:
    """Match an attribute by hand, as certified, and re-embed it."""
    matches_dal.set_attribute_match(
        attribute_id, reference_attribute_id, user_id=user_id
    )
    _refresh(attribute_ids=[attribute_id])


def certify_attribute_match(
    attribute_id: str, reference_attribute_id: str, *, user_id: str | None = None
) -> bool:
    """Certify a suggested attribute match and re-embed the attribute.

    ``False``, and nothing re-embedded, when there was no such suggestion.
    """
    certified = matches_dal.certify_attribute_match(
        attribute_id, reference_attribute_id, user_id=user_id
    )
    if certified:
        _refresh(attribute_ids=[attribute_id])
    return certified


def reject_attribute_match(
    attribute_id: str, reference_attribute_id: str, *, user_id: str | None = None
) -> None:
    """Reject an attribute match; re-embed it when the match had been certified."""
    if matches_dal.reject_attribute_match(
        attribute_id, reference_attribute_id, user_id=user_id
    ):
        _refresh(attribute_ids=[attribute_id])


def remove_term_match(term_id: str, reference_term_id: str) -> str | None:
    """Take a term's match away, so the pair can be offered again.

    Re-embeds the term when the match was certified. Returns the status the
    match had, or ``None`` when there was none.
    """
    status = matches_dal.remove_term_match(term_id, reference_term_id)
    if status == matches_dal.MatchStatus.CERTIFIED.value:
        _refresh(term_ids=[term_id])
    return status


def remove_attribute_match(
    attribute_id: str, reference_attribute_id: str
) -> str | None:
    """Take an attribute's match away, as :func:`remove_term_match`."""
    status = matches_dal.remove_attribute_match(attribute_id, reference_attribute_id)
    if status == matches_dal.MatchStatus.CERTIFIED.value:
        _refresh(attribute_ids=[attribute_id])
    return status


# ---------------------------------------------------------------------------
# Whole ontologies
# ---------------------------------------------------------------------------


def delete_reference_ontology(ontology_id: str) -> bool:
    """Remove one reference ontology with its terms, matches and vectors.

    Discovered terms and attributes that had a certified match into it are
    embedded again, since their search text named it. The store is changed
    first; a vector store that cannot be reached is logged, and leaves vectors
    that no search can reach, since nothing searches an ontology that is gone.
    ``False`` when there is no such ontology.
    """
    certified = ontologies_dal.delete_reference_ontology(ontology_id)
    if certified is None:
        return False
    try:
        vdb = get_reference_vdb()
        try:
            vdb.delete_by_database(ontology_id)
        finally:
            vdb.close()
    except Exception:
        logger.warning(
            "Failed to delete the vectors of reference ontology %r",
            ontology_id,
            exc_info=True,
        )
    if certified["term_ids"] or certified["attribute_ids"]:
        _refresh(
            term_ids=certified["term_ids"], attribute_ids=certified["attribute_ids"]
        )
    return True


def rebuild_reference_vectors(ontology_id: str) -> int:
    """Embed every term of one reference ontology again; how many were written.

    Raises ``RuntimeError`` when no embedding endpoint is configured.
    """
    return embed_reference_ontology(ontology_id)


# ---------------------------------------------------------------------------
# Reads
# ---------------------------------------------------------------------------


def term_visible(term_id: str, *, zone_ids: list[str] | None = None) -> bool:
    """Whether the single-term read would return this term to the caller."""
    return terms_dal.get_full_term_by_id(term_id, zone_ids=zone_ids) is not None


def term_matches(
    term_id: str, *, zone_ids: list[str] | None = None
) -> list[dict[str, Any]] | None:
    """Every match of one discovered term, or ``None`` when the caller cannot see it.

    Visibility is decided as the single-term read decides it, so a term that
    read answers 404 for has no matches to show either.
    """
    if not term_visible(term_id, zone_ids=zone_ids):
        return None
    return matches_dal.fetch_term_matches(term_id)


def attribute_matches(
    term_id: str, attribute_id: str, *, zone_ids: list[str] | None = None
) -> list[dict[str, Any]] | None:
    """Every match of one of a term's attributes, or ``None`` when not visible.

    ``None`` too when the attribute is not one of the term's.
    """
    if not attribute_visible(term_id, attribute_id, zone_ids=zone_ids):
        return None
    return matches_dal.fetch_attribute_matches(attribute_id)


def attribute_visible(
    term_id: str, attribute_id: str, *, zone_ids: list[str] | None = None
) -> bool:
    """Whether the caller can see the term and the attribute is one of its own."""
    return term_visible(
        term_id, zone_ids=zone_ids
    ) and matches_dal.attribute_belongs_to_term(attribute_id, term_id)


def terms_matched_to(
    reference_term_id: str,
    statuses: Iterable[matches_dal.MatchStatus] = LIVE_STATUSES,
    *,
    zone_ids: list[str] | None = None,
) -> list[dict[str, Any]] | None:
    """Where one reference term is held, or ``None`` when there is no such term.

    *statuses* defaults to suggested and certified. Terms outside the
    caller's zones are left out.
    """
    if ontologies_dal.fetch_reference_term_by_id(reference_term_id) is None:
        return None
    return matches_dal.fetch_terms_matched_to(
        reference_term_id,
        tuple(statuses),
        zone_ids=zone_ids,
        data_ids_by_zone=resolve_accessible_catalog_ids(zone_ids),
    )


def attributes_matched_to(
    reference_attribute_id: str,
    statuses: Iterable[matches_dal.MatchStatus] = LIVE_STATUSES,
    *,
    zone_ids: list[str] | None = None,
) -> list[dict[str, Any]] | None:
    """Where one reference attribute is held, or ``None`` when there is none.

    As :func:`terms_matched_to`.
    """
    if ontologies_dal.fetch_reference_attribute_by_id(reference_attribute_id) is None:
        return None
    return matches_dal.fetch_attributes_matched_to(
        reference_attribute_id,
        tuple(statuses),
        zone_ids=zone_ids,
        data_ids_by_zone=resolve_accessible_catalog_ids(zone_ids),
    )


def coverage(
    ontology_id: str,
    database_name: str | None = None,
    *,
    zone_ids: list[str] | None = None,
) -> dict[str, Any]:
    """How much of each reference term is matched, and of one database if named.

    The caller checks that the ontology and the database exist.
    """
    data_ids_by_zone = resolve_accessible_catalog_ids(zone_ids)
    database = None
    if database_name is not None:
        database = {
            "database_name": database_name,
            **matches_dal.fetch_database_coverage(
                ontology_id,
                database_name,
                zone_ids=zone_ids,
                data_ids_by_zone=data_ids_by_zone,
            ),
        }
    return {
        "ontology_id": ontology_id,
        "terms": matches_dal.fetch_reference_coverage(
            ontology_id, zone_ids=zone_ids, data_ids_by_zone=data_ids_by_zone
        ),
        "database": database,
    }

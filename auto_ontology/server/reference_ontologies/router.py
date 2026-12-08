# SPDX-FileCopyrightText: Copyright (c) 2026, COPYRIGHT-OWNER-TBC
# SPDX-License-Identifier: Apache-2.0

"""API routes for reference ontologies and the matches people decide on.

A reference ontology is created and changed only by importing a document
(``POST /model/import``); these routes read it, remove it, rebuild its
vectors, and let a person set, certify, reject or remove the match between a
discovered term or attribute and a reference one.

Who may do what:

* Reads need no more than the glossary does.
* A decision about a term's match needs edit permission on that term, decided
  as ``PATCH /terms/{term_id}`` decides it, its owner group included. A
  decision about an attribute's match is decided as
  ``PATCH /terms/{term_id}/column-attributes/{attr_id}`` decides it.
* Removing an ontology, rebuilding its vectors and starting a match run reach
  every database, so they need the caller's own catalog-wide edit permission.

Zones scope the reads as they scope the term reads, which today is not at all
(``zone_ids=None``).
"""

from __future__ import annotations

from fastapi import APIRouter, BackgroundTasks, HTTPException, Query, Request
from pydantic import BaseModel, Field

from auto_ontology.dal import reference_matches as matches_dal
from auto_ontology.dal import reference_ontologies as ontologies_dal
from auto_ontology.dal.owners import CATALOG_EDIT, EditSubject, edit_subject
from auto_ontology.dal.schema import MatchStatus
from auto_ontology.server.identity import resolve_internal_user
from auto_ontology.server.owners import enforce_edit
from auto_ontology.server.pagination import LIMIT_QUERY, SKIP_QUERY
from auto_ontology.server.reference_ontologies import matching, service
from auto_ontology.server.responses import (
    AttributeReferenceMatchListResponse,
    IdResponse,
    MatchedAttributeListResponse,
    MatchedTermListResponse,
    ReferenceCoverageResponse,
    ReferenceMatchRunResponse,
    ReferenceOntologyListResponse,
    ReferenceOntologyResponse,
    ReferenceTermPageResponse,
    ReferenceVectorRebuildResponse,
    StatusResponse,
    TermReferenceMatchListResponse,
)

router = APIRouter()

_ONTOLOGY_NOT_FOUND = "Reference ontology not found"
_TERM_NOT_FOUND = "Term not found"
_ATTRIBUTE_NOT_FOUND = "ColumnAttribute not found"
_REFERENCE_TERM_NOT_FOUND = "Reference term not found"
_REFERENCE_ATTRIBUTE_NOT_FOUND = "Reference attribute not found"
_NO_TERM_MATCH = "No match to this reference term"
_NO_ATTRIBUTE_MATCH = "No match to this reference attribute"

_STATUS_QUERY = Query(
    default=None,
    description=(
        "Only matches with these statuses. Repeat to give several. Omit for "
        "suggested and certified, which leaves rejections out."
    ),
)


class TermMatchSet(BaseModel):
    """The reference term to match a discovered term to, by its id in this store."""

    reference_term_id: str = Field(min_length=1)


class AttributeMatchSet(BaseModel):
    """The reference attribute to match a discovered attribute to, by its id here."""

    reference_attribute_id: str = Field(min_length=1)


def _listed(rows: list[dict]) -> dict:
    return {"data": rows, "count": len(rows)}


def _catalog_wide(request: Request) -> None:
    """403 unless the caller's own role grants catalog-wide edit.

    An owner group's permission for one row is not enough for a write that
    reaches every database, as for a replacing import.
    """
    enforce_edit(request, EditSubject(permission=CATALOG_EDIT, owner_id=None))


def _require_ontology(ontology_id: str) -> dict:
    ontology = ontologies_dal.fetch_reference_ontology_by_id(ontology_id)
    if ontology is None:
        raise HTTPException(status_code=404, detail=_ONTOLOGY_NOT_FOUND)
    return ontology


# ---------------------------------------------------------------------------
# Reference ontologies
# ---------------------------------------------------------------------------


@router.get("/reference-ontologies", response_model=ReferenceOntologyListResponse)
def list_reference_ontologies() -> dict:
    """Return every reference ontology, ordered by name.

    Each carries its name, version label, description, how many terms it
    holds, and its revision, which goes up whenever an import changes it.
    """
    return _listed(ontologies_dal.list_reference_ontologies())


@router.get(
    "/reference-ontologies/{ontology_id}", response_model=ReferenceOntologyResponse
)
def get_reference_ontology(ontology_id: str) -> dict:
    """Return one reference ontology by id. Its terms are read separately."""
    return {"data": _require_ontology(ontology_id)}


@router.get(
    "/reference-ontologies/{ontology_id}/terms",
    response_model=ReferenceTermPageResponse,
)
def list_reference_terms(
    ontology_id: str,
    skip: int = SKIP_QUERY,
    limit: int | None = LIMIT_QUERY,
) -> dict:
    """Return the terms of one reference ontology, each with its attributes.

    Terms come back ordered by name, and *skip*/*limit* select one page of
    that order; ``total`` counts every term the ontology holds. Omitting
    *limit* returns every term.

    ``imported_id`` is the id the ontology's document gave a term or
    attribute, which stays the same between versions; ``id`` is the one the
    match routes take.
    """
    _require_ontology(ontology_id)
    terms = ontologies_dal.fetch_reference_terms(ontology_id, skip=skip, limit=limit)
    total = (
        ontologies_dal.count_reference_terms(ontology_id)
        if skip or limit is not None
        else len(terms)
    )
    return {"data": terms, "count": len(terms), "total": total}


@router.get(
    "/reference-ontologies/{ontology_id}/coverage",
    response_model=ReferenceCoverageResponse,
)
def get_reference_coverage(
    ontology_id: str,
    database_name: str | None = Query(
        default=None,
        description="Also say how much of this database is matched to the ontology.",
    ),
) -> dict:
    """Return how much of a reference ontology is used across the catalog.

    ``terms`` has one row per reference term, by name, counting the
    discovered terms matched to it as ``certified``, ``suggested`` and
    ``rejected``; a term nothing is matched to has zeros. With
    ``database_name``, ``database`` counts that database's discovered terms by
    whether they have a certified match in the ontology, only a suggestion, or
    neither. 404 for an unknown ontology or database.
    """
    _require_ontology(ontology_id)
    if database_name is not None and not matches_dal.catalog_database_exists(
        database_name
    ):
        raise HTTPException(
            status_code=404, detail=f"Database {database_name!r} not found"
        )
    return {"data": service.coverage(ontology_id, database_name, zone_ids=None)}


@router.delete("/reference-ontologies/{ontology_id}", response_model=IdResponse)
def delete_reference_ontology(request: Request, ontology_id: str) -> dict:
    """Delete a reference ontology with its terms, attributes, matches and vectors.

    Every match to it goes, certified and rejected ones included. Discovered
    terms and attributes that had a certified match to it are embedded again,
    since that match made them findable by the reference name. Needs
    catalog-wide edit permission. 404 for an unknown ontology.
    """
    _catalog_wide(request)
    if not service.delete_reference_ontology(ontology_id):
        raise HTTPException(status_code=404, detail=_ONTOLOGY_NOT_FOUND)
    return {"data": {"id": ontology_id}}


@router.post(
    "/reference-ontologies/{ontology_id}/embeddings",
    response_model=ReferenceVectorRebuildResponse,
)
def rebuild_reference_embeddings(request: Request, ontology_id: str) -> dict:
    """Embed every term of a reference ontology again, replacing its vectors.

    For an ontology imported with embedding off, or whose vectors were lost.
    The match step searches these vectors for candidates. Answers with how
    many were written, once they are. Needs catalog-wide edit permission. 404
    for an unknown ontology; 503 when no embedding endpoint is configured.
    """
    _catalog_wide(request)
    _require_ontology(ontology_id)
    try:
        written = service.rebuild_reference_vectors(ontology_id)
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"data": {"ontology_id": ontology_id, "written": written}}


# ---------------------------------------------------------------------------
# A discovered term's matches
# ---------------------------------------------------------------------------


def _visible_term(term_id: str) -> None:
    """404 when the term read would answer 404 for this term."""
    if not service.term_visible(term_id, zone_ids=None):
        raise HTTPException(status_code=404, detail=_TERM_NOT_FOUND)


def _enforce_term_edit(request: Request, term_id: str) -> None:
    """The edit check ``PATCH /terms/{term_id}`` makes; 404 for an unknown term."""
    subject = edit_subject(term_id)
    if subject is None:
        raise HTTPException(status_code=404, detail=_TERM_NOT_FOUND)
    enforce_edit(request, subject)
    _visible_term(term_id)


def _require_reference_term(reference_term_id: str) -> None:
    if ontologies_dal.fetch_reference_term_by_id(reference_term_id) is None:
        raise HTTPException(status_code=404, detail=_REFERENCE_TERM_NOT_FOUND)


def _term_matches(term_id: str) -> dict:
    return _listed(service.term_matches(term_id, zone_ids=None) or [])


@router.get(
    "/terms/{term_id}/reference-matches",
    response_model=TermReferenceMatchListResponse,
)
def list_term_reference_matches(term_id: str) -> dict:
    """Return a term's matches to reference terms, in every status.

    Ordered by ontology name, then reference term name. Each names the
    reference term (its id, the id its ontology's document gave it, name and
    description), its ontology's name and version, the status — ``suggested``,
    ``certified`` or ``rejected`` — and who set it and when. 404 when the term
    is not one ``GET /terms/{term_id}`` would return.
    """
    matches = service.term_matches(term_id, zone_ids=None)
    if matches is None:
        raise HTTPException(status_code=404, detail=_TERM_NOT_FOUND)
    return _listed(matches)


@router.post(
    "/terms/{term_id}/reference-matches",
    response_model=TermReferenceMatchListResponse,
)
def set_term_reference_match(
    request: Request, term_id: str, body: TermMatchSet
) -> dict:
    """Match a term to a reference term by hand, as certified.

    Works whether or not the match step suggested it, and over a rejection.
    A term holds one suggested-or-certified match per reference ontology, so
    any other one it had in that ontology is removed; rejections stay. The
    caller is recorded as the one who set it, and the term is embedded again
    so it can be found by the reference term's name.

    Needs edit permission on the term. Answers with the term's matches after
    the change. 404 for an unknown term or reference term.
    """
    _enforce_term_edit(request, term_id)
    _require_reference_term(body.reference_term_id)
    try:
        service.set_term_match(
            term_id,
            body.reference_term_id,
            user_id=resolve_internal_user(request, required=False),
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return _term_matches(term_id)


@router.post(
    "/terms/{term_id}/reference-matches/{reference_term_id}/certify",
    response_model=TermReferenceMatchListResponse,
)
def certify_term_reference_match(
    request: Request, term_id: str, reference_term_id: str
) -> dict:
    """Certify the match step's suggestion that a term means a reference term.

    The caller is recorded as the one who certified it, and the term is
    embedded again. Certifying a match that is already certified changes
    nothing. Needs edit permission on the term. 404 when there is no match to
    certify; 409 when the match was rejected, which only setting the match by
    hand overturns.
    """
    _enforce_term_edit(request, term_id)
    _require_reference_term(reference_term_id)
    status = matches_dal.fetch_term_match_status(term_id, reference_term_id)
    if status is None:
        raise HTTPException(status_code=404, detail=_NO_TERM_MATCH)
    if status == MatchStatus.REJECTED:
        raise HTTPException(
            status_code=409,
            detail="This match was rejected; set it by hand to certify it",
        )
    if status == MatchStatus.SUGGESTED and not service.certify_term_match(
        term_id,
        reference_term_id,
        user_id=resolve_internal_user(request, required=False),
    ):
        # Changed by someone else between the read and the write.
        raise HTTPException(status_code=409, detail="The match changed; read it again")
    return _term_matches(term_id)


@router.post(
    "/terms/{term_id}/reference-matches/{reference_term_id}/reject",
    response_model=TermReferenceMatchListResponse,
)
def reject_term_reference_match(
    request: Request, term_id: str, reference_term_id: str
) -> dict:
    """Record that a term does not mean a reference term.

    Works on a suggested or certified match, and on a pair never suggested.
    The match step will not suggest the pair again; remove the match to let
    it. The caller is recorded as the one who rejected it. When the match was
    certified, the term is embedded again without the reference name. Needs
    edit permission on the term. 404 for an unknown term or reference term.
    """
    _enforce_term_edit(request, term_id)
    _require_reference_term(reference_term_id)
    try:
        service.reject_term_match(
            term_id,
            reference_term_id,
            user_id=resolve_internal_user(request, required=False),
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return _term_matches(term_id)


@router.delete(
    "/terms/{term_id}/reference-matches/{reference_term_id}",
    response_model=TermReferenceMatchListResponse,
)
def remove_term_reference_match(
    request: Request, term_id: str, reference_term_id: str
) -> dict:
    """Remove a term's match to a reference term, whatever its status.

    Unlike a rejection, nothing is remembered: the next match run checks the
    term again and may suggest the pair. Removing a rejection is how it is
    undone. When the match was certified, the term is embedded again. Needs
    edit permission on the term. 404 when there is no such match.
    """
    _enforce_term_edit(request, term_id)
    _require_reference_term(reference_term_id)
    if service.remove_term_match(term_id, reference_term_id) is None:
        raise HTTPException(status_code=404, detail=_NO_TERM_MATCH)
    return _term_matches(term_id)


# ---------------------------------------------------------------------------
# A discovered attribute's matches
# ---------------------------------------------------------------------------


def _visible_attribute(term_id: str, attr_id: str) -> None:
    if not service.attribute_visible(term_id, attr_id, zone_ids=None):
        raise HTTPException(status_code=404, detail=_ATTRIBUTE_NOT_FOUND)


def _enforce_attribute_edit(request: Request, term_id: str, attr_id: str) -> None:
    """The edit check the column-attribute update route makes.

    That route asks about the attribute itself, which takes the catalog-wide
    edit permission and no owner group. 404 when the attribute is not one of
    the term's.
    """
    subject = edit_subject(attr_id)
    if subject is None:
        raise HTTPException(status_code=404, detail=_ATTRIBUTE_NOT_FOUND)
    enforce_edit(request, subject)
    _visible_attribute(term_id, attr_id)


def _require_reference_attribute(reference_attribute_id: str) -> None:
    if ontologies_dal.fetch_reference_attribute_by_id(reference_attribute_id) is None:
        raise HTTPException(status_code=404, detail=_REFERENCE_ATTRIBUTE_NOT_FOUND)


def _attribute_matches(term_id: str, attr_id: str) -> dict:
    return _listed(service.attribute_matches(term_id, attr_id, zone_ids=None) or [])


@router.get(
    "/terms/{term_id}/column-attributes/{attr_id}/reference-matches",
    response_model=AttributeReferenceMatchListResponse,
)
def list_attribute_reference_matches(term_id: str, attr_id: str) -> dict:
    """Return a column attribute's matches to reference attributes, in every status.

    As ``GET /terms/{term_id}/reference-matches``; each also names the
    reference term the reference attribute belongs to. 404 when the term is
    not visible or the attribute is not one of its own.
    """
    matches = service.attribute_matches(term_id, attr_id, zone_ids=None)
    if matches is None:
        raise HTTPException(status_code=404, detail=_ATTRIBUTE_NOT_FOUND)
    return _listed(matches)


@router.post(
    "/terms/{term_id}/column-attributes/{attr_id}/reference-matches",
    response_model=AttributeReferenceMatchListResponse,
)
def set_attribute_reference_match(
    request: Request, term_id: str, attr_id: str, body: AttributeMatchSet
) -> dict:
    """Match a column attribute to a reference attribute by hand, as certified.

    As ``POST /terms/{term_id}/reference-matches``: any other
    suggested-or-certified match the attribute had in that ontology is
    removed, and the attribute is embedded again. Needs the permission the
    column-attribute update route needs. 404 for an unknown attribute or
    reference attribute.
    """
    _enforce_attribute_edit(request, term_id, attr_id)
    _require_reference_attribute(body.reference_attribute_id)
    try:
        service.set_attribute_match(
            attr_id,
            body.reference_attribute_id,
            user_id=resolve_internal_user(request, required=False),
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return _attribute_matches(term_id, attr_id)


@router.post(
    "/terms/{term_id}/column-attributes/{attr_id}/reference-matches/"
    "{reference_attribute_id}/certify",
    response_model=AttributeReferenceMatchListResponse,
)
def certify_attribute_reference_match(
    request: Request, term_id: str, attr_id: str, reference_attribute_id: str
) -> dict:
    """Certify the match step's suggestion for a column attribute.

    As ``POST /terms/{term_id}/reference-matches/{reference_term_id}/certify``:
    404 when there is no match to certify, 409 when it was rejected.
    """
    _enforce_attribute_edit(request, term_id, attr_id)
    _require_reference_attribute(reference_attribute_id)
    status = matches_dal.fetch_attribute_match_status(attr_id, reference_attribute_id)
    if status is None:
        raise HTTPException(status_code=404, detail=_NO_ATTRIBUTE_MATCH)
    if status == MatchStatus.REJECTED:
        raise HTTPException(
            status_code=409,
            detail="This match was rejected; set it by hand to certify it",
        )
    if status == MatchStatus.SUGGESTED and not service.certify_attribute_match(
        attr_id,
        reference_attribute_id,
        user_id=resolve_internal_user(request, required=False),
    ):
        raise HTTPException(status_code=409, detail="The match changed; read it again")
    return _attribute_matches(term_id, attr_id)


@router.post(
    "/terms/{term_id}/column-attributes/{attr_id}/reference-matches/"
    "{reference_attribute_id}/reject",
    response_model=AttributeReferenceMatchListResponse,
)
def reject_attribute_reference_match(
    request: Request, term_id: str, attr_id: str, reference_attribute_id: str
) -> dict:
    """Record that a column attribute does not mean a reference attribute.

    As ``POST /terms/{term_id}/reference-matches/{reference_term_id}/reject``.
    """
    _enforce_attribute_edit(request, term_id, attr_id)
    _require_reference_attribute(reference_attribute_id)
    try:
        service.reject_attribute_match(
            attr_id,
            reference_attribute_id,
            user_id=resolve_internal_user(request, required=False),
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return _attribute_matches(term_id, attr_id)


@router.delete(
    "/terms/{term_id}/column-attributes/{attr_id}/reference-matches/"
    "{reference_attribute_id}",
    response_model=AttributeReferenceMatchListResponse,
)
def remove_attribute_reference_match(
    request: Request, term_id: str, attr_id: str, reference_attribute_id: str
) -> dict:
    """Remove a column attribute's match to a reference attribute, whatever its status.

    As ``DELETE /terms/{term_id}/reference-matches/{reference_term_id}``: the
    attribute's term is checked again on the next match run.
    """
    _enforce_attribute_edit(request, term_id, attr_id)
    _require_reference_attribute(reference_attribute_id)
    if service.remove_attribute_match(attr_id, reference_attribute_id) is None:
        raise HTTPException(status_code=404, detail=_NO_ATTRIBUTE_MATCH)
    return _attribute_matches(term_id, attr_id)


# ---------------------------------------------------------------------------
# Where is this held
# ---------------------------------------------------------------------------


@router.get(
    "/reference-terms/{reference_term_id}/matches",
    response_model=MatchedTermListResponse,
)
def list_terms_matched_to_reference_term(
    reference_term_id: str,
    status: list[MatchStatus] | None = _STATUS_QUERY,
) -> dict:
    """Return the discovered terms matched to a reference term, in every database.

    Answers "where do we hold this?": each term comes with the databases,
    schemas and tables it represents. Ordered by term name. 404 for an unknown
    reference term.
    """
    rows = service.terms_matched_to(
        reference_term_id, status or service.LIVE_STATUSES, zone_ids=None
    )
    if rows is None:
        raise HTTPException(status_code=404, detail=_REFERENCE_TERM_NOT_FOUND)
    return _listed(rows)


@router.get(
    "/reference-attributes/{reference_attribute_id}/matches",
    response_model=MatchedAttributeListResponse,
)
def list_attributes_matched_to_reference_attribute(
    reference_attribute_id: str,
    status: list[MatchStatus] | None = _STATUS_QUERY,
) -> dict:
    """Return the column attributes matched to a reference attribute, in every database.

    Each attribute comes with the term it belongs to and every column that
    holds it, with its table, schema and database. Ordered by attribute name,
    then term name. 404 for an unknown reference attribute.
    """
    rows = service.attributes_matched_to(
        reference_attribute_id, status or service.LIVE_STATUSES, zone_ids=None
    )
    if rows is None:
        raise HTTPException(status_code=404, detail=_REFERENCE_ATTRIBUTE_NOT_FOUND)
    return _listed(rows)


# ---------------------------------------------------------------------------
# Running the match step
# ---------------------------------------------------------------------------


@router.post(
    "/reference-matching/trigger", status_code=202, response_model=StatusResponse
)
def trigger_reference_matching(
    request: Request,
    background_tasks: BackgroundTasks,
    database_name: str | None = Query(
        default=None,
        description="Match only this database's terms. Omit to match every database.",
    ),
    force: bool = Query(
        default=False,
        description=(
            "Check every term again, not only those not yet checked against the "
            "current version of each reference ontology."
        ),
    ),
) -> dict[str, str]:
    """Start matching discovered terms and attributes to the reference ontologies.

    The run asks the model about each term that is due and can take minutes,
    so this answers at once and the run carries on; read
    ``GET /reference-matching/status`` for its progress and outcome. It writes
    suggestions only and never changes a certified or rejected match. With no
    reference ontology imported it does nothing.

    Compilation runs the same step when it ends, so 409 while a compilation
    is running, and while another run is. Needs catalog-wide edit permission.
    """
    _catalog_wide(request)
    try:
        matching.start_run(database_name, force=force)
    except matching.MatchRunRefused as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    background_tasks.add_task(matching.run, database_name, force=force)
    return {"status": "accepted"}


@router.get("/reference-matching/status", response_model=ReferenceMatchRunResponse)
def reference_matching_status() -> dict:
    """Report the latest match run started through this API.

    ``running`` is true until it ends. ``summary`` says how many terms were
    checked, how many term and attribute suggestions were written, and how
    many terms failed and will be tried again; ``error`` is set instead when
    the run failed. All empty before the first run since the server started.
    Runs at the end of a compilation are not reported here.
    """
    return {"data": matching.status()}

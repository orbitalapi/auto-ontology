# SPDX-FileCopyrightText: Copyright (c) 2026, COPYRIGHT-OWNER-TBC
# SPDX-License-Identifier: Apache-2.0

"""Matches between discovered terms and attributes and reference ones.

A match links a discovered term (``term``) to a reference term, or a discovered
attribute (``column_attribute``) to a reference attribute. Its status is
``suggested`` (the match step proposed it), ``certified`` (a person confirmed
or set it) or ``rejected`` (a person said no).

The rule every write here keeps: a discovered term holds at most one
suggested-or-certified match per reference ontology, and any number of
rejected ones; likewise a discovered attribute. Nothing here renames or edits
the discovered term or attribute.

Two kinds of writer:

* **A person**, through :func:`set_term_match`, :func:`certify_term_match`,
  :func:`reject_term_match` and their attribute twins. Each takes the id of the
  user making the change, recorded as ``created_by``/``modified_by``.
  :func:`remove_term_match` and :func:`remove_attribute_match` take a match
  away altogether, a rejection included, so the pair can be offered again.
* **The match step** (``auto_ontology.semantic.reference_match``), through
  :func:`replace_suggested_term_match`, :func:`replace_suggested_attribute_matches`
  and :func:`record_term_check`. These touch suggested rows only: a certified or
  rejected match is a person's decision and the step never changes it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from sqlalchemy import delete, func, select, update
from sqlalchemy.dialects.postgresql import insert

from auto_ontology.dal import schema as s
from auto_ontology.dal.session import store, write_transaction
from auto_ontology.dal.terms import visible_term_conditions
from auto_ontology.dal.users import resolve_accessible_catalog_ids

MatchStatus = s.MatchStatus

_LIVE = (MatchStatus.SUGGESTED.value, MatchStatus.CERTIFIED.value)


# ---------------------------------------------------------------------------
# Reads
# ---------------------------------------------------------------------------


def fetch_term_matches(term_id: str) -> list[dict[str, Any]]:
    """Every match of one discovered term, by ontology then reference term name.

    Each row names the reference ontology and term, the id the ontology's
    document gave the term (``reference_term_imported_id``), the reference
    term's description, the status, and who set it and when.
    """
    link, ref, ontology = (
        s.term__reference_term,
        s.reference_term,
        s.reference_ontology,
    )
    return store().query_read(
        select(
            link.c.term_id,
            link.c.reference_term_id,
            ref.c.imported_id.label("reference_term_imported_id"),
            ref.c.name.label("reference_term_name"),
            ref.c.description.label("reference_term_description"),
            ontology.c.id.label("reference_ontology_id"),
            ontology.c.name.label("reference_ontology_name"),
            ontology.c.version.label("reference_ontology_version"),
            link.c.status,
            link.c.created,
            link.c.created_by,
            link.c.modified,
            link.c.modified_by,
        )
        .select_from(
            link.join(ref, ref.c.id == link.c.reference_term_id).join(
                ontology, ontology.c.id == ref.c.reference_ontology_id
            )
        )
        .where(link.c.term_id == term_id)
        .order_by(ontology.c.name, ref.c.name)
    )


def fetch_attribute_matches(attribute_id: str) -> list[dict[str, Any]]:
    """Every match of one discovered attribute, as :func:`fetch_term_matches`."""
    link, ref, ref_term, ontology = (
        s.column_attribute__reference_attribute,
        s.reference_attribute,
        s.reference_term,
        s.reference_ontology,
    )
    return store().query_read(
        select(
            link.c.attribute_id,
            link.c.reference_attribute_id,
            ref.c.imported_id.label("reference_attribute_imported_id"),
            ref.c.name.label("reference_attribute_name"),
            ref.c.description.label("reference_attribute_description"),
            ref.c.required.label("reference_attribute_required"),
            ref_term.c.id.label("reference_term_id"),
            ref_term.c.name.label("reference_term_name"),
            ontology.c.id.label("reference_ontology_id"),
            ontology.c.name.label("reference_ontology_name"),
            ontology.c.version.label("reference_ontology_version"),
            link.c.status,
            link.c.created,
            link.c.created_by,
            link.c.modified,
            link.c.modified_by,
        )
        .select_from(
            link.join(ref, ref.c.id == link.c.reference_attribute_id)
            .join(ref_term, ref_term.c.id == ref.c.reference_term_id)
            .join(ontology, ontology.c.id == ref_term.c.reference_ontology_id)
        )
        .where(link.c.attribute_id == attribute_id)
        .order_by(ontology.c.name, ref.c.name)
    )


def fetch_term_match_status(term_id: str, reference_term_id: str) -> str | None:
    """The status of one term's match to one reference term, or ``None``."""
    link = s.term__reference_term
    rows = store().query_read(
        select(link.c.status).where(
            link.c.term_id == term_id, link.c.reference_term_id == reference_term_id
        )
    )
    return rows[0]["status"] if rows else None


def fetch_attribute_match_status(
    attribute_id: str, reference_attribute_id: str
) -> str | None:
    """The status of one attribute's match to one reference attribute, or ``None``."""
    link = s.column_attribute__reference_attribute
    rows = store().query_read(
        select(link.c.status).where(
            link.c.attribute_id == attribute_id,
            link.c.reference_attribute_id == reference_attribute_id,
        )
    )
    return rows[0]["status"] if rows else None


def attribute_belongs_to_term(attribute_id: str, term_id: str) -> bool:
    """Whether the column attribute is one of the term's."""
    link = s.column_attribute__term
    return bool(
        store().query_read(
            select(link.c.attribute_id).where(
                link.c.attribute_id == attribute_id, link.c.term_id == term_id
            )
        )
    )


def catalog_database_exists(database_name: str) -> bool:
    """Whether the catalog holds a database called *database_name*."""
    database = s.catalog_database
    return bool(
        store().query_read(
            select(database.c.id).where(database.c.name == database_name).limit(1)
        )
    )


def _status_values(statuses: Iterable[MatchStatus]) -> list[str]:
    return [MatchStatus(status).value for status in statuses]


def _tables_of_terms(term_ids: Iterable[str]) -> dict[str, list[dict[str, Any]]]:
    """Term id -> the tables it represents, by database, schema and table name.

    Each table carries its id and name and its schema's and database's names,
    and the database's id.
    """
    ids = sorted(set(term_ids))
    if not ids:
        return {}
    table, schema, database = s.catalog_table, s.catalog_schema, s.catalog_database
    found: dict[str, list[dict[str, Any]]] = {}
    for row in store().query_read(
        select(
            s.table__term.c.term_id,
            table.c.id.label("table_id"),
            table.c.name.label("table_name"),
            schema.c.name.label("schema_name"),
            database.c.id.label("database_id"),
            database.c.name.label("database_name"),
        )
        .select_from(
            s.table__term.join(table, table.c.id == s.table__term.c.table_id)
            .join(schema, schema.c.id == table.c.schema_id)
            .join(database, database.c.id == schema.c.database_id)
        )
        .where(s.table__term.c.term_id.in_(ids))
        .order_by(database.c.name, schema.c.name, table.c.name, table.c.id)
    ):
        term_id = row.pop("term_id")
        found.setdefault(term_id, []).append(dict(row))
    return found


def fetch_term_database_names(term_ids: Iterable[str]) -> dict[str, list[str]]:
    """Term id -> the sorted names of the databases it represents a table in."""
    return {
        term_id: sorted({table["database_name"] for table in tables})
        for term_id, tables in _tables_of_terms(term_ids).items()
    }


def fetch_terms_matched_to(
    reference_term_id: str,
    statuses: Iterable[MatchStatus] = (MatchStatus.SUGGESTED, MatchStatus.CERTIFIED),
    *,
    zone_ids: list[str] | None = None,
    data_ids_by_zone: dict[str, set[str]] | None = None,
) -> list[dict[str, Any]]:
    """Where one reference term is held: the discovered terms matched to it.

    Spans every database in the store, by term name. Only matches in
    *statuses* count: by default suggested and certified, which leaves out
    rejected ones; ``(MatchStatus.CERTIFIED,)`` gives certified only.

    Each row has ``term_id``, ``term_name``, ``term_description``, ``status``,
    ``database_names`` (sorted) and ``tables``: every table the term
    represents, with ``table_id``, ``table_name``, ``schema_name``,
    ``database_id`` and ``database_name``.

    *zone_ids* and *data_ids_by_zone* are the caller's zone scope, taken as
    ``terms.fetch_all_terms`` takes them: a term with any table outside the
    scope is left out entirely. ``None`` is unscoped.
    """
    link = s.term__reference_term
    rows = store().query_read(
        select(
            s.term.c.id.label("term_id"),
            s.term.c.name.label("term_name"),
            s.term.c.description.label("term_description"),
            link.c.status,
        )
        .select_from(link.join(s.term, s.term.c.id == link.c.term_id))
        .where(
            link.c.reference_term_id == reference_term_id,
            link.c.status.in_(_status_values(statuses)),
            *visible_term_conditions(zone_ids, data_ids_by_zone),
        )
        .order_by(s.term.c.name, s.term.c.id)
    )
    tables = _tables_of_terms(row["term_id"] for row in rows)
    return [
        {
            **row,
            "database_names": sorted(
                {table["database_name"] for table in tables.get(row["term_id"], [])}
            ),
            "tables": tables.get(row["term_id"], []),
        }
        for row in rows
    ]


def fetch_attributes_matched_to(
    reference_attribute_id: str,
    statuses: Iterable[MatchStatus] = (MatchStatus.SUGGESTED, MatchStatus.CERTIFIED),
    *,
    zone_ids: list[str] | None = None,
    data_ids_by_zone: dict[str, set[str]] | None = None,
) -> list[dict[str, Any]]:
    """Where one reference attribute is held: the discovered attributes matched to it.

    Spans every database in the store, by attribute name then term name.
    *statuses* as for :func:`fetch_terms_matched_to`.

    Each row has ``attribute_id``, ``attribute_name``, ``status``, the term
    the attribute belongs to (``term_id``, ``term_name``; the lowest id when
    it belongs to several, ``None`` when to none) and ``columns``: every column
    holding the attribute, with ``column_id``, ``column_name``, ``table_id``,
    ``table_name``, ``schema_name``, ``database_id`` and ``database_name``.

    With a zone scope, an attribute is left out when its table, or the table
    of any column holding it, is outside the scope.
    """
    link, attribute = s.column_attribute__reference_attribute, s.column_attribute
    rows = store().query_read(
        select(
            attribute.c.id.label("attribute_id"),
            attribute.c.name.label("attribute_name"),
            attribute.c.table_id,
            link.c.status,
        )
        .select_from(link.join(attribute, attribute.c.id == link.c.attribute_id))
        .where(
            link.c.reference_attribute_id == reference_attribute_id,
            link.c.status.in_(_status_values(statuses)),
        )
    )
    if not rows:
        return []
    ids = sorted({row["attribute_id"] for row in rows})

    column, table, schema, database = (
        s.catalog_column,
        s.catalog_table,
        s.catalog_schema,
        s.catalog_database,
    )
    columns: dict[str, list[dict[str, Any]]] = {}
    for row in store().query_read(
        select(
            s.column__has_attribute.c.attribute_id,
            column.c.id.label("column_id"),
            column.c.name.label("column_name"),
            table.c.id.label("table_id"),
            table.c.name.label("table_name"),
            schema.c.name.label("schema_name"),
            database.c.id.label("database_id"),
            database.c.name.label("database_name"),
        )
        .select_from(
            s.column__has_attribute.join(
                column, column.c.id == s.column__has_attribute.c.column_id
            )
            .join(table, table.c.id == column.c.table_id)
            .join(schema, schema.c.id == table.c.schema_id)
            .join(database, database.c.id == schema.c.database_id)
        )
        .where(s.column__has_attribute.c.attribute_id.in_(ids))
        .order_by(database.c.name, schema.c.name, table.c.name, column.c.name)
    ):
        attribute_id = row.pop("attribute_id")
        columns.setdefault(attribute_id, []).append(dict(row))

    owners: dict[str, dict[str, Any]] = {}
    for row in store().query_read(
        select(
            s.column_attribute__term.c.attribute_id,
            s.term.c.id.label("term_id"),
            s.term.c.name.label("term_name"),
        )
        .select_from(
            s.column_attribute__term.join(
                s.term, s.term.c.id == s.column_attribute__term.c.term_id
            )
        )
        .where(s.column_attribute__term.c.attribute_id.in_(ids))
        .order_by(s.column_attribute__term.c.attribute_id, s.term.c.id)
    ):
        owners.setdefault(row["attribute_id"], row)

    scope = resolve_accessible_catalog_ids(zone_ids, data_ids_by_zone)
    visible = None if scope is None else set(scope["table_ids"])
    found: list[dict[str, Any]] = []
    for row in rows:
        held = columns.get(row["attribute_id"], [])
        if visible is not None and not (
            row["table_id"] in visible
            and all(place["table_id"] in visible for place in held)
        ):
            continue
        owner = owners.get(row["attribute_id"]) or {}
        found.append(
            {
                "attribute_id": row["attribute_id"],
                "attribute_name": row["attribute_name"],
                "term_id": owner.get("term_id"),
                "term_name": owner.get("term_name"),
                "status": row["status"],
                "columns": held,
            }
        )
    found.sort(
        key=lambda row: (
            row["attribute_name"],
            row["term_name"] or "",
            row["attribute_id"],
        )
    )
    return found


def fetch_reference_coverage(
    ontology_id: str,
    *,
    zone_ids: list[str] | None = None,
    data_ids_by_zone: dict[str, set[str]] | None = None,
) -> list[dict[str, Any]]:
    """How much each term of one reference ontology is used, across every database.

    One row per reference term, by name: ``reference_term_id``,
    ``imported_id``, ``name``, and how many discovered terms are matched to it
    as ``certified``, ``suggested`` and ``rejected``. A reference term nothing
    is matched to has zeros, which is what a coverage view needs to show.
    Only terms inside the zone scope are counted, as for
    :func:`fetch_terms_matched_to`.
    """
    link, reference = s.term__reference_term, s.reference_term
    visible_links = (
        select(link.c.reference_term_id, link.c.status)
        .select_from(link.join(s.term, s.term.c.id == link.c.term_id))
        .where(*visible_term_conditions(zone_ids, data_ids_by_zone))
        .subquery("visible_links")
    )

    def _count(status: MatchStatus):
        return (
            func.count()
            .filter(visible_links.c.status == status.value)
            .label(status.value)
        )

    return store().query_read(
        select(
            reference.c.id.label("reference_term_id"),
            reference.c.imported_id,
            reference.c.name,
            _count(MatchStatus.CERTIFIED),
            _count(MatchStatus.SUGGESTED),
            _count(MatchStatus.REJECTED),
        )
        .select_from(
            reference.outerjoin(
                visible_links,
                visible_links.c.reference_term_id == reference.c.id,
            )
        )
        .where(reference.c.reference_ontology_id == ontology_id)
        .group_by(reference.c.id)
        .order_by(reference.c.name)
    )


def fetch_database_coverage(
    ontology_id: str,
    database_name: str,
    *,
    zone_ids: list[str] | None = None,
    data_ids_by_zone: dict[str, set[str]] | None = None,
) -> dict[str, int]:
    """How much of one database is matched to one reference ontology.

    Counts the database's discovered terms (those representing a table in it)
    and splits them three ways: ``certified`` when the term has a certified
    match in the ontology, ``suggested`` when it has only a suggestion, and
    ``unmatched`` otherwise, a rejection included. ``terms`` is their total.
    Only terms inside the zone scope are counted, as for
    :func:`fetch_terms_matched_to`.
    """
    in_database = (
        select(s.table__term.c.term_id)
        .select_from(
            s.table__term.join(
                s.catalog_table, s.catalog_table.c.id == s.table__term.c.table_id
            )
            .join(
                s.catalog_schema,
                s.catalog_schema.c.id == s.catalog_table.c.schema_id,
            )
            .join(
                s.catalog_database,
                s.catalog_database.c.id == s.catalog_schema.c.database_id,
            )
        )
        .where(s.catalog_database.c.name == database_name)
    )
    term_ids = [
        row["id"]
        for row in store().query_read(
            select(s.term.c.id).where(
                s.term.c.id.in_(in_database),
                *visible_term_conditions(zone_ids, data_ids_by_zone),
            )
        )
    ]
    statuses: dict[str, set[str]] = {}
    for row in fetch_term_match_rows(term_ids, ontology_id):
        statuses.setdefault(row["term_id"], set()).add(row["status"])
    certified = sum(MatchStatus.CERTIFIED.value in found for found in statuses.values())
    suggested = sum(
        MatchStatus.CERTIFIED.value not in found
        and MatchStatus.SUGGESTED.value in found
        for found in statuses.values()
    )
    return {
        "terms": len(term_ids),
        "certified": certified,
        "suggested": suggested,
        "unmatched": len(term_ids) - certified - suggested,
    }


def fetch_certified_matches_to(
    reference_term_ids: Iterable[str], reference_attribute_ids: Iterable[str]
) -> list[dict[str, Any]]:
    """The certified matches to these reference terms and attributes.

    For an import about to remove them: their matches go by cascade, and the
    certified ones are a person's decisions, so the import reports them. Each
    row says which kind of match it is (``term`` or ``attribute``) and names
    both ends by id and name.
    """
    term_ids, attribute_ids = list(reference_term_ids), list(reference_attribute_ids)
    rows: list[dict[str, Any]] = []
    certified = MatchStatus.CERTIFIED.value
    if term_ids:
        link = s.term__reference_term
        rows.extend(
            {"kind": "term", **row}
            for row in store().query_read(
                select(
                    s.reference_ontology.c.name.label("reference_ontology"),
                    s.reference_term.c.imported_id.label("reference_id"),
                    s.reference_term.c.name.label("reference_name"),
                    s.term.c.id.label("discovered_id"),
                    s.term.c.name.label("discovered_name"),
                )
                .select_from(
                    link.join(
                        s.reference_term,
                        s.reference_term.c.id == link.c.reference_term_id,
                    )
                    .join(
                        s.reference_ontology,
                        s.reference_ontology.c.id
                        == s.reference_term.c.reference_ontology_id,
                    )
                    .join(s.term, s.term.c.id == link.c.term_id)
                )
                .where(
                    link.c.reference_term_id.in_(term_ids),
                    link.c.status == certified,
                )
                .order_by(s.reference_term.c.imported_id, s.term.c.name)
            )
        )
    if term_ids or attribute_ids:
        link = s.column_attribute__reference_attribute
        attribute = s.reference_attribute
        rows.extend(
            {"kind": "attribute", **row}
            for row in store().query_read(
                select(
                    s.reference_ontology.c.name.label("reference_ontology"),
                    attribute.c.imported_id.label("reference_id"),
                    attribute.c.name.label("reference_name"),
                    s.column_attribute.c.id.label("discovered_id"),
                    s.column_attribute.c.name.label("discovered_name"),
                )
                .select_from(
                    link.join(
                        attribute, attribute.c.id == link.c.reference_attribute_id
                    )
                    .join(
                        s.reference_term,
                        s.reference_term.c.id == attribute.c.reference_term_id,
                    )
                    .join(
                        s.reference_ontology,
                        s.reference_ontology.c.id
                        == s.reference_term.c.reference_ontology_id,
                    )
                    .join(
                        s.column_attribute,
                        s.column_attribute.c.id == link.c.attribute_id,
                    )
                )
                .where(
                    attribute.c.id.in_(attribute_ids)
                    | attribute.c.reference_term_id.in_(term_ids),
                    link.c.status == certified,
                )
                .order_by(attribute.c.imported_id, s.column_attribute.c.name)
            )
        )
    return rows


# ---------------------------------------------------------------------------
# Certified matches, for what the agent searches and reads
# ---------------------------------------------------------------------------
#
# Only certified matches reach the question-answering agent: a suggestion might
# be wrong. A term or attribute with none is left out of each result, so an
# empty result means there is nothing to add.


def _certified_term_rows(
    owner_column: Any, owner_ids: list[str], joined: Any, *where: Any
) -> list[dict[str, Any]]:
    """Certified term matches reached through *joined*, keyed by *owner_column*.

    *joined* must contain ``term__reference_term``; the reference term and its
    ontology are joined on here.
    """
    link, reference, ontology = (
        s.term__reference_term,
        s.reference_term,
        s.reference_ontology,
    )
    return store().query_read(
        select(
            owner_column.label("owner_id"),
            reference.c.name,
            reference.c.synonyms,
            ontology.c.name.label("ontology"),
        )
        .select_from(
            joined.join(reference, reference.c.id == link.c.reference_term_id).join(
                ontology, ontology.c.id == reference.c.reference_ontology_id
            )
        )
        .where(
            owner_column.in_(owner_ids),
            link.c.status == MatchStatus.CERTIFIED.value,
            *where,
        )
        .order_by(owner_column, ontology.c.name, reference.c.name)
    )


def _group_references(rows: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in rows:
        owner_id = row.pop("owner_id")
        if "synonyms" in row:
            row["synonyms"] = [synonym for synonym in row["synonyms"] or [] if synonym]
        listed = grouped.setdefault(owner_id, [])
        if row not in listed:
            listed.append(row)
    return grouped


def fetch_certified_term_references(
    term_ids: Iterable[str],
) -> dict[str, list[dict[str, Any]]]:
    """Term id -> the reference terms it is certified to, by ontology then name.

    Each has ``name``, ``synonyms`` and ``ontology`` (the reference ontology's
    name).
    """
    ids = sorted(set(term_ids))
    if not ids:
        return {}
    link = s.term__reference_term
    return _group_references(_certified_term_rows(link.c.term_id, ids, link))


def fetch_certified_table_references(
    table_ids: Iterable[str],
) -> dict[str, list[dict[str, Any]]]:
    """Table id -> the reference terms its terms are certified to.

    As :func:`fetch_certified_term_references`, through the semantic terms
    that represent each table; one reference term reached through two terms is
    listed once.
    """
    ids = sorted(set(table_ids))
    if not ids:
        return {}
    link = s.term__reference_term
    joined = s.table__term.join(s.term, s.term.c.id == s.table__term.c.term_id).join(
        link, link.c.term_id == s.term.c.id
    )
    return _group_references(
        _certified_term_rows(
            s.table__term.c.table_id, ids, joined, s.term.c.source == "semantic"
        )
    )


def fetch_certified_attribute_references(
    attribute_ids: Iterable[str],
) -> dict[str, list[dict[str, Any]]]:
    """Attribute id -> the reference attributes it is certified to.

    Each has ``name``, ``reference_term_name`` (the reference term the
    reference attribute belongs to) and ``ontology``, by ontology then name.
    """
    ids = sorted(set(attribute_ids))
    if not ids:
        return {}
    link = s.column_attribute__reference_attribute
    rows = store().query_read(
        select(
            link.c.attribute_id.label("owner_id"),
            s.reference_attribute.c.name,
            s.reference_term.c.name.label("reference_term_name"),
            s.reference_ontology.c.name.label("ontology"),
        )
        .select_from(
            _attribute_ontology_join().join(
                s.reference_ontology,
                s.reference_ontology.c.id == s.reference_term.c.reference_ontology_id,
            )
        )
        .where(
            link.c.attribute_id.in_(ids),
            link.c.status == MatchStatus.CERTIFIED.value,
        )
        .order_by(
            link.c.attribute_id,
            s.reference_ontology.c.name,
            s.reference_attribute.c.name,
        )
    )
    return _group_references(rows)


# ---------------------------------------------------------------------------
# Reads for the match step
# ---------------------------------------------------------------------------


def fetch_terms_for_matching(database_name: str | None) -> list[dict[str, Any]]:
    """The discovered terms of one database, or of every database, by name.

    A term counts when it represents at least one table there; a term with no
    table is not shown anywhere today, so it is not matched either.
    """
    tables = s.table__term.join(
        s.catalog_table, s.catalog_table.c.id == s.table__term.c.table_id
    )
    in_scope = select(s.table__term.c.term_id)
    if database_name is not None:
        in_scope = in_scope.select_from(
            tables.join(
                s.catalog_schema, s.catalog_schema.c.id == s.catalog_table.c.schema_id
            ).join(
                s.catalog_database,
                s.catalog_database.c.id == s.catalog_schema.c.database_id,
            )
        ).where(s.catalog_database.c.name == database_name)
    return [
        {**row, "synonyms": list(row["synonyms"] or [])}
        for row in store().query_read(
            select(s.term.c.id, s.term.c.name, s.term.c.description, s.term.c.synonyms)
            .where(
                s.term.c.id.in_(in_scope),
                s.term.c.source == "semantic",
            )
            .order_by(s.term.c.name)
        )
    ]


def fetch_term_tables(term_id: str) -> list[dict[str, Any]]:
    """The tables one term represents, each with its columns in order."""
    table, schema, column = s.catalog_table, s.catalog_schema, s.catalog_column
    tables = [
        {**row, "columns": []}
        for row in store().query_read(
            select(
                table.c.id,
                table.c.name,
                table.c.description,
                schema.c.name.label("schema_name"),
            )
            .select_from(
                s.table__term.join(table, table.c.id == s.table__term.c.table_id).join(
                    schema, schema.c.id == table.c.schema_id
                )
            )
            .where(s.table__term.c.term_id == term_id)
            .order_by(schema.c.name, table.c.name)
        )
    ]
    by_id = {row["id"]: row for row in tables}
    if by_id:
        for row in store().query_read(
            select(
                column.c.table_id,
                column.c.name,
                column.c.description,
                column.c.data_type,
            )
            .where(column.c.table_id.in_(list(by_id)))
            .order_by(column.c.table_id, column.c.ordinal_position, column.c.name)
        ):
            by_id[row["table_id"]]["columns"].append(dict(row))
    return tables


def fetch_term_attributes(term_id: str) -> list[dict[str, Any]]:
    """The attributes of one discovered term, by name, with their column's description."""
    attribute, column = s.column_attribute, s.catalog_column
    return store().query_read(
        select(
            attribute.c.id,
            attribute.c.name,
            attribute.c.description,
            attribute.c.source_column,
            attribute.c.datatype,
            column.c.description.label("column_description"),
            column.c.data_type,
        )
        .select_from(
            s.column_attribute__term.join(
                attribute, attribute.c.id == s.column_attribute__term.c.attribute_id
            ).outerjoin(
                column,
                (column.c.table_id == attribute.c.table_id)
                & (column.c.name == attribute.c.source_column),
            )
        )
        .where(s.column_attribute__term.c.term_id == term_id)
        .order_by(attribute.c.name, attribute.c.id)
    )


def fetch_term_checks(term_ids: Iterable[str], ontology_id: str) -> dict[str, int]:
    """Term id -> the ontology revision it was last checked against."""
    check = s.term__reference_ontology
    ids = list(term_ids)
    if not ids:
        return {}
    return {
        row["term_id"]: row["revision"]
        for row in store().query_read(
            select(check.c.term_id, check.c.revision).where(
                check.c.reference_ontology_id == ontology_id,
                check.c.term_id.in_(ids),
            )
        )
    }


def fetch_term_match_rows(
    term_ids: Iterable[str], ontology_id: str
) -> list[dict[str, Any]]:
    """The matches of these terms into one ontology: term, reference term, status."""
    link = s.term__reference_term
    ids = list(term_ids)
    if not ids:
        return []
    return store().query_read(
        select(link.c.term_id, link.c.reference_term_id, link.c.status)
        .join(s.reference_term, s.reference_term.c.id == link.c.reference_term_id)
        .where(
            link.c.term_id.in_(ids),
            s.reference_term.c.reference_ontology_id == ontology_id,
        )
    )


def fetch_attribute_match_rows(
    attribute_ids: Iterable[str], ontology_id: str
) -> list[dict[str, Any]]:
    """The matches of these attributes into one ontology, as :func:`fetch_term_match_rows`."""
    link = s.column_attribute__reference_attribute
    ids = list(attribute_ids)
    if not ids:
        return []
    return store().query_read(
        select(link.c.attribute_id, link.c.reference_attribute_id, link.c.status)
        .select_from(_attribute_ontology_join())
        .where(
            link.c.attribute_id.in_(ids),
            s.reference_term.c.reference_ontology_id == ontology_id,
        )
    )


def _attribute_ontology_join():
    link = s.column_attribute__reference_attribute
    return link.join(
        s.reference_attribute,
        s.reference_attribute.c.id == link.c.reference_attribute_id,
    ).join(
        s.reference_term,
        s.reference_term.c.id == s.reference_attribute.c.reference_term_id,
    )


# ---------------------------------------------------------------------------
# Writes by a person
# ---------------------------------------------------------------------------


def _ontology_of_reference_term(reference_term_id: str) -> str:
    rows = store().query_read(
        select(s.reference_term.c.reference_ontology_id).where(
            s.reference_term.c.id == reference_term_id
        )
    )
    if not rows:
        raise LookupError(f"No reference term with id {reference_term_id!r}")
    return rows[0]["reference_ontology_id"]


def _ontology_of_reference_attribute(reference_attribute_id: str) -> str:
    rows = store().query_read(
        select(s.reference_term.c.reference_ontology_id)
        .join(
            s.reference_attribute,
            s.reference_attribute.c.reference_term_id == s.reference_term.c.id,
        )
        .where(s.reference_attribute.c.id == reference_attribute_id)
    )
    if not rows:
        raise LookupError(f"No reference attribute with id {reference_attribute_id!r}")
    return rows[0]["reference_ontology_id"]


def _require(table, row_id: str, what: str) -> None:
    if not store().query_read(select(table.c.id).where(table.c.id == row_id)):
        raise LookupError(f"No {what} with id {row_id!r}")


def _upsert_status(
    link,
    keys: dict[str, str],
    status: MatchStatus,
    user_id: str | None,
) -> None:
    store().query_write(
        insert(link)
        .values(**keys, status=status.value, created_by=user_id, modified_by=user_id)
        .on_conflict_do_update(
            index_elements=list(keys),
            set_={
                "status": status.value,
                "modified": func.now(),
                "modified_by": user_id,
            },
        )
    )


def _drop_other_live_term_matches(
    term_id: str, ontology_id: str, keep_reference_term_id: str
) -> None:
    """Remove the term's other suggested or certified match in this ontology."""
    link = s.term__reference_term
    store().query_write(
        delete(link).where(
            link.c.term_id == term_id,
            link.c.reference_term_id != keep_reference_term_id,
            link.c.status.in_(_LIVE),
            link.c.reference_term_id.in_(
                select(s.reference_term.c.id).where(
                    s.reference_term.c.reference_ontology_id == ontology_id
                )
            ),
        )
    )


def _drop_other_live_attribute_matches(
    attribute_id: str, ontology_id: str, keep_reference_attribute_id: str
) -> None:
    link = s.column_attribute__reference_attribute
    store().query_write(
        delete(link).where(
            link.c.attribute_id == attribute_id,
            link.c.reference_attribute_id != keep_reference_attribute_id,
            link.c.status.in_(_LIVE),
            link.c.reference_attribute_id.in_(_ontology_attribute_ids(ontology_id)),
        )
    )


def _ontology_attribute_ids(ontology_id: str):
    return (
        select(s.reference_attribute.c.id)
        .join(
            s.reference_term,
            s.reference_term.c.id == s.reference_attribute.c.reference_term_id,
        )
        .where(s.reference_term.c.reference_ontology_id == ontology_id)
    )


def _drop_suggested_attribute_matches_of_term(
    term_id: str, ontology_id: str, except_reference_term_id: str | None
) -> None:
    """Remove the step's attribute suggestions for this term's attributes.

    They were made against the reference term the term was matched to. Once
    that match changes, they point at another term's attributes. Suggestions to
    *except_reference_term_id*'s attributes are kept.
    """
    link = s.column_attribute__reference_attribute
    targets = _ontology_attribute_ids(ontology_id)
    if except_reference_term_id is not None:
        targets = targets.where(
            s.reference_attribute.c.reference_term_id != except_reference_term_id
        )
    store().query_write(
        delete(link).where(
            link.c.status == MatchStatus.SUGGESTED.value,
            link.c.attribute_id.in_(
                select(s.column_attribute__term.c.attribute_id).where(
                    s.column_attribute__term.c.term_id == term_id
                )
            ),
            link.c.reference_attribute_id.in_(targets),
        )
    )


def _forget_check(term_id: str, ontology_id: str) -> None:
    """Make the term due a check against the ontology on the next run."""
    check = s.term__reference_ontology
    store().query_write(
        delete(check).where(
            check.c.term_id == term_id, check.c.reference_ontology_id == ontology_id
        )
    )


def set_term_match(
    term_id: str, reference_term_id: str, *, user_id: str | None = None
) -> None:
    """Match a term to a reference term by hand, as certified.

    Any other suggested or certified match the term has in that ontology is
    removed, since a term holds one live match per ontology; rejected ones
    stay. Works whether or not the pair was suggested, and over a rejection.
    The term becomes due a check, so the next run matches its attributes to
    the reference term's. Raises ``LookupError`` for an unknown id.
    """
    with write_transaction():
        _require(s.term, term_id, "term")
        ontology_id = _ontology_of_reference_term(reference_term_id)
        _drop_other_live_term_matches(term_id, ontology_id, reference_term_id)
        _drop_suggested_attribute_matches_of_term(
            term_id, ontology_id, reference_term_id
        )
        _upsert_status(
            s.term__reference_term,
            {"term_id": term_id, "reference_term_id": reference_term_id},
            MatchStatus.CERTIFIED,
            user_id,
        )
        _forget_check(term_id, ontology_id)


def certify_term_match(
    term_id: str, reference_term_id: str, *, user_id: str | None = None
) -> bool:
    """Confirm a suggested match. ``False`` when there is no such suggestion."""
    link = s.term__reference_term
    return bool(
        store().query_write(
            update(link)
            .where(
                link.c.term_id == term_id,
                link.c.reference_term_id == reference_term_id,
                link.c.status == MatchStatus.SUGGESTED.value,
            )
            .values(
                status=MatchStatus.CERTIFIED.value,
                modified=func.now(),
                modified_by=user_id,
            )
            .returning(link.c.term_id)
        )
    )


def _was_certified(link: Any, keys: dict[str, str]) -> bool:
    """Whether the pair in *link* is stored as certified, before a write changes it."""
    return bool(
        store().query_read(
            select(link.c.status).where(
                *(link.c[column] == value for column, value in keys.items()),
                link.c.status == MatchStatus.CERTIFIED.value,
            )
        )
    )


def reject_term_match(
    term_id: str, reference_term_id: str, *, user_id: str | None = None
) -> bool:
    """Record that a term does not mean a reference term.

    Works on a suggested or certified match, and on a pair never suggested.
    The match step will not offer that reference term to this term again.
    Attribute suggestions made against it go, and the term becomes due a
    check, so the next run can look for a better match. Raises
    ``LookupError`` for an unknown id.

    Returns whether the match was certified until now. Only then does the
    rejection change what the term can be found by, so only then does the
    caller need to embed it again.
    """
    keys = {"term_id": term_id, "reference_term_id": reference_term_id}
    with write_transaction():
        _require(s.term, term_id, "term")
        ontology_id = _ontology_of_reference_term(reference_term_id)
        was_certified = _was_certified(s.term__reference_term, keys)
        _upsert_status(s.term__reference_term, keys, MatchStatus.REJECTED, user_id)
        link = s.column_attribute__reference_attribute
        store().query_write(
            delete(link).where(
                link.c.status == MatchStatus.SUGGESTED.value,
                link.c.attribute_id.in_(
                    select(s.column_attribute__term.c.attribute_id).where(
                        s.column_attribute__term.c.term_id == term_id
                    )
                ),
                link.c.reference_attribute_id.in_(
                    select(s.reference_attribute.c.id).where(
                        s.reference_attribute.c.reference_term_id == reference_term_id
                    )
                ),
            )
        )
        _forget_check(term_id, ontology_id)
    return was_certified


def set_attribute_match(
    attribute_id: str, reference_attribute_id: str, *, user_id: str | None = None
) -> None:
    """Match an attribute to a reference attribute by hand, as certified.

    As :func:`set_term_match`: the attribute's other live match in that
    ontology goes, rejected ones stay. Raises ``LookupError`` for an unknown id.
    """
    with write_transaction():
        _require(s.column_attribute, attribute_id, "column attribute")
        ontology_id = _ontology_of_reference_attribute(reference_attribute_id)
        _drop_other_live_attribute_matches(
            attribute_id, ontology_id, reference_attribute_id
        )
        _upsert_status(
            s.column_attribute__reference_attribute,
            {
                "attribute_id": attribute_id,
                "reference_attribute_id": reference_attribute_id,
            },
            MatchStatus.CERTIFIED,
            user_id,
        )


def certify_attribute_match(
    attribute_id: str, reference_attribute_id: str, *, user_id: str | None = None
) -> bool:
    """Confirm a suggested attribute match. ``False`` when there is no such suggestion."""
    link = s.column_attribute__reference_attribute
    return bool(
        store().query_write(
            update(link)
            .where(
                link.c.attribute_id == attribute_id,
                link.c.reference_attribute_id == reference_attribute_id,
                link.c.status == MatchStatus.SUGGESTED.value,
            )
            .values(
                status=MatchStatus.CERTIFIED.value,
                modified=func.now(),
                modified_by=user_id,
            )
            .returning(link.c.attribute_id)
        )
    )


def reject_attribute_match(
    attribute_id: str, reference_attribute_id: str, *, user_id: str | None = None
) -> bool:
    """Record that an attribute does not mean a reference attribute.

    The match step will not offer it to this attribute again. Raises
    ``LookupError`` for an unknown id. Returns whether the match was certified
    until now, as :func:`reject_term_match` does.
    """
    keys = {
        "attribute_id": attribute_id,
        "reference_attribute_id": reference_attribute_id,
    }
    with write_transaction():
        _require(s.column_attribute, attribute_id, "column attribute")
        _ontology_of_reference_attribute(reference_attribute_id)
        was_certified = _was_certified(s.column_attribute__reference_attribute, keys)
        _upsert_status(
            s.column_attribute__reference_attribute,
            keys,
            MatchStatus.REJECTED,
            user_id,
        )
    return was_certified


def remove_term_match(term_id: str, reference_term_id: str) -> str | None:
    """Take a term's match to a reference term away, whatever its status.

    Unlike a rejection, nothing is remembered: the match step may offer the
    pair again. Attribute suggestions made against the reference term go too,
    and the term becomes due a check against the ontology, so the next run
    looks at it again rather than treating it as already answered.

    Returns the status the match had, or ``None`` when there was none and
    nothing changed.
    """
    link = s.term__reference_term
    with write_transaction():
        removed = store().query_write(
            delete(link)
            .where(
                link.c.term_id == term_id,
                link.c.reference_term_id == reference_term_id,
            )
            .returning(link.c.status)
        )
        if not removed:
            return None
        attribute_link = s.column_attribute__reference_attribute
        store().query_write(
            delete(attribute_link).where(
                attribute_link.c.status == MatchStatus.SUGGESTED.value,
                attribute_link.c.attribute_id.in_(
                    select(s.column_attribute__term.c.attribute_id).where(
                        s.column_attribute__term.c.term_id == term_id
                    )
                ),
                attribute_link.c.reference_attribute_id.in_(
                    select(s.reference_attribute.c.id).where(
                        s.reference_attribute.c.reference_term_id == reference_term_id
                    )
                ),
            )
        )
        _forget_check(term_id, _ontology_of_reference_term(reference_term_id))
    return removed[0]["status"]


def remove_attribute_match(
    attribute_id: str, reference_attribute_id: str
) -> str | None:
    """Take an attribute's match to a reference attribute away, whatever its status.

    As :func:`remove_term_match`. Attributes are matched as part of their term,
    so each term the attribute belongs to becomes due a check against the
    ontology. Returns the status the match had, or ``None`` when there was none.
    """
    link = s.column_attribute__reference_attribute
    with write_transaction():
        removed = store().query_write(
            delete(link)
            .where(
                link.c.attribute_id == attribute_id,
                link.c.reference_attribute_id == reference_attribute_id,
            )
            .returning(link.c.status)
        )
        if not removed:
            return None
        ontology_id = _ontology_of_reference_attribute(reference_attribute_id)
        check = s.term__reference_ontology
        store().query_write(
            delete(check).where(
                check.c.reference_ontology_id == ontology_id,
                check.c.term_id.in_(
                    select(s.column_attribute__term.c.term_id).where(
                        s.column_attribute__term.c.attribute_id == attribute_id
                    )
                ),
            )
        )
    return removed[0]["status"]


# ---------------------------------------------------------------------------
# Writes by the match step
# ---------------------------------------------------------------------------


def replace_suggested_term_match(
    term_id: str, ontology_id: str, reference_term_id: str | None
) -> bool:
    """Make *reference_term_id* the term's suggestion in this ontology, or clear it.

    The term's previous suggestion in the ontology is removed. The new one is
    written only when the term has no certified match there and the pair was
    not rejected. Attribute suggestions made against another reference term go
    too. Returns whether a suggestion was written.
    """
    link = s.term__reference_term
    in_ontology = select(s.reference_term.c.id).where(
        s.reference_term.c.reference_ontology_id == ontology_id
    )
    store().query_write(
        delete(link).where(
            link.c.term_id == term_id,
            link.c.status == MatchStatus.SUGGESTED.value,
            link.c.reference_term_id.in_(in_ontology),
        )
    )
    _drop_suggested_attribute_matches_of_term(term_id, ontology_id, reference_term_id)
    if reference_term_id is None:
        return False
    decided = store().query_read(
        select(link.c.reference_term_id).where(
            link.c.term_id == term_id,
            link.c.reference_term_id.in_(in_ontology),
            (link.c.status == MatchStatus.CERTIFIED.value)
            | (link.c.reference_term_id == reference_term_id),
        )
    )
    if decided:
        return False
    store().query_write(
        insert(link).values(
            term_id=term_id,
            reference_term_id=reference_term_id,
            status=MatchStatus.SUGGESTED.value,
        )
    )
    return True


def replace_suggested_attribute_matches(
    attribute_ids: Iterable[str], ontology_id: str, matches: Mapping[str, str]
) -> int:
    """Replace the suggestions of these attributes in one ontology with *matches*.

    *matches* maps attribute id to reference attribute id. Every suggestion
    the attributes had in the ontology is removed first; a new one is written
    only for an attribute with no certified match there, to a reference
    attribute it was not rejected from. Returns how many were written.
    """
    ids = list(attribute_ids)
    if not ids:
        return 0
    link = s.column_attribute__reference_attribute
    in_ontology = _ontology_attribute_ids(ontology_id)
    store().query_write(
        delete(link).where(
            link.c.attribute_id.in_(ids),
            link.c.status == MatchStatus.SUGGESTED.value,
            link.c.reference_attribute_id.in_(in_ontology),
        )
    )
    wanted = {key: value for key, value in matches.items() if key in set(ids)}
    if not wanted:
        return 0
    decided = store().query_read(
        select(link.c.attribute_id, link.c.reference_attribute_id, link.c.status).where(
            link.c.attribute_id.in_(list(wanted)),
            link.c.reference_attribute_id.in_(in_ontology),
        )
    )
    certified = {
        row["attribute_id"]
        for row in decided
        if row["status"] == MatchStatus.CERTIFIED.value
    }
    taken = {(row["attribute_id"], row["reference_attribute_id"]) for row in decided}
    rows = [
        {
            "attribute_id": attribute_id,
            "reference_attribute_id": reference_attribute_id,
            "status": MatchStatus.SUGGESTED.value,
        }
        for attribute_id, reference_attribute_id in sorted(wanted.items())
        if attribute_id not in certified
        and (attribute_id, reference_attribute_id) not in taken
    ]
    if rows:
        store().query_write(insert(link).values(rows))
    return len(rows)


def record_term_check(term_id: str, ontology_id: str, revision: int) -> None:
    """Record that the term was checked against this revision of the ontology."""
    check = s.term__reference_ontology
    store().query_write(
        insert(check)
        .values(term_id=term_id, reference_ontology_id=ontology_id, revision=revision)
        .on_conflict_do_update(
            index_elements=[check.c.term_id, check.c.reference_ontology_id],
            set_={"revision": revision, "checked": func.now()},
        )
    )

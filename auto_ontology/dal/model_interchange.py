# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Auto Ontology model YAML export and import.

CRUD over the catalog and semantic entities, driven by a YAML document.

``imported_id`` is the mechanism the whole import turns on: entities are matched
by the YAML ``id`` against ``imported_id`` *or* the live ``id``, so re-importing
a document is a no-op and importing onto an existing catalog adopts it rather
than duplicating it.

The whole import is **one transaction**, so a failure part-way leaves nothing
behind rather than a catalog with half its semantics on top.
"""

from __future__ import annotations

import logging
from collections import Counter
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import Any

from sqlalchemy import func, literal, select, update
from sqlalchemy.dialects.postgresql import insert

from auto_ontology.catalog.constants import Props
from auto_ontology.catalog.model import CatalogNode
from auto_ontology.catalog.store.queries import add_query
from auto_ontology.dal import schema as s
from auto_ontology.dal.reference_matches import (
    fetch_certified_attribute_references,
    fetch_certified_matches_to,
    fetch_certified_term_references,
)
from auto_ontology.dal.custom_analyses import (
    detach_existing_sql_edges as detach_ca_sql_edges,
)
from auto_ontology.dal.session import store, write_transaction
from auto_ontology.dal.sql_attributes import (
    detach_existing_sql_edges,
    fetch_sql_attribute_docs,
    link_to_term,
)
from auto_ontology.semantic.reference_vectors import build_reference_term_row
from auto_ontology.semantic.constants import (
    SEMANTIC_SOURCE,
    SQL_ATTR_SOURCE_BRIDGE,
    SQL_ATTR_SOURCE_MANUAL,
    SQL_ATTR_SOURCE_SQL,
    SQL_ATTR_SOURCE_TABLE,
)
from auto_ontology.server.model_interchange.embed import (
    ColumnCatalogMeta,
    ImportEmbedBuffer,
    build_column_attribute_semantic_rows,
    build_column_data_row,
    build_custom_analysis_semantic_row,
    build_sql_attribute_rows_from_docs,
    build_sql_attribute_semantic_row,
    build_table_data_row,
    build_term_semantic_rows,
)
from auto_ontology.server.model_interchange.schemas import (
    AutoOntologyModelDocument,
    ModelColumn,
    ModelColumnAttribute,
    ModelCustomAnalysis,
    ModelDatabase,
    ModelDataLayer,
    ModelForeignKey,
    ModelJoin,
    ModelReferenceMatch,
    ModelReferenceOntology,
    ModelReferenceTerm,
    ModelSchema,
    ModelSemanticFk,
    ModelSemanticLayer,
    ModelSqlAttribute,
    ModelSqlAttributesBySource,
    ModelTable,
    ModelTerm,
)
from auto_ontology.catalog.sql_parse import parse_query_single
from auto_ontology.server.sql_utils import (
    SqlParseError,
    get_dialects,
    get_schemas,
    validate_sql,
)
from auto_ontology.utils.sample_values import dump_sample_values, parse_sample_values

logger = logging.getLogger(__name__)

_SOURCE_TO_YAML_KEY: dict[str, str] = {
    SQL_ATTR_SOURCE_MANUAL: "manual",
    SQL_ATTR_SOURCE_TABLE: "table",
    SQL_ATTR_SOURCE_SQL: "sql",
    SQL_ATTR_SOURCE_BRIDGE: "bridge_table",
}

_YAML_KEY_TO_SOURCE: dict[str, str] = {v: k for k, v in _SOURCE_TO_YAML_KEY.items()}

_YAML_SOURCE_KEYS = ("manual", "table", "sql", "bridge_table")


class ModelInterchangeError(Exception):
    """Base error for model interchange operations."""


class UnknownDatabaseIdsError(ModelInterchangeError):
    """Raised when one or more requested database ids do not exist."""

    def __init__(self, database_ids: list[str]) -> None:
        self.database_ids = database_ids
        super().__init__(f"Unknown database id(s): {', '.join(database_ids)}")


class ModelImportValidationError(ModelInterchangeError):
    """Raised when an import payload references ids outside the export scope."""


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------


def _nullable_or_default(raw: Any) -> bool:
    """The stored boolean, defaulting an undetermined column to nullable.

    The catalog stores ``is_nullable`` as a real boolean but leaves it NULL
    when the connector could not determine it; the export schema types it as a
    plain ``bool``. Absent has always meant nullable — the permissive reading
    for a constraint we cannot prove — so that is what NULL becomes here.

    This is the *only* place the two vocabularies meet. It used to be a pair of
    string parsers on both sides of the store, because the column held
    ``'YES'``/``'NO'`` and ``bool('NO')`` is ``True``.
    """
    return True if raw is None else bool(raw)


def _database_scope(database_ids: list[str]):
    """An empty id list means **every** database, not none.

    Reading it the other way would silently export an empty document.
    """
    if not database_ids:
        return literal(True)
    return s.catalog_database.c.id.in_(list(database_ids))


def _catalog_join():
    return (
        s.catalog_database.join(
            s.catalog_schema, s.catalog_schema.c.database_id == s.catalog_database.c.id
        )
        .join(s.catalog_table, s.catalog_table.c.schema_id == s.catalog_schema.c.id)
        .join(s.catalog_column, s.catalog_column.c.table_id == s.catalog_table.c.id)
    )


def validate_database_ids(database_ids: list[str]) -> None:
    """Raise :class:`UnknownDatabaseIdsError` when any id is missing."""
    if not database_ids:
        return
    known = {row["id"] for row in store().query_read(select(s.catalog_database.c.id))}
    unknown = [db_id for db_id in database_ids if db_id not in known]
    if unknown:
        raise UnknownDatabaseIdsError(unknown)


def _export_catalog(database_ids: list[str]) -> list[dict[str, Any]]:
    return [
        dict(r)
        for r in store().query_read(
            select(
                s.catalog_database.c.id.label("db_id"),
                s.catalog_database.c.name.label("db_name"),
                s.catalog_schema.c.id.label("schema_id"),
                s.catalog_schema.c.name.label("schema_name"),
                s.catalog_table.c.id.label("table_id"),
                s.catalog_table.c.name.label("table_name"),
                s.catalog_table.c.description.label("table_description"),
                s.catalog_table.c.pk,
                s.catalog_table.c.table_type,
                s.catalog_column.c.id.label("column_id"),
                # The same column twice: `column_id` is what the document is
                # keyed by, `column_live_id` is what the SQL parser resolves to.
                # They coincide today and `_column_live_id_map` translates
                # between them, so an export that ever keys the document by
                # something else (an `imported_id`, say) keeps working.
                s.catalog_column.c.id.label("column_live_id"),
                s.catalog_column.c.name.label("column_name"),
                s.catalog_column.c.description.label("column_description"),
                s.catalog_column.c.data_type.label("column_type"),
                s.catalog_column.c.sample_values,
                s.catalog_column.c.is_unique,
                s.catalog_column.c.is_nullable,
                s.catalog_column.c.ordinal_position,
            )
            .select_from(_catalog_join())
            .where(_database_scope(database_ids))
            .order_by(
                s.catalog_database.c.name,
                s.catalog_schema.c.name,
                s.catalog_table.c.name,
                s.catalog_column.c.ordinal_position,
            )
        )
    ]


def _export_foreign_keys(database_ids: list[str]) -> list[dict[str, Any]]:
    target = s.catalog_column.alias("fk_target")
    return [
        dict(r)
        for r in store().query_read(
            select(
                s.catalog_column.c.id.label("source_column_id"),
                target.c.id.label("target_column_id"),
            )
            .select_from(
                _catalog_join()
                .join(
                    s.column__foreign_key,
                    s.column__foreign_key.c.source_column_id == s.catalog_column.c.id,
                )
                .join(target, target.c.id == s.column__foreign_key.c.target_column_id)
            )
            .where(_database_scope(database_ids))
            .distinct()
        )
    ]


def _export_joins(database_ids: list[str]) -> list[dict[str, Any]]:
    """Joins whose **both** ends are in scope.

    The target table has to belong to a scoped database too, or the export
    carries a join pointing at a table the document does not contain — which
    the importer then cannot resolve.
    """
    target_table = s.catalog_table.alias("join_target")
    target_schema = s.catalog_schema.alias("join_target_schema")
    target_database = s.catalog_database.alias("join_target_database")

    statement = (
        select(
            s.table__join.c.source_table_id,
            s.table__join.c.target_table_id,
            s.table__join.c.join_columns,
        )
        .select_from(
            s.catalog_database.join(
                s.catalog_schema,
                s.catalog_schema.c.database_id == s.catalog_database.c.id,
            )
            .join(s.catalog_table, s.catalog_table.c.schema_id == s.catalog_schema.c.id)
            .join(
                s.table__join, s.table__join.c.source_table_id == s.catalog_table.c.id
            )
            .join(target_table, target_table.c.id == s.table__join.c.target_table_id)
            .join(target_schema, target_schema.c.id == target_table.c.schema_id)
            .join(target_database, target_database.c.id == target_schema.c.database_id)
        )
        .where(_database_scope(database_ids))
        .distinct()
    )
    if database_ids:
        statement = statement.where(target_database.c.id.in_(list(database_ids)))
    return [dict(r) for r in store().query_read(statement)]


def _export_terms(database_ids: list[str]) -> list[dict[str, Any]]:
    """Terms represented by an in-scope table, with **all** their represents.

    A term reached through one scoped table exports every table representing
    it, scoped or not, which keeps a partial export honest about a term it only
    partly owns.
    """
    in_scope = (
        select(s.table__term.c.term_id)
        .select_from(
            s.table__term.join(
                s.catalog_table, s.catalog_table.c.id == s.table__term.c.table_id
            )
            .join(
                s.catalog_schema, s.catalog_schema.c.id == s.catalog_table.c.schema_id
            )
            .join(
                s.catalog_database,
                s.catalog_database.c.id == s.catalog_schema.c.database_id,
            )
        )
        .where(_database_scope(database_ids))
        .distinct()
    )
    terms = store().query_read(
        select(
            s.term.c.id,
            s.term.c.name,
            s.term.c.description,
            s.term.c.generation_status,
            s.term.c.generation_note,
        )
        .where(s.term.c.id.in_(in_scope), s.term.c.source == SEMANTIC_SOURCE)
        .order_by(s.term.c.name)
    )
    term_ids = [row["id"] for row in terms]
    if not term_ids:
        return []

    represents: dict[str, list[str]] = {}
    for row in store().query_read(
        select(s.table__term.c.term_id, s.table__term.c.table_id)
        .where(s.table__term.c.term_id.in_(term_ids))
        .order_by(s.table__term.c.table_id)
    ):
        represents.setdefault(row["term_id"], []).append(row["table_id"])

    attributes: dict[str, list[dict[str, Any]]] = {}
    for row in store().query_read(
        select(
            s.column_attribute__term.c.term_id,
            s.column_attribute.c.id,
            s.column_attribute.c.name,
            s.column_attribute.c.description,
            s.column__has_attribute.c.column_id,
        )
        .select_from(
            s.column_attribute__term.join(
                s.column_attribute,
                s.column_attribute.c.id == s.column_attribute__term.c.attribute_id,
            ).join(
                s.column__has_attribute,
                s.column__has_attribute.c.attribute_id == s.column_attribute.c.id,
            )
        )
        .where(s.column_attribute__term.c.term_id.in_(term_ids))
        .distinct()
        .order_by(s.column_attribute.c.id)
    ):
        attributes.setdefault(row["term_id"], []).append(
            {
                "id": row["id"],
                "name": row["name"],
                "description": row["description"] or "",
                "column_id": row["column_id"],
            }
        )

    term_matches = _export_matches(_TERM_MATCHES, term_ids)
    attribute_matches = _export_matches(
        _ATTRIBUTE_MATCHES,
        [attr["id"] for attrs in attributes.values() for attr in attrs],
    )
    for attrs in attributes.values():
        for attr in attrs:
            attr["matches"] = attribute_matches.get(attr["id"], [])

    return [
        {
            "id": row["id"],
            "name": row["name"],
            "description": row["description"] or "",
            "generation_status": row["generation_status"],
            "generation_note": row["generation_note"],
            "represents": represents.get(row["id"], []),
            "columns_attributes": attributes.get(row["id"], []),
            "matches": term_matches.get(row["id"], []),
        }
        for row in terms
    ]


def _export_matches(
    kind: _MatchKind, owner_ids: list[str]
) -> dict[str, list[dict[str, Any]]]:
    """Owner id -> its matches, each named by ontology name and document id.

    The reference side leaves by the id its ontology's document gave it, never
    by this store's row id, so another store holding the same ontology finds
    it. Every status is exported, rejections included, so a decision survives
    the trip. Ordered by ontology name, then id.
    """
    if not owner_ids:
        return {}
    link, reference, ontology = kind.link, kind.reference, s.reference_ontology
    owner_column = link.c[kind.owner_column]
    joined, ontology_column = _with_reference_ontology(kind)
    matches: dict[str, list[dict[str, Any]]] = {}
    for row in store().query_read(
        select(
            owner_column.label("owner_id"),
            ontology.c.name.label("ontology"),
            ontology.c.version,
            reference.c.imported_id.label("id"),
            link.c.status,
        )
        .select_from(joined.join(ontology, ontology.c.id == ontology_column))
        .where(owner_column.in_(sorted(set(owner_ids))))
        .order_by(owner_column, ontology.c.name, reference.c.imported_id)
    ):
        matches.setdefault(row["owner_id"], []).append(
            {
                "ontology": row["ontology"],
                "version": row["version"] or "",
                "id": row["id"],
                "status": row["status"],
            }
        )
    return matches


def _export_semantic_fks(database_ids: list[str]) -> list[dict[str, Any]]:
    return [
        dict(r)
        for r in store().query_read(
            select(
                s.column__semantic_fk.c.column_id,
                s.column__semantic_fk.c.attribute_id.label("column_attribute_id"),
                s.column__semantic_fk.c.use_in_join_paths,
            )
            .select_from(
                _catalog_join().join(
                    s.column__semantic_fk,
                    s.column__semantic_fk.c.column_id == s.catalog_column.c.id,
                )
            )
            .where(_database_scope(database_ids))
            .distinct()
        )
    ]


def _export_sql_owners(database_ids: list[str], link_table, owner_table, owner_column):
    """The statement and database behind each SqlAttribute/CustomAnalysis."""
    return (
        select(
            owner_table.c.id,
            owner_table.c.name,
            owner_table.c.description,
            s.sql_query.c.sql_full_query.label("sql"),
            s.catalog_database.c.name.label("database_name"),
        )
        .select_from(
            s.catalog_database.join(
                s.catalog_schema,
                s.catalog_schema.c.database_id == s.catalog_database.c.id,
            )
            .join(s.catalog_table, s.catalog_table.c.schema_id == s.catalog_schema.c.id)
            .join(
                s.sql_query__table,
                s.sql_query__table.c.table_id == s.catalog_table.c.id,
            )
            .join(s.sql_query, s.sql_query.c.id == s.sql_query__table.c.sql_query_id)
            .join(link_table, link_table.c.sql_query_id == s.sql_query.c.id)
            .join(owner_table, owner_table.c.id == owner_column)
        )
        .where(_database_scope(database_ids))
        .distinct()
    )


def _export_sql_attributes(database_ids: list[str]) -> list[dict[str, Any]]:
    statement = _export_sql_owners(
        database_ids,
        s.sql_attribute__sql,
        s.sql_attribute,
        s.sql_attribute__sql.c.attribute_id,
    )
    statement = (
        statement.add_columns(
            s.sql_attribute.c.expression,
            s.sql_attribute.c.source,
            s.term.c.id.label("term_id"),
        )
        .join(
            s.sql_attribute__term,
            s.sql_attribute__term.c.attribute_id == s.sql_attribute.c.id,
        )
        .join(s.term, s.term.c.id == s.sql_attribute__term.c.term_id)
        .order_by(s.sql_attribute.c.name)
    )
    return [
        {
            **dict(row),
            "description": row["description"] or "",
            "expression": row["expression"] or "",
            "source": row["source"] or SQL_ATTR_SOURCE_MANUAL,
        }
        for row in store().query_read(statement)
    ]


def _export_custom_analyses(database_ids: list[str]) -> list[dict[str, Any]]:
    statement = _export_sql_owners(
        database_ids,
        s.custom_analysis__sql,
        s.custom_analysis,
        s.custom_analysis__sql.c.analysis_id,
    ).order_by(s.custom_analysis.c.name)
    return [
        {**dict(row), "description": row["description"] or ""}
        for row in store().query_read(statement)
    ]


def fetch_export_rows(database_ids: list[str]) -> dict[str, Any]:
    """The raw rows :func:`assemble_export_document` turns into a document."""
    return {
        "catalog": _export_catalog(database_ids),
        "foreign_keys": _export_foreign_keys(database_ids),
        "joins": _export_joins(database_ids),
        "terms": _export_terms(database_ids),
        "semantic_fks": _export_semantic_fks(database_ids),
        "sql_attributes": _export_sql_attributes(database_ids),
        "custom_analyses": _export_custom_analyses(database_ids),
    }


def _catalog_ids(databases: list[ModelDatabase]) -> tuple[set[str], set[str]]:
    """Return the table and column ids the exported catalog actually carries."""
    tables = [
        table
        for database in databases
        for schema in database.schemas
        for table in schema.tables
    ]
    return (
        {table.id for table in tables},
        {column.id for table in tables for column in table.columns},
    )


def _scoped_ids(values: Iterable[Any], known: set[str]) -> list[str]:
    """Keep the ids present in the exported catalog, in their original order.

    A scoped export must be importable on its own. Emitting a reference to a
    table the document does not carry -- a Term also represented in another
    database, say -- makes the document unimportable anywhere, because the
    importer has nothing to resolve it against.

    The importer is *also* tolerant of unresolvable references (see
    ``_remap_optional``), so this is belt and braces: the document stays
    self-contained, and a document produced elsewhere still imports.
    """
    return [str(value) for value in values if str(value) in known]


def assemble_export_document(
    rows: dict[str, Any],
    *,
    dialect_by_db_name: dict[str, str],
    sql_column_resolver: Any,
) -> AutoOntologyModelDocument:
    """Build a validated document from raw export rows."""
    databases = _assemble_databases(rows["catalog"], dialect_by_db_name)
    table_ids, column_ids = _catalog_ids(databases)
    live_to_catalog_column_id = _column_live_id_map(rows["catalog"])
    foreign_keys = [
        ModelForeignKey(
            source_column_id=str(row["source_column_id"]),
            target_column_id=str(row["target_column_id"]),
        )
        for row in rows["foreign_keys"]
        if str(row.get("source_column_id") or "") in column_ids
        and str(row.get("target_column_id") or "") in column_ids
    ]
    joins = [
        ModelJoin(
            source_table_id=str(row["source_table_id"]),
            target_table_id=str(row["target_table_id"]),
            join_columns=row.get("join_columns") or [],
        )
        for row in rows["joins"]
        if str(row.get("source_table_id") or "") in table_ids
        and str(row.get("target_table_id") or "") in table_ids
    ]
    terms = [
        ModelTerm(
            id=str(row["id"]),
            name=row.get("name") or "",
            description=row.get("description") or "",
            generation_status=row.get("generation_status") or "generated",
            generation_note=row.get("generation_note"),
            represents=_scoped_ids(row.get("represents") or [], table_ids),
            columns_attributes=[
                ModelColumnAttribute(
                    id=str(attr["id"]),
                    name=attr.get("name") or "",
                    description=attr.get("description") or "",
                    column_id=str(attr.get("column_id") or ""),
                    matches=_model_matches(attr.get("matches")),
                )
                for attr in (row.get("columns_attributes") or [])
                if attr.get("id") and str(attr.get("column_id") or "") in column_ids
            ],
            matches=_model_matches(row.get("matches")),
        )
        for row in rows["terms"]
        if row.get("id")
    ]
    _term_ids = {term.id for term in terms}
    _attribute_ids = {attr.id for term in terms for attr in term.columns_attributes}
    semantic_fks = [
        ModelSemanticFk(
            column_attribute_id=str(row["column_attribute_id"]),
            column_id=str(row["column_id"]),
            use_in_join_paths=bool(row.get("use_in_join_paths", True)),
        )
        for row in rows["semantic_fks"]
        if str(row.get("column_attribute_id") or "") in _attribute_ids
        and str(row.get("column_id") or "") in column_ids
    ]
    sql_attributes = _assemble_sql_attributes(
        rows["sql_attributes"],
        sql_column_resolver,
        column_ids=column_ids,
        term_ids=_term_ids,
        live_to_catalog_column_id=live_to_catalog_column_id,
    )
    custom_analyses = [
        ModelCustomAnalysis(
            id=str(row["id"]),
            name=row.get("name") or "",
            description=row.get("description") or "",
            sql=row.get("sql") or "",
            sql_column_is=_scoped_column_ids(
                sql_column_resolver(row.get("sql") or "", row.get("database_name")),
                live_to_catalog_column_id,
                column_ids,
            ),
        )
        for row in rows["custom_analyses"]
        if row.get("id")
    ]
    return AutoOntologyModelDocument(
        data_layer=ModelDataLayer(
            databases=databases, foreign_keys=foreign_keys, joins=joins
        ),
        semantic_layer=ModelSemanticLayer(
            terms=terms,
            semantic_fks=semantic_fks,
            sql_attributes=sql_attributes,
            custom_analyses=custom_analyses,
        ),
        zones=[],
    )


def _model_matches(rows: list[dict[str, Any]] | None) -> list[ModelReferenceMatch]:
    return [ModelReferenceMatch(**row) for row in rows or []]


def _column_live_id_map(catalog_rows: list[dict[str, Any]]) -> dict[str, str]:
    """Map live column ids to the id used in the exported catalog.

    An exported catalog id is not required to be the column's live ``id`` --
    a previously-imported model can keep the id it was imported under. The
    SQL parser behind ``sql_column_resolver``
    (:func:`auto_ontology.server.sql_utils.get_schemas`) only ever resolves columns by
    the live ``id``, so the two id spaces can diverge. See
    :func:`_scoped_column_ids`.
    """
    return {
        str(row["column_live_id"]): str(row["column_id"])
        for row in catalog_rows
        if row.get("column_id") and row.get("column_live_id")
    }


def _scoped_column_ids(
    values: Iterable[Any],
    live_to_catalog_column_id: dict[str, str],
    known: set[str],
) -> list[str]:
    """Translate SQL-resolver column ids into catalog ids, then scope them.

    Without the translation, every column belonging to a previously
    imported table would fail the membership check below (its live id is
    never a key of *known*), and ``sql_column_is`` would silently come back
    empty for the vast majority of SQL attributes/custom analyses.
    """
    translated = (
        live_to_catalog_column_id.get(str(value), str(value)) for value in values
    )
    return _scoped_ids(translated, known)


def _assemble_databases(
    catalog_rows: list[dict[str, Any]],
    dialect_by_db_name: dict[str, str],
) -> list[ModelDatabase]:
    db_map: dict[str, dict[str, Any]] = {}
    for row in catalog_rows:
        db_id = str(row["db_id"])
        db_entry = db_map.setdefault(
            db_id,
            {
                "id": db_id,
                "dialect": dialect_by_db_name.get(row.get("db_name") or "", ""),
                "schemas": {},
            },
        )
        schema_id = str(row["schema_id"])
        schema_entry = db_entry["schemas"].setdefault(
            schema_id,
            {
                "id": schema_id,
                "name": row.get("schema_name") or "",
                "database_name": row.get("db_name") or "",
                "tables": {},
            },
        )
        table_id = str(row["table_id"])
        table_entry = schema_entry["tables"].setdefault(
            table_id,
            {
                "id": table_id,
                "name": row.get("table_name") or "",
                "description": row.get("table_description") or "",
                "pk": row.get("pk") or [],
                "type": row.get("table_type") or "",
                "columns": [],
            },
        )
        if row.get("column_id"):
            table_entry["columns"].append(
                ModelColumn(
                    id=str(row["column_id"]),
                    name=row.get("column_name") or "",
                    description=row.get("column_description") or "",
                    type=row.get("column_type") or "",
                    # Decoded, not rendered: the exported document is
                    # re-importable, so an integer column has to leave as
                    # numbers to come back as numbers.
                    sample_values=parse_sample_values(row.get("sample_values")) or [],
                    is_nullable=_nullable_or_default(row.get("is_nullable")),
                    is_unique=bool(row.get("is_unique") or False),
                ),
            )

    databases: list[ModelDatabase] = []
    for db_entry in db_map.values():
        schemas = [
            ModelSchema(
                id=schema_entry["id"],
                name=schema_entry["name"],
                database_name=schema_entry["database_name"],
                tables=[
                    ModelTable(**table_entry)
                    for table_entry in schema_entry["tables"].values()
                ],
            )
            for schema_entry in db_entry["schemas"].values()
        ]
        databases.append(
            ModelDatabase(
                id=db_entry["id"], dialect=db_entry["dialect"], schemas=schemas
            )
        )
    databases.sort(key=lambda db: db.id)
    return databases


def _assemble_sql_attributes(
    rows: list[dict[str, Any]],
    sql_column_resolver: Any,
    *,
    term_ids: set[str],
    column_ids: set[str],
    live_to_catalog_column_id: dict[str, str],
) -> ModelSqlAttributesBySource:
    grouped: dict[str, list[ModelSqlAttribute]] = {key: [] for key in _YAML_SOURCE_KEYS}
    for row in rows:
        # An attribute whose Term did not make the document references an id the
        # importer cannot resolve, so it is dropped rather than emitted dangling.
        if term_ids is not None and str(row.get("term_id") or "") not in term_ids:
            continue
        yaml_key = _SOURCE_TO_YAML_KEY.get(row.get("source") or "", "manual")
        sql_text = row.get("sql") or row.get("expression") or ""
        grouped[yaml_key].append(
            ModelSqlAttribute(
                id=str(row["id"]),
                name=row.get("name") or "",
                description=row.get("description") or "",
                sql=sql_text,
                sql_column_is=_scoped_column_ids(
                    sql_column_resolver(sql_text, row.get("database_name")),
                    live_to_catalog_column_id,
                    column_ids,
                ),
                term_id=str(row.get("term_id") or ""),
            ),
        )
    return ModelSqlAttributesBySource(**grouped)


def _column_ids_from_sql(
    sql: str, dialects: list[str], schemas: dict[str, Any]
) -> list[str]:
    try:
        query_obj = parse_query_single(sql=sql, dialects=dialects, schemas=schemas)
    except Exception:
        logger.debug("Could not resolve sql_column_is for SQL snippet", exc_info=True)
        return []
    if query_obj is None:
        return []
    return [str(col_id) for col_id in query_obj.get_column_ids() if col_id]


def resolve_sql_column_ids(sql: str, database_name: str | None) -> list[str]:
    """Parse SQL against the scoped catalog and return referenced column ids.

    ``sql_column_is`` is a best-effort enrichment: a broken connector or a
    transient catalog-lookup failure for *database_name* must not raise out
    of here, or callers assembling an export/import document would fail
    entirely over what is, at worst, a missing cross-reference.
    """
    if not sql.strip():
        return []
    try:
        dialects = get_dialects(database_name)
        schemas = get_schemas(database_name)
    except Exception:
        logger.debug(
            "Could not build dialects/schemas for database %r; skipping "
            "sql_column_is for this SQL snippet",
            database_name,
            exc_info=True,
        )
        return []
    return _column_ids_from_sql(sql, dialects, schemas)


def make_cached_sql_column_resolver() -> Callable[[str, str | None], list[str]]:
    """Build a ``sql_column_resolver`` that reuses ``(dialects, schemas)`` per database.

    A single export calls this once per sql_attribute/custom_analysis, and
    those usually share a handful of database names. Unlike
    :func:`resolve_sql_column_ids`, which rebuilds the whole catalog snapshot
    on every call (see :func:`_cached_dialects_and_schemas`), the resolver
    returned here caches that snapshot for the lifetime of one export.
    """
    cache: dict[str | None, tuple[list[str], dict[str, Any]]] = {}

    def _resolve(sql: str, database_name: str | None) -> list[str]:
        if not sql.strip():
            return []
        dialects, schemas = _safe_cached_dialects_and_schemas(cache, database_name)
        return _column_ids_from_sql(sql, dialects, schemas)

    return _resolve


# ---------------------------------------------------------------------------
# Import
# ---------------------------------------------------------------------------


def _resolve_entities_batch(
    table,
    items: list[tuple[str, dict[str, Any]]],
) -> dict[str, tuple[str, bool]]:
    """``{yaml_id: (live_id, created)}`` for a whole same-table batch.

    Matches on ``imported_id`` **or** the live ``id`` — the second is what makes
    the first import onto an existing catalog adopt it rather than duplicate it.
    A row found this way has its ``imported_id`` stamped if it had none, so the
    *next* import matches it the fast way.

    Three statements regardless of batch size — one ``INSERT ... RETURNING``
    rather than a create per row.
    """
    if not items:
        return {}

    # Duplicate YAML ids within one batch: keep the first create_props, which is
    # what repeated sequential calls did -- the first creates, the rest find.
    deduped: dict[str, dict[str, Any]] = {}
    for imported_id, create_props in items:
        deduped.setdefault(imported_id, create_props)
    imported_ids = list(deduped)

    existing: dict[str, str] = {}
    for row in store().query_read(
        select(table.c.id, table.c.imported_id).where(
            table.c.imported_id.in_(imported_ids) | table.c.id.in_(imported_ids)
        )
    ):
        # A row can match by either column. Its own id wins only when nothing
        # already claimed that payload id by imported_id, so a row explicitly
        # stamped by a previous import is never shadowed by an id collision.
        if row["imported_id"] in deduped:
            existing[row["imported_id"]] = row["id"]
        elif row["id"] in deduped:
            existing.setdefault(row["id"], row["id"])

    result: dict[str, tuple[str, bool]] = {}
    to_create: list[tuple[str, dict[str, Any]]] = []
    for imported_id, create_props in deduped.items():
        live_id = existing.get(imported_id)
        if live_id is None:
            to_create.append((imported_id, dict(create_props or {})))
            continue
        result[imported_id] = (live_id, False)
        # Stamp it so the *next* import matches by imported_id directly. Only
        # when unset -- overwriting would relabel a row another payload owns.
        store().query_write(
            update(table)
            .where(table.c.id == live_id, table.c.imported_id.is_(None))
            .values(imported_id=imported_id)
        )

    if to_create:
        rows = store().query_write(
            insert(table)
            .values(
                [
                    {**props, "imported_id": imported_id}
                    for imported_id, props in to_create
                ]
            )
            .returning(table.c.id, table.c.imported_id)
        )
        for row in rows:
            result[row["imported_id"]] = (row["id"], True)

    return result


def _link(table, rows: list[dict[str, Any]]) -> None:
    """Idempotent link-table insert; ``[]`` is a no-op, not an empty INSERT."""
    if not rows:
        return
    store().query_write(insert(table).values(rows).on_conflict_do_nothing())


def _payload_identity(table):
    """``coalesce(imported_id, id)`` — the identity an import payload names.

    A row created by an earlier import is named by its ``imported_id``; a row
    that predates any import is named by its own id. Matching on the coalesce
    covers both, which is what lets ``replace`` recognise an entity it wrote
    last time and one it merely adopted.
    """
    return func.coalesce(table.c.imported_id, table.c.id)


def _remap(id_map: dict[str, str], yaml_id: str, *, kind: str) -> str:
    live_id = id_map.get(yaml_id)
    if not live_id:
        raise ModelImportValidationError(
            f"Cannot resolve {kind} id {yaml_id!r} — missing from catalog/semantic import",
        )
    return live_id


def _remap_optional(id_map: dict[str, str], yaml_id: str) -> str | None:
    """Resolve an id that a scoped export may legitimately not carry.

    A scoped export is deliberately honest about the parts of a term it does not
    own: ``_export_terms`` emits *every* table representing a term, in scope or
    not, and ``_export_semantic_fks`` every pair touching an in-scope column.
    Those ids point outside the document by design, so requiring them -- as
    :func:`_remap` does -- made any such document abort the whole import.

    Structural references still use :func:`_remap`. The difference is what a
    missing id means: for a foreign key's endpoints it is a corrupt document,
    for these it is the expected shape of a partial export.
    """
    return id_map.get(yaml_id)


def _database_names_for_terms(term_ids: list[str]) -> dict[str, str]:
    """The first database each Term represents a table in, by database id."""
    return {term: names[0] for term, names in _term_database_names(term_ids).items()}


def _term_tables(term_ids: list[str]) -> dict[str, set[str]]:
    """The tables each Term represents."""
    tables: dict[str, set[str]] = {}
    if term_ids:
        for row in store().query_read(
            select(s.table__term.c.term_id, s.table__term.c.table_id).where(
                s.table__term.c.term_id.in_(term_ids)
            )
        ):
            tables.setdefault(row["term_id"], set()).add(row["table_id"])
    return tables


def _term_database_names(term_ids: list[str]) -> dict[str, list[str]]:
    """Every database each Term represents a table in, ordered by database id."""
    if not term_ids:
        return {}
    names: dict[str, list[str]] = {}
    for row in store().query_read(
        select(
            s.table__term.c.term_id,
            s.catalog_database.c.name.label("database_name"),
        )
        .select_from(
            s.table__term.join(
                s.catalog_table, s.catalog_table.c.id == s.table__term.c.table_id
            )
            .join(
                s.catalog_schema, s.catalog_schema.c.id == s.catalog_table.c.schema_id
            )
            .join(
                s.catalog_database,
                s.catalog_database.c.id == s.catalog_schema.c.database_id,
            )
        )
        .where(s.table__term.c.term_id.in_(term_ids))
        .order_by(s.catalog_database.c.id)
    ):
        found = names.setdefault(row["term_id"], [])
        if row["database_name"] not in found:
            found.append(row["database_name"])
    return names


def _database_names_for_columns(column_ids: list[str]) -> dict[str, str]:
    if not column_ids:
        return {}
    names: dict[str, str] = {}
    for row in store().query_read(
        select(
            s.catalog_column.c.id.label("column_id"),
            s.catalog_database.c.name.label("database_name"),
        )
        .select_from(
            s.catalog_column.join(
                s.catalog_table, s.catalog_table.c.id == s.catalog_column.c.table_id
            )
            .join(
                s.catalog_schema, s.catalog_schema.c.id == s.catalog_table.c.schema_id
            )
            .join(
                s.catalog_database,
                s.catalog_database.c.id == s.catalog_schema.c.database_id,
            )
        )
        .where(s.catalog_column.c.id.in_(column_ids))
        .order_by(s.catalog_database.c.id)
    ):
        names.setdefault(row["column_id"], row["database_name"])
    return names


def apply_import_model(
    document: AutoOntologyModelDocument,
    *,
    replace: bool,
    embed_buffer: ImportEmbedBuffer | None = None,
    user_id: str | None = None,
) -> dict[str, Any]:
    """Apply a validated model document.

    *user_id* is the person importing. It is recorded as ``created_by`` and
    ``modified_by`` on the reference matches the import creates or changes;
    ``None`` leaves them blank, as for an import with no caller named.

    Entities are matched by ``imported_id`` (the YAML ``id``) or by a live ``id``
    equal to it, so a second import of the same document creates nothing.
    Catalog rows are created when missing, so an import works against an empty
    store.

    **The whole import is one transaction**, SQL attributes and analyses
    included, so a failure part-way leaves nothing behind rather than a catalog
    with half its semantics on top.
    """
    # Checked before the transaction opens: a document that breaks one of these
    # rules is refused before anything is read or written.
    if document.reference_ontology is not None:
        _validate_reference_ontology(document.reference_ontology)
    _validate_document_matches(document)

    id_map: dict[str, str] = {}
    column_meta: dict[str, ColumnCatalogMeta] = {}
    created: dict[str, int] = {
        "databases": 0,
        "schemas": 0,
        "tables": 0,
        "columns": 0,
        "terms": 0,
        "column_attributes": 0,
        "sql_attributes": 0,
        "custom_analyses": 0,
        "reference_terms": 0,
        "reference_attributes": 0,
        "term_matches": 0,
        "attribute_matches": 0,
    }
    skipped: dict[str, int] = {key: 0 for key in created}
    # ``replace`` only: matched rows that took the document's values, and the
    # certified fields that kept theirs (#525).
    updated: dict[str, int] = {key: 0 for key in created}
    reference_summary: dict[str, Any] | None = None
    conflicts: list[dict[str, Any]] = []
    # Matches naming a reference ontology, term or attribute this store does
    # not hold: skipped, like a table id from outside the document.
    unresolved_matches: list[dict[str, Any]] = []
    # Terms this import renamed: their attributes' denormalised term_name
    # changed with them, so their vectors need rebuilding too.
    renamed_terms: set[str] = set()
    term_names = {term.id: term.name for term in document.semantic_layer.terms}
    schema_cache: dict[str | None, tuple[list[str], dict[str, Any]]] = {}

    with write_transaction():
        if document.reference_ontology is not None:
            reference_summary = _import_reference_ontology(
                document.reference_ontology,
                replace=replace,
                created=created,
                skipped=skipped,
                updated=updated,
                embed_buffer=embed_buffer,
            )
        live_db_ids = _import_catalog(
            document, id_map, created, skipped, embed_buffer, column_meta
        )
        if replace:
            _delete_scoped_semantics_not_in_payload(document, live_db_ids)
        _import_foreign_keys(document, id_map)
        _import_joins(document, id_map)
        _import_terms(
            document,
            id_map,
            created,
            skipped,
            embed_buffer,
            replace=replace,
            updated=updated,
            conflicts=conflicts,
            renamed_terms=renamed_terms,
        )
        _import_column_attributes(
            document,
            id_map,
            created,
            skipped,
            embed_buffer,
            column_meta,
            replace=replace,
            updated=updated,
            conflicts=conflicts,
            renamed_terms=renamed_terms,
        )
        reference_vocabulary_changed = _import_reference_matches(
            document,
            id_map,
            replace=replace,
            user_id=user_id,
            created=created,
            skipped=skipped,
            updated=updated,
            conflicts=conflicts,
            unresolved=unresolved_matches,
        )
        _queue_reference_vocabulary(reference_vocabulary_changed, embed_buffer)
        _import_semantic_fks(document, id_map)
        # Created SqlAttributes embed the name each Term kept, which differs
        # from the document's when a rename was rejected.
        stored_names = {
            row["id"]: row["name"]
            for row in store().query_read(
                select(s.term.c.id, s.term.c.name).where(
                    s.term.c.id.in_(
                        [
                            id_map[term.id]
                            for term in document.semantic_layer.terms
                            if term.id in id_map
                        ]
                    )
                )
            )
        }
        term_names = {
            term.id: stored_names.get(id_map.get(term.id, ""), term.name)
            for term in document.semantic_layer.terms
        }
        _import_sql_attributes(
            document, id_map, created, skipped, embed_buffer, term_names, schema_cache
        )
        _import_custom_analyses(
            document, id_map, created, skipped, embed_buffer, schema_cache
        )
        _mark_term_dependents(renamed_terms, embed_buffer)

    if embed_buffer is not None:
        _queue_replacement_rows(embed_buffer)

    summary: dict[str, Any] = {
        "database_ids": live_db_ids,
        "created": created,
        "skipped": skipped,
        "updated": updated,
        "conflicts": conflicts,
        "replace": replace,
        "terms": len(document.semantic_layer.terms),
        "column_attributes": sum(
            len(term.columns_attributes) for term in document.semantic_layer.terms
        ),
        "semantic_fks": len(document.semantic_layer.semantic_fks),
        "sql_attributes": sum(
            len(getattr(document.semantic_layer.sql_attributes, key))
            for key in _YAML_SOURCE_KEYS
        ),
        "custom_analyses": len(document.semantic_layer.custom_analyses),
        "reference_ontology": reference_summary,
        "unresolved_matches": unresolved_matches,
    }
    if embed_buffer is not None:
        summary["pending_embed"] = {
            "data_rows": len(embed_buffer.data_rows),
            "semantic_rows": len(embed_buffer.semantic_rows),
            "reference_rows": len(embed_buffer.reference_rows),
        }
    return summary


# ---------------------------------------------------------------------------
# Reference ontologies
# ---------------------------------------------------------------------------


def _validate_reference_ontology(ontology: ModelReferenceOntology) -> None:
    """Refuse a reference ontology that could not be stored as written.

    Every problem is collected and reported together, so whoever fixes the
    document sees all of them at once. Ids are one namespace across terms and
    attributes, so an id alone always names one thing in the ontology.
    """
    problems: list[str] = []
    if not ontology.name.strip():
        problems.append("the reference ontology has no name")

    ids: list[str] = []
    term_names: list[str] = []
    for position, term in enumerate(ontology.terms, start=1):
        if term.id.strip():
            ids.append(term.id)
        else:
            problems.append(f"reference term #{position} ({term.name!r}) has no id")
        if term.name.strip():
            term_names.append(term.name)
        else:
            problems.append(f"reference term {term.id!r} has no name")

        attribute_names: list[str] = []
        for attribute_position, attribute in enumerate(term.attributes, start=1):
            if attribute.id.strip():
                ids.append(attribute.id)
            else:
                problems.append(
                    f"reference attribute #{attribute_position} "
                    f"({attribute.name!r}) of term {term.id!r} has no id"
                )
            if attribute.name.strip():
                attribute_names.append(attribute.name)
            else:
                problems.append(
                    f"reference attribute {attribute.id!r} of term {term.id!r} "
                    "has no name"
                )
        problems.extend(
            f"reference term {term.id!r} has more than one attribute named {name!r}"
            for name, count in Counter(attribute_names).items()
            if count > 1
        )

    problems.extend(
        f"id {identifier!r} is used by more than one reference term or attribute"
        for identifier, count in Counter(ids).items()
        if count > 1
    )
    problems.extend(
        f"more than one reference term is named {name!r}"
        for name, count in Counter(term_names).items()
        if count > 1
    )
    _raise_reference_problems(ontology, problems)


def _raise_reference_problems(
    ontology: ModelReferenceOntology, problems: list[str]
) -> None:
    if not problems:
        return
    subject = (
        f"reference ontology {ontology.name!r}"
        if ontology.name.strip()
        else "the reference ontology"
    )
    raise ModelImportValidationError(f"Cannot import {subject}: {'; '.join(problems)}")


def _check_added_reference_rows(
    ontology: ModelReferenceOntology,
    stored_terms: dict[str, dict[str, Any]],
    stored_attributes: dict[str, dict[str, Any]],
) -> None:
    """Refuse an adding import whose new rows clash with the ones it keeps.

    Without replace every stored term and attribute stays as it is, under its
    stored name and id, so a new one cannot take that name (in the ontology for
    a term, in the term for an attribute) or that id. Checked here rather than
    left to the unique constraints, which would fail the import with a database
    error instead of saying what clashed.
    """
    problems: list[str] = []
    stored_term_names = {row["name"]: key for key, row in stored_terms.items()}
    problems.extend(
        f"reference term {stored_term_names[term.name]!r}, which this import "
        f"keeps, is already named {term.name!r}"
        for term in ontology.terms
        if term.id not in stored_terms and term.name in stored_term_names
    )

    stored_ids = set(stored_terms) | set(stored_attributes)
    problems.extend(
        f"id {term.id!r} already belongs to a reference attribute this import keeps"
        for term in ontology.terms
        if term.id in stored_attributes
    )
    problems.extend(
        f"id {attribute.id!r} already belongs to a reference term this import keeps"
        for term in ontology.terms
        for attribute in term.attributes
        if attribute.id in stored_terms
    )

    names_by_term_row: dict[str, dict[str, str]] = {}
    for key, row in stored_attributes.items():
        names_by_term_row.setdefault(row["reference_term_id"], {})[row["name"]] = key
    for term in ontology.terms:
        stored_term = stored_terms.get(term.id)
        if stored_term is None:
            continue
        kept_names = names_by_term_row.get(stored_term["id"], {})
        problems.extend(
            f"reference term {term.id!r} keeps attribute "
            f"{kept_names[attribute.name]!r}, which is already named "
            f"{attribute.name!r}"
            for attribute in term.attributes
            if attribute.id not in stored_ids and attribute.name in kept_names
        )
    _raise_reference_problems(ontology, problems)


def _temporary_name(table) -> Any:
    """A name no real row holds, to step a row out of the way of a rename.

    Names are unique within an ontology (or a term), and Postgres checks that
    row by row. Two terms swapping names would fail on the first update, so
    every row about to be renamed first takes a name made from its own id.
    """
    return literal("renaming ") + table.c.id


def _upsert_reference_ontology(
    ontology: ModelReferenceOntology, *, replace: bool
) -> tuple[str, bool, bool]:
    """The ontology's row id, found by name, whether it was created, and whether
    its version or description changed.

    An existing ontology takes the document's version and description only
    under *replace*.
    """
    table = s.reference_ontology
    values = {"version": ontology.version, "description": ontology.description}
    rows = store().query_read(
        select(table.c.id, table.c.version, table.c.description).where(
            table.c.name == ontology.name
        )
    )
    if not rows:
        rows = store().query_write(
            insert(table).values(name=ontology.name, **values).returning(table.c.id)
        )
        return rows[0]["id"], True, False
    row = rows[0]
    changed = replace and (
        (row["version"] or "") != ontology.version
        or (row["description"] or "") != ontology.description
    )
    if changed:
        store().query_write(
            update(table).where(table.c.id == row["id"]).values(**values)
        )
    return row["id"], False, changed


def _queue_reference_vector(
    embed_buffer: ImportEmbedBuffer | None,
    ontology_id: str,
    term_id: str,
    term: ModelReferenceTerm,
) -> None:
    if embed_buffer is not None:
        embed_buffer.reference_ontology_ids.add(ontology_id)
        embed_buffer.reference_rows.append(
            build_reference_term_row(
                term_id=term_id,
                ontology_id=ontology_id,
                name=term.name,
                description=term.description,
                synonyms=term.synonyms,
            )
        )


def _import_reference_ontology(
    ontology: ModelReferenceOntology,
    *,
    replace: bool,
    created: dict[str, int],
    skipped: dict[str, int],
    updated: dict[str, int],
    embed_buffer: ImportEmbedBuffer | None = None,
) -> dict[str, Any]:
    """Create or update one reference ontology from the document.

    The ontology is found by name, and its terms and attributes by the ids the
    document gives them, so importing the same document twice changes nothing.

    Under ``replace`` the document is the new version: the ontology takes its
    version and description, a term or attribute with a known id takes the
    document's values, one with a new id is created, and one the document no
    longer holds is removed, its matches with it. The certified matches removed
    that way are listed in the result, so a person's decision is never dropped
    silently. An attribute is found by its id across the whole ontology, so one
    that moves to another term between versions keeps its row.

    Without ``replace`` the import only adds. An import without replace needs
    no edit permission, so it must not be a way to rewrite an ontology: the
    version, the description and every stored term and attribute stay as they
    are, counted as skipped, and only new ids are created.

    Either way, the ontology's revision goes up when anything in it changed,
    so the match step checks its terms again. The one exception is an
    attribute's ``required``: it is updated, but a change to it alone leaves
    the revision where it was, since it does not change what anything means. With an *embed_buffer*, the terms
    created or whose text changed are queued for embedding, and the removed
    ones for deletion from the vector store.
    """
    ontology_id, ontology_created, details_changed = _upsert_reference_ontology(
        ontology, replace=replace
    )
    terms_table, attributes_table = s.reference_term, s.reference_attribute

    stored_terms = {
        row["imported_id"]: row
        for row in store().query_read(
            select(
                terms_table.c.id,
                terms_table.c.imported_id,
                terms_table.c.name,
                terms_table.c.description,
                terms_table.c.synonyms,
            ).where(terms_table.c.reference_ontology_id == ontology_id)
        )
    }
    stored_attributes = {
        row["imported_id"]: row
        for row in store().query_read(
            select(
                attributes_table.c.id,
                attributes_table.c.imported_id,
                attributes_table.c.reference_term_id,
                attributes_table.c.name,
                attributes_table.c.description,
                attributes_table.c.datatype,
                attributes_table.c.required,
            )
            .select_from(
                attributes_table.join(
                    terms_table,
                    terms_table.c.id == attributes_table.c.reference_term_id,
                )
            )
            .where(terms_table.c.reference_ontology_id == ontology_id)
        )
    }

    if replace:
        removed, removed_matches, changed = _replace_reference_rows(
            ontology,
            ontology_id,
            stored_terms,
            stored_attributes,
            created=created,
            skipped=skipped,
            updated=updated,
            embed_buffer=embed_buffer,
        )
    else:
        changed = _add_reference_rows(
            ontology,
            ontology_id,
            stored_terms,
            stored_attributes,
            created=created,
            skipped=skipped,
            embed_buffer=embed_buffer,
        )
        removed = {"reference_terms": 0, "reference_attributes": 0}
        removed_matches = []

    if ontology_created or details_changed or changed:
        store().query_write(
            update(s.reference_ontology)
            .where(s.reference_ontology.c.id == ontology_id)
            .values(revision=s.reference_ontology.c.revision + 1)
        )

    return {
        "name": ontology.name,
        "version": ontology.version,
        "created": ontology_created,
        "removed": removed,
        "removed_certified_matches": removed_matches,
    }


def _add_reference_rows(
    ontology: ModelReferenceOntology,
    ontology_id: str,
    stored_terms: dict[str, dict[str, Any]],
    stored_attributes: dict[str, dict[str, Any]],
    *,
    created: dict[str, int],
    skipped: dict[str, int],
    embed_buffer: ImportEmbedBuffer | None,
) -> bool:
    """Create the terms and attributes with new ids; leave every stored one be.

    A new attribute of a stored term is added to that term. Returns whether
    anything was created.
    """
    _check_added_reference_rows(ontology, stored_terms, stored_attributes)
    terms_table, attributes_table = s.reference_term, s.reference_attribute

    term_row_ids = {key: row["id"] for key, row in stored_terms.items()}
    new_terms = [term for term in ontology.terms if term.id not in stored_terms]
    skipped["reference_terms"] += len(ontology.terms) - len(new_terms)
    if new_terms:
        for row in store().query_write(
            insert(terms_table)
            .values(
                [
                    {
                        "reference_ontology_id": ontology_id,
                        "imported_id": term.id,
                        "name": term.name,
                        "description": term.description,
                        "synonyms": term.synonyms,
                    }
                    for term in new_terms
                ]
            )
            .returning(terms_table.c.id, terms_table.c.imported_id)
        ):
            term_row_ids[row["imported_id"]] = row["id"]
        created["reference_terms"] += len(new_terms)
        for term in new_terms:
            _queue_reference_vector(
                embed_buffer, ontology_id, term_row_ids[term.id], term
            )

    new_attributes = [
        {
            "reference_term_id": term_row_ids[term.id],
            "imported_id": attribute.id,
            "name": attribute.name,
            "description": attribute.description,
            "datatype": attribute.datatype,
            "required": attribute.required,
        }
        for term in ontology.terms
        for attribute in term.attributes
        if attribute.id not in stored_attributes
    ]
    skipped["reference_attributes"] += sum(
        len(term.attributes) for term in ontology.terms
    ) - len(new_attributes)
    if new_attributes:
        store().query_write(insert(attributes_table).values(new_attributes))
        created["reference_attributes"] += len(new_attributes)
    return bool(new_terms or new_attributes)


def _restated_certified_matches(
    ontology: ModelReferenceOntology,
    stored_terms: dict[str, dict[str, Any]],
    stored_attributes: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """The certified matches whose discovered side reads differently after this version.

    A discovered term certified to a reference term is embedded with that
    term's name and synonyms, and a discovered attribute with its reference
    attribute's name and that attribute's term's name. So a reference term
    renamed restates the matches to it and to its attributes; one with new
    synonyms only the matches to it; a reference attribute renamed, or moved to
    another term, the matches to it. A new description restates nothing.
    """
    renamed_terms: list[str] = []
    new_synonyms: list[str] = []
    for term in ontology.terms:
        stored = stored_terms.get(term.id)
        if stored is None:
            continue
        if stored["name"] != term.name:
            renamed_terms.append(stored["id"])
        elif list(stored["synonyms"] or []) != term.synonyms:
            new_synonyms.append(stored["id"])
    restated_attributes = [
        stored["id"]
        for term in ontology.terms
        for attribute in term.attributes
        if (stored := stored_attributes.get(attribute.id)) is not None
        and (
            stored["name"] != attribute.name
            or term.id not in stored_terms
            or stored["reference_term_id"] != stored_terms[term.id]["id"]
        )
    ]
    return [
        *fetch_certified_matches_to(renamed_terms, restated_attributes),
        *(
            row
            for row in fetch_certified_matches_to(new_synonyms, [])
            if row["kind"] == "term"
        ),
    ]


def _replace_reference_rows(
    ontology: ModelReferenceOntology,
    ontology_id: str,
    stored_terms: dict[str, dict[str, Any]],
    stored_attributes: dict[str, dict[str, Any]],
    *,
    created: dict[str, int],
    skipped: dict[str, int],
    updated: dict[str, int],
    embed_buffer: ImportEmbedBuffer | None,
) -> tuple[dict[str, int], list[dict[str, Any]], bool]:
    """Make the stored terms and attributes exactly the document's.

    Returns what was removed, the certified matches removed with it, and
    whether anything changed.
    """
    terms_table, attributes_table = s.reference_term, s.reference_attribute
    document_term_ids = {term.id for term in ontology.terms}
    document_attribute_ids = {
        attribute.id for term in ontology.terms for attribute in term.attributes
    }
    gone_terms = [
        row for key, row in stored_terms.items() if key not in document_term_ids
    ]
    gone_attributes = [
        row
        for key, row in stored_attributes.items()
        if key not in document_attribute_ids
    ]
    # Read before anything is deleted: the cascade takes the matches with it.
    removed_matches = fetch_certified_matches_to(
        [row["id"] for row in gone_terms], [row["id"] for row in gone_attributes]
    )
    if embed_buffer is not None:
        embed_buffer.replaced_semantic_ids.update(
            row["discovered_id"]
            for row in [
                *removed_matches,
                *_restated_certified_matches(ontology, stored_terms, stored_attributes),
            ]
        )

    removed = {"reference_terms": 0, "reference_attributes": 0}
    if gone_attributes:
        removed["reference_attributes"] = len(
            store().query_write(
                attributes_table.delete()
                .where(
                    attributes_table.c.id.in_([row["id"] for row in gone_attributes])
                )
                .returning(attributes_table.c.id)
            )
        )

    # Terms. A term leaving is deleted only after the attributes have moved,
    # since deleting it takes its attributes with it; until then it steps out
    # of the way of any term taking its name.
    changed_terms = {
        term.id: stored_terms[term.id]["id"]
        for term in ontology.terms
        if term.id in stored_terms
        and (
            stored_terms[term.id]["name"] != term.name
            or (stored_terms[term.id]["description"] or "") != term.description
            or list(stored_terms[term.id]["synonyms"] or []) != term.synonyms
        )
    }
    stepping_aside = [
        stored_terms[term.id]["id"]
        for term in ontology.terms
        if term.id in changed_terms and stored_terms[term.id]["name"] != term.name
    ]
    stepping_aside.extend(row["id"] for row in gone_terms)
    if stepping_aside:
        store().query_write(
            update(terms_table)
            .where(terms_table.c.id.in_(stepping_aside))
            .values(name=_temporary_name(terms_table))
        )

    term_row_ids: dict[str, str] = {}
    new_terms: list[dict[str, Any]] = []
    for term in ontology.terms:
        values = {
            "name": term.name,
            "description": term.description,
            "synonyms": term.synonyms,
        }
        if term.id not in stored_terms:
            new_terms.append(
                {
                    **values,
                    "reference_ontology_id": ontology_id,
                    "imported_id": term.id,
                }
            )
            continue
        term_row_ids[term.id] = stored_terms[term.id]["id"]
        if term.id in changed_terms:
            store().query_write(
                update(terms_table)
                .where(terms_table.c.id == changed_terms[term.id])
                .values(**values)
            )
            updated["reference_terms"] += 1
            _queue_reference_vector(
                embed_buffer, ontology_id, changed_terms[term.id], term
            )
        else:
            skipped["reference_terms"] += 1
    if new_terms:
        for row in store().query_write(
            insert(terms_table)
            .values(new_terms)
            .returning(terms_table.c.id, terms_table.c.imported_id)
        ):
            term_row_ids[row["imported_id"]] = row["id"]
        created["reference_terms"] += len(new_terms)
        for term in ontology.terms:
            if term.id not in stored_terms:
                _queue_reference_vector(
                    embed_buffer, ontology_id, term_row_ids[term.id], term
                )

    # Attributes, the same way. An attribute that moves term also steps aside
    # first, since its name may be taken in the term it is leaving or joining.
    # An attribute whose only change is `required` is updated too, but that
    # says nothing about what it means, so on its own it does not move the
    # ontology's revision and no term is checked again.
    changed_attributes: dict[str, dict[str, Any]] = {}
    required_only: set[str] = set()
    new_attributes: list[dict[str, Any]] = []
    for term in ontology.terms:
        for attribute in term.attributes:
            values = {
                "reference_term_id": term_row_ids[term.id],
                "name": attribute.name,
                "description": attribute.description,
                "datatype": attribute.datatype,
                "required": attribute.required,
            }
            stored = stored_attributes.get(attribute.id)
            if stored is None:
                new_attributes.append({**values, "imported_id": attribute.id})
            elif (
                stored["reference_term_id"] != values["reference_term_id"]
                or stored["name"] != attribute.name
                or (stored["description"] or "") != attribute.description
                or (stored["datatype"] or "") != attribute.datatype
            ):
                changed_attributes[stored["id"]] = values
            elif stored["required"] != attribute.required:
                changed_attributes[stored["id"]] = values
                required_only.add(stored["id"])
            else:
                skipped["reference_attributes"] += 1
    stored_by_row = {row["id"]: row for row in stored_attributes.values()}
    moving = [
        row_id
        for row_id, values in changed_attributes.items()
        if stored_by_row[row_id]["name"] != values["name"]
        or stored_by_row[row_id]["reference_term_id"] != values["reference_term_id"]
    ]
    if moving:
        store().query_write(
            update(attributes_table)
            .where(attributes_table.c.id.in_(moving))
            .values(name=_temporary_name(attributes_table))
        )
    for row_id, values in changed_attributes.items():
        store().query_write(
            update(attributes_table)
            .where(attributes_table.c.id == row_id)
            .values(**values)
        )
    updated["reference_attributes"] += len(changed_attributes)
    if new_attributes:
        store().query_write(insert(attributes_table).values(new_attributes))
        created["reference_attributes"] += len(new_attributes)

    if gone_terms:
        removed["reference_terms"] = len(
            store().query_write(
                terms_table.delete()
                .where(terms_table.c.id.in_([row["id"] for row in gone_terms]))
                .returning(terms_table.c.id)
            )
        )
        if embed_buffer is not None:
            embed_buffer.removed_reference_ids.update(row["id"] for row in gone_terms)
            embed_buffer.reference_ontology_ids.add(ontology_id)

    changed = bool(
        removed["reference_terms"]
        or removed["reference_attributes"]
        or changed_terms
        or new_terms
        or changed_attributes.keys() - required_only
        or new_attributes
    )
    return removed, removed_matches, changed


# ---------------------------------------------------------------------------
# Matches to reference ontologies
# ---------------------------------------------------------------------------
#
# A term or attribute in the document lists its matches by reference ontology
# name and the id the ontology's document gave the reference term or
# attribute. They are resolved to this store's rows here, so a document from
# another store finds the same reference terms under different row ids.

_SUGGESTED = s.MatchStatus.SUGGESTED.value
_LIVE_STATUSES = (s.MatchStatus.SUGGESTED.value, s.MatchStatus.CERTIFIED.value)


@dataclass(frozen=True)
class _MatchKind:
    """What differs between term matches and attribute matches."""

    #: The entity name the import's conflicts and reports use.
    entity: str
    #: The key of the summary's created / updated / skipped counts.
    count_key: str
    link: Any
    owner_column: str
    reference_column: str
    #: The reference table, and what to call a row of it in a report.
    reference: Any
    reference_name: str


_TERM_MATCHES = _MatchKind(
    entity="term",
    count_key="term_matches",
    link=s.term__reference_term,
    owner_column="term_id",
    reference_column="reference_term_id",
    reference=s.reference_term,
    reference_name="reference term",
)
_ATTRIBUTE_MATCHES = _MatchKind(
    entity="column_attribute",
    count_key="attribute_matches",
    link=s.column_attribute__reference_attribute,
    owner_column="attribute_id",
    reference_column="reference_attribute_id",
    reference=s.reference_attribute,
    reference_name="reference attribute",
)


def _with_reference_ontology(kind: _MatchKind) -> tuple[Any, Any]:
    """The match table joined to its reference rows, and their ontology id column.

    A reference attribute reaches its ontology through its reference term.
    """
    link, reference = kind.link, kind.reference
    joined = link.join(reference, reference.c.id == link.c[kind.reference_column])
    if reference is s.reference_term:
        return joined, reference.c.reference_ontology_id
    return (
        joined.join(
            s.reference_term,
            s.reference_term.c.id == reference.c.reference_term_id,
        ),
        s.reference_term.c.reference_ontology_id,
    )


def _document_matches(
    document: AutoOntologyModelDocument,
) -> list[tuple[_MatchKind, dict[str, tuple[str, list[ModelReferenceMatch]]]]]:
    """Each kind with its owners: document id -> (name, matches).

    An attribute linked to several columns is written once per column, each
    copy with the same matches, so a match listed twice is read once.
    """
    terms: dict[str, tuple[str, list[ModelReferenceMatch]]] = {}
    attributes: dict[str, tuple[str, list[ModelReferenceMatch]]] = {}
    for term in document.semantic_layer.terms:
        owners = [(terms, term.id, term.name, term.matches)]
        owners.extend(
            (attributes, attribute.id, attribute.name, attribute.matches)
            for attribute in term.columns_attributes
        )
        for found, owner_id, name, matches in owners:
            _, listed = found.setdefault(owner_id, (name, []))
            listed.extend(match for match in matches if match not in listed)
    return [(_TERM_MATCHES, terms), (_ATTRIBUTE_MATCHES, attributes)]


def _validate_document_matches(document: AutoOntologyModelDocument) -> None:
    """Refuse a document whose matches could not all hold at once.

    A term or attribute holds at most one suggested-or-certified match per
    reference ontology, and one status per reference term or attribute. A
    document that breaks either is refused before anything is written, with
    every problem listed.
    """
    problems: list[str] = []
    for kind, owners in _document_matches(document):
        for owner_id, (name, matches) in owners.items():
            subject = f"{kind.entity.replace('_', ' ')} {owner_id!r} ({name!r})"
            statuses: dict[tuple[str, str], set[str]] = {}
            live: dict[str, set[str]] = {}
            for match in matches:
                statuses.setdefault((match.ontology, match.id), set()).add(match.status)
                if match.status in _LIVE_STATUSES:
                    live.setdefault(match.ontology, set()).add(match.id)
            problems.extend(
                f"{subject} lists {reference_id!r} of reference ontology "
                f"{ontology!r} as {' and '.join(sorted(found))}"
                for (ontology, reference_id), found in statuses.items()
                if len(found) > 1
            )
            problems.extend(
                f"{subject} has more than one suggested or certified match in "
                f"reference ontology {ontology!r}: {', '.join(sorted(ids))}"
                for ontology, ids in live.items()
                if len(ids) > 1
            )
    if problems:
        raise ModelImportValidationError(
            f"Cannot import the reference matches: {'; '.join(problems)}"
        )


def _resolve_match_references(
    kind: _MatchKind, ontology_ids: dict[str, str], wanted: set[tuple[str, str]]
) -> dict[tuple[str, str], tuple[str, str]]:
    """(ontology name, document id) -> (row id, ontology row id), for those stored."""
    if not wanted or not ontology_ids:
        return {}
    reference = kind.reference
    if reference is s.reference_term:
        source = reference
        ontology_column = reference.c.reference_ontology_id
    else:
        source = reference.join(
            s.reference_term,
            s.reference_term.c.id == reference.c.reference_term_id,
        )
        ontology_column = s.reference_term.c.reference_ontology_id
    names_by_id = {row_id: name for name, row_id in ontology_ids.items()}
    resolved: dict[tuple[str, str], tuple[str, str]] = {}
    for row in store().query_read(
        select(
            reference.c.id,
            reference.c.imported_id,
            ontology_column.label("ontology_id"),
        )
        .select_from(source)
        .where(
            ontology_column.in_(sorted(names_by_id)),
            reference.c.imported_id.in_(sorted({key for _, key in wanted})),
        )
    ):
        key = (names_by_id[row["ontology_id"]], row["imported_id"])
        if key in wanted:
            resolved[key] = (row["id"], row["ontology_id"])
    return resolved


def _stored_matches(
    kind: _MatchKind, owner_ids: list[str]
) -> dict[str, dict[str, dict[str, Any]]]:
    """Owner row id -> reference row id -> the stored match.

    Each match carries its status and its ontology (row id and name) and the
    reference side's document id, which is how a conflict names it.
    """
    if not owner_ids:
        return {}
    link, reference = kind.link, kind.reference
    joined, ontology_column = _with_reference_ontology(kind)
    stored: dict[str, dict[str, dict[str, Any]]] = {}
    for row in store().query_read(
        select(
            link.c[kind.owner_column].label("owner_id"),
            link.c[kind.reference_column].label("reference_id"),
            link.c.status,
            ontology_column.label("ontology_id"),
            s.reference_ontology.c.name.label("ontology"),
            reference.c.imported_id,
        )
        .select_from(
            joined.join(
                s.reference_ontology, s.reference_ontology.c.id == ontology_column
            )
        )
        .where(link.c[kind.owner_column].in_(sorted(set(owner_ids))))
    ):
        stored.setdefault(row["owner_id"], {})[row["reference_id"]] = dict(row)
    return stored


def _match_view(ontology: str, reference_id: str, status: str) -> dict[str, str]:
    return {"ontology": ontology, "id": reference_id, "status": status}


def _import_reference_matches(
    document: AutoOntologyModelDocument,
    id_map: dict[str, str],
    *,
    replace: bool,
    created: dict[str, int],
    skipped: dict[str, int],
    updated: dict[str, int],
    conflicts: list[dict[str, Any]],
    unresolved: list[dict[str, Any]],
    user_id: str | None = None,
) -> set[str]:
    """Store the matches the document's terms and attributes list.

    Each match created or changed records *user_id* as the one who did it.

    A match naming an ontology, or a reference term or attribute, that this
    store does not hold is skipped and listed in *unresolved*. Otherwise:

    * A pair with no stored match is created with the document's status.
    * A stored pair keeps its status without *replace*. With it, a stored
      suggestion takes the document's status, while a certified or rejected
      match is a person's decision: it keeps its status and the disagreement
      goes into *conflicts*.
    * A term or attribute holds one suggested-or-certified match per ontology.
      A document's live match that would be a second one replaces a stored
      suggestion under *replace*; a stored certified match, or any stored live
      match without *replace*, is kept and the document's is reported.
    * Under *replace*, a stored suggestion the document does not list is
      removed from each term and attribute the document carries. Certified and
      rejected matches stay.

    Whenever a suggestion is removed, the term it belonged to (an attribute's
    term, for an attribute's) is made due a check against that ontology again.
    Otherwise a document with no matches at all -- any export from before
    matches existed, any Ossie import -- would remove every suggestion while
    the terms stayed recorded as checked, and none would ever be suggested
    again.

    Returns the ids of the terms and attributes whose certified matches
    changed: a certified match was made, or a suggestion certified. Their
    embedded text names their certified reference terms, so they must be
    embedded again.

    Runs after the reference ontology section, so matches to an ontology the
    same document carries resolve.
    """
    kinds = _document_matches(document)
    names = sorted(
        {
            match.ontology
            for _, owners in kinds
            for _, matches in owners.values()
            for match in matches
        }
    )
    ontology_ids = (
        {
            row["name"]: row["id"]
            for row in store().query_read(
                select(s.reference_ontology.c.id, s.reference_ontology.c.name).where(
                    s.reference_ontology.c.name.in_(names)
                )
            )
        }
        if names
        else {}
    )

    forgotten: set[tuple[str, str, str]] = set()
    vocabulary_changed: set[str] = set()
    for kind, owners in kinds:
        if not replace and not any(matches for _, matches in owners.values()):
            continue
        live_ids = {
            owner_id: id_map[owner_id] for owner_id in owners if owner_id in id_map
        }
        resolved = _resolve_match_references(
            kind,
            ontology_ids,
            {
                (match.ontology, match.id)
                for _, matches in owners.values()
                for match in matches
            },
        )
        stored = _stored_matches(kind, list(live_ids.values()))
        for owner_id, (name, matches) in owners.items():
            live_id = live_ids.get(owner_id)
            if live_id is None:
                continue
            _apply_owner_matches(
                kind,
                live_id,
                owner_id,
                name,
                matches,
                resolved,
                ontology_ids,
                stored.get(live_id, {}),
                replace=replace,
                created=created,
                skipped=skipped,
                updated=updated,
                conflicts=conflicts,
                unresolved=unresolved,
                forgotten=forgotten,
                vocabulary_changed=vocabulary_changed,
                user_id=user_id,
            )
    _forget_reference_checks(forgotten)
    return vocabulary_changed


def _forget_reference_checks(forgotten: set[tuple[str, str, str]]) -> None:
    """Make terms due a check again against the ontologies they lost suggestions in.

    *forgotten* holds (entity, live id, ontology id) for each removed
    suggestion; an attribute's suggestion makes its term due, since attributes
    are checked as part of their term.
    """
    check = s.term__reference_ontology
    for entity, live_id, ontology_id in sorted(forgotten):
        term = (
            check.c.term_id == live_id
            if entity == _TERM_MATCHES.entity
            else check.c.term_id.in_(
                select(s.column_attribute__term.c.term_id).where(
                    s.column_attribute__term.c.attribute_id == live_id
                )
            )
        )
        store().query_write(
            check.delete().where(check.c.reference_ontology_id == ontology_id, term)
        )


def _queue_reference_vocabulary(
    ids: set[str], embed_buffer: ImportEmbedBuffer | None
) -> None:
    """Queue terms and attributes whose certified matches changed for embedding.

    They are rebuilt from the committed store after the import, as a changed
    term is. A row this import already queued for one of them was built
    before its matches were stored, so it is dropped and built again.
    """
    if embed_buffer is None or not ids:
        return
    embed_buffer.semantic_rows[:] = [
        row
        for row in embed_buffer.semantic_rows
        if (row.get("metadata") or {}).get("id") not in ids
    ]
    embed_buffer.replaced_semantic_ids.update(ids)


def _apply_owner_matches(
    kind: _MatchKind,
    live_id: str,
    owner_id: str,
    name: str,
    matches: list[ModelReferenceMatch],
    resolved: dict[tuple[str, str], tuple[str, str]],
    ontology_ids: dict[str, str],
    state: dict[str, dict[str, Any]],
    *,
    replace: bool,
    created: dict[str, int],
    skipped: dict[str, int],
    updated: dict[str, int],
    conflicts: list[dict[str, Any]],
    unresolved: list[dict[str, Any]],
    forgotten: set[tuple[str, str, str]],
    vocabulary_changed: set[str],
    user_id: str | None = None,
) -> None:
    """Apply one term's or attribute's matches, as :func:`_import_reference_matches`.

    *state* is its stored matches by reference row id, kept in step with every
    write, so each match is weighed against what the earlier ones left. Each
    suggestion removed is added to *forgotten*, and *live_id* to
    *vocabulary_changed* when a certified match is written.
    """
    link, owner_column, reference_column = (
        kind.link,
        kind.link.c[kind.owner_column],
        kind.link.c[kind.reference_column],
    )
    count = kind.count_key

    def _remove(reference_id: str) -> None:
        store().query_write(
            link.delete().where(
                owner_column == live_id, reference_column == reference_id
            )
        )
        removed = state.pop(reference_id)
        if removed["status"] == _SUGGESTED:
            forgotten.add((kind.entity, live_id, removed["ontology_id"]))
        else:
            vocabulary_changed.add(live_id)

    def _report(kept: dict[str, Any], match: ModelReferenceMatch) -> None:
        _conflict(
            conflicts,
            kind.entity,
            live_id,
            owner_id,
            "reference_match",
            _match_view(kept["ontology"], kept["imported_id"], kept["status"]),
            _match_view(match.ontology, match.id, match.status),
            kept["status"],
        )

    listed: set[str] = set()
    for match in matches:
        found = resolved.get((match.ontology, match.id))
        if found is None:
            unresolved.append(
                {
                    "entity": kind.entity,
                    "id": live_id,
                    "yaml_id": owner_id,
                    "name": name,
                    "ontology": match.ontology,
                    "reference_id": match.id,
                    "status": match.status,
                    "reason": (
                        f"no {kind.reference_name} with this id in the ontology"
                        if match.ontology in ontology_ids
                        else "no reference ontology with this name"
                    ),
                }
            )
            skipped[count] += 1
            continue
        reference_id, ontology_id = found
        listed.add(reference_id)
        current = state.get(reference_id)

        if current is not None and (current["status"] == match.status or not replace):
            skipped[count] += 1
            continue
        if current is not None and current["status"] != _SUGGESTED:
            _report(current, match)
            skipped[count] += 1
            continue

        if match.status in _LIVE_STATUSES:
            others = [
                other
                for other_id, other in state.items()
                if other_id != reference_id
                and other["ontology_id"] == ontology_id
                and other["status"] in _LIVE_STATUSES
            ]
            keeping = [
                other
                for other in others
                if not replace or other["status"] != _SUGGESTED
            ]
            if keeping:
                _report(keeping[0], match)
                skipped[count] += 1
                continue
            for other in others:
                _remove(other["reference_id"])

        if current is None:
            store().query_write(
                insert(link).values(
                    {
                        kind.owner_column: live_id,
                        kind.reference_column: reference_id,
                        "status": match.status,
                        "created_by": user_id,
                        "modified_by": user_id,
                    }
                )
            )
            created[count] += 1
        else:
            store().query_write(
                update(link)
                .where(owner_column == live_id, reference_column == reference_id)
                .values(status=match.status, modified=func.now(), modified_by=user_id)
            )
            updated[count] += 1
        if match.status == s.MatchStatus.CERTIFIED.value:
            vocabulary_changed.add(live_id)
        state[reference_id] = {
            "reference_id": reference_id,
            "status": match.status,
            "ontology_id": ontology_id,
            "ontology": match.ontology,
            "imported_id": match.id,
        }

    if replace:
        for reference_id in [
            other_id
            for other_id, other in state.items()
            if other["status"] == _SUGGESTED and other_id not in listed
        ]:
            _remove(reference_id)


def _import_catalog(
    document: AutoOntologyModelDocument,
    id_map: dict[str, str],
    created: dict[str, int],
    skipped: dict[str, int],
    embed_buffer: ImportEmbedBuffer | None,
    column_meta: dict[str, ColumnCatalogMeta],
) -> list[str]:
    """Import databases, schemas, tables and columns, a level at a time.

    Containment is a parent foreign key, so each level is created *with* its
    parent rather than created and then wired up.
    """
    databases = document.data_layer.databases

    db_names = {
        db.id: (
            db.schemas[0].database_name or db.schemas[0].name or ""
            if db.schemas
            else ""
        )
        for db in databases
    }
    db_results = _resolve_entities_batch(
        s.catalog_database,
        [(db.id, {"name": db_names[db.id] or db.id}) for db in databases],
    )
    live_db_ids: list[str] = []
    for db in databases:
        live_db_id, was_created = db_results[db.id]
        id_map[db.id] = live_db_id
        live_db_ids.append(live_db_id)
        (created if was_created else skipped)["databases"] += 1

    schema_db_names: dict[str, str] = {}
    schema_items: list[tuple[str, dict[str, Any]]] = []
    for db in databases:
        for schema in db.schemas:
            schema_db_names[schema.id] = schema.database_name or db_names[db.id]
            schema_items.append(
                (schema.id, {"name": schema.name, "database_id": id_map[db.id]})
            )
    schema_results = _resolve_entities_batch(s.catalog_schema, schema_items)
    for schema_id, (live_id, was_created) in schema_results.items():
        id_map[schema_id] = live_id
        (created if was_created else skipped)["schemas"] += 1

    table_items: list[tuple[str, dict[str, Any]]] = []
    for db in databases:
        for schema in db.schemas:
            for table in schema.tables:
                table_items.append(
                    (
                        table.id,
                        {
                            "name": table.name,
                            "description": table.description,
                            "pk": table.pk,
                            "table_type": table.type,
                            "schema_id": id_map[schema.id],
                        },
                    )
                )
    table_results = _resolve_entities_batch(s.catalog_table, table_items)
    for table_id, (live_id, was_created) in table_results.items():
        id_map[table_id] = live_id
        (created if was_created else skipped)["tables"] += 1

    column_items: list[tuple[str, dict[str, Any]]] = []
    for db in databases:
        for schema in db.schemas:
            schema_db_name = schema_db_names.get(schema.id, "")
            for table in schema.tables:
                for ordinal, column in enumerate(table.columns, start=1):
                    column_meta[column.id] = ColumnCatalogMeta(
                        name=column.name,
                        description=column.description,
                        data_type=column.type,
                        sample_values=column.sample_values,
                        is_unique=column.is_unique,
                        table_yaml_id=table.id,
                        table_name=table.name,
                        schema_name=schema.name,
                        database_name=schema_db_name,
                    )
                    column_items.append(
                        (
                            column.id,
                            {
                                "name": column.name,
                                "description": column.description,
                                "data_type": column.type,
                                # Encoded the same way a profiled column is, so
                                # an imported document round-trips with its
                                # types intact.
                                "sample_values": dump_sample_values(
                                    column.sample_values
                                ),
                                "is_unique": column.is_unique,
                                "is_nullable": column.is_nullable,
                                "ordinal_position": ordinal,
                                "table_id": id_map[table.id],
                            },
                        ),
                    )
    column_results = _resolve_entities_batch(s.catalog_column, column_items)
    for column_id, (live_id, was_created) in column_results.items():
        id_map[column_id] = live_id
        (created if was_created else skipped)["columns"] += 1

    if embed_buffer is not None:
        for db in databases:
            for schema in db.schemas:
                schema_db_name = schema_db_names.get(schema.id, "")
                for table in schema.tables:
                    live_table_id, tbl_created = table_results[table.id]
                    specs: list[dict[str, Any]] = []
                    for column in table.columns:
                        live_col_id, col_created = column_results[column.id]
                        if col_created:
                            embed_buffer.data_rows.append(
                                build_column_data_row(
                                    live_id=live_col_id,
                                    column_name=column.name,
                                    column_description=column.description,
                                    data_type=column.type,
                                    sample_values=column.sample_values,
                                    table_name=table.name,
                                    schema_name=schema.name,
                                    database_name=schema_db_name,
                                ),
                            )
                        specs.append(
                            {
                                "column_name": column.name,
                                "data_type": column.type,
                                "description": column.description,
                            }
                        )
                    if tbl_created:
                        embed_buffer.data_rows.append(
                            build_table_data_row(
                                live_id=live_table_id,
                                table_name=table.name,
                                table_description=table.description,
                                schema_name=schema.name,
                                database_name=schema_db_name,
                                columns=specs,
                            ),
                        )

    return live_db_ids


def _import_foreign_keys(
    document: AutoOntologyModelDocument, id_map: dict[str, str]
) -> None:
    _link(
        s.column__foreign_key,
        [
            {
                "source_column_id": _remap(
                    id_map, fk.source_column_id, kind="foreign-key source column"
                ),
                "target_column_id": _remap(
                    id_map, fk.target_column_id, kind="foreign-key target column"
                ),
            }
            for fk in document.data_layer.foreign_keys
        ],
    )


def _import_joins(document: AutoOntologyModelDocument, id_map: dict[str, str]) -> None:
    rows = [
        {
            "source_table_id": _remap(
                id_map, join.source_table_id, kind="join source table"
            ),
            "target_table_id": _remap(
                id_map, join.target_table_id, kind="join target table"
            ),
            "join_columns": join.join_columns,
        }
        for join in document.data_layer.joins
    ]
    if not rows:
        return
    statement = insert(s.table__join).values(rows)
    store().query_write(
        statement.on_conflict_do_update(
            index_elements=[
                s.table__join.c.source_table_id,
                s.table__join.c.target_table_id,
            ],
            set_={"join_columns": statement.excluded.join_columns},
        )
    )


def _delete_scoped_semantics_not_in_payload(
    document: AutoOntologyModelDocument,
    live_db_ids: list[str],
) -> None:
    """Drop in-scope semantics the payload does not mention.

    Keep sets are matched against ``imported_id`` **or** the live id, so an
    entity created by an earlier import and unchanged since is recognised
    either way.

    A Term is only deleted when **every** table representing it is inside the
    imported databases — the same all-or-nothing rule the reads use. A term
    shared with a database outside this import is that database's too.
    """
    keep_terms = [term.id for term in document.semantic_layer.terms]
    keep_attrs = [
        attr.id
        for term in document.semantic_layer.terms
        for attr in term.columns_attributes
    ]
    keep_sql_attrs = [
        attr.id
        for key in _YAML_SOURCE_KEYS
        for attr in getattr(document.semantic_layer.sql_attributes, key)
    ]
    keep_analyses = [ca.id for ca in document.semantic_layer.custom_analyses]

    scoped_tables = (
        select(s.catalog_table.c.id)
        .select_from(
            s.catalog_table.join(
                s.catalog_schema, s.catalog_schema.c.id == s.catalog_table.c.schema_id
            )
        )
        .where(s.catalog_schema.c.database_id.in_(live_db_ids))
    )

    for owner_table, link_table, owner_column, keep in (
        (
            s.sql_attribute,
            s.sql_attribute__sql,
            s.sql_attribute__sql.c.attribute_id,
            keep_sql_attrs,
        ),
        (
            s.custom_analysis,
            s.custom_analysis__sql,
            s.custom_analysis__sql.c.analysis_id,
            keep_analyses,
        ),
    ):
        in_scope = (
            select(owner_column)
            .select_from(
                link_table.join(
                    s.sql_query__table,
                    s.sql_query__table.c.sql_query_id == link_table.c.sql_query_id,
                )
            )
            .where(s.sql_query__table.c.table_id.in_(scoped_tables))
            .distinct()
        )
        store().query_write(
            owner_table.delete().where(
                owner_table.c.id.in_(in_scope),
                _payload_identity(owner_table).notin_(keep or [""]),
            )
        )

    attribute_in_scope = (
        select(s.column_attribute.c.id)
        .where(s.column_attribute.c.table_id.in_(scoped_tables))
        .distinct()
    )
    store().query_write(
        s.column_attribute.delete().where(
            s.column_attribute.c.id.in_(attribute_in_scope),
            _payload_identity(s.column_attribute).notin_(keep_attrs or [""]),
        )
    )

    # Only terms whose every representing table is inside this import.
    outside = (
        select(s.table__term.c.term_id)
        .where(s.table__term.c.table_id.notin_(scoped_tables))
        .distinct()
    )
    inside = (
        select(s.table__term.c.term_id)
        .where(s.table__term.c.table_id.in_(scoped_tables))
        .distinct()
    )
    store().query_write(
        s.term.delete().where(
            s.term.c.id.in_(inside),
            s.term.c.id.notin_(outside),
            s.term.c.source == SEMANTIC_SOURCE,
            _payload_identity(s.term).notin_(keep_terms or [""]),
        )
    )


def _conflict(
    conflicts: list[dict[str, Any]] | None,
    entity: str,
    live_id: str,
    yaml_id: str,
    field: str,
    kept: Any,
    document_value: Any,
    reason: str,
) -> None:
    if conflicts is not None:
        conflicts.append(
            {
                "entity": entity,
                "id": live_id,
                "yaml_id": yaml_id,
                "field": field,
                "kept": kept,
                "document": document_value,
                "reason": reason,
            }
        )


def _update_matched_terms(
    terms: list,
    matched: dict[str, str],
    conflicts: list[dict[str, Any]] | None,
    embed_buffer: ImportEmbedBuffer | None,
    renamed_terms: set[str] | None = None,
) -> set[str]:
    """Give matched Terms the document's name and description (``replace``).

    A certified field keeps its stored value and is reported in *conflicts*,
    so a document cannot silently overwrite a person's certification. A rename
    to a name another Term already uses is reported too, rather than failing
    the whole import on the unique constraint. Returns the live ids changed.
    """
    # Here, not at module level: dal.terms imports from dal modules this one
    # is imported by.
    from auto_ontology.dal.terms import (
        update_term,
    )

    if not matched:
        return set()
    stored = {
        row["id"]: row
        for row in store().query_read(
            select(
                s.term.c.id,
                s.term.c.name,
                s.term.c.description,
                s.term.c.name_certified,
                s.term.c.description_certified,
            ).where(s.term.c.id.in_(list(matched.values())))
        )
    }
    changed: set[str] = set()
    new_text: dict[str, tuple[str, str]] = {}
    for term in terms:
        live_id = matched.get(term.id)
        row = stored.get(live_id) if live_id else None
        if row is None:
            continue
        changes: dict[str, Any] = {}
        for field, certified in (
            ("name", "name_certified"),
            ("description", "description_certified"),
        ):
            value = getattr(term, field)
            if (value or "") == (row[field] or ""):
                continue
            if row[certified]:
                _conflict(
                    conflicts,
                    "term",
                    live_id,
                    term.id,
                    field,
                    row[field],
                    value,
                    "certified",
                )
                continue
            changes[field] = value
        if "name" in changes and store().query_read(
            select(s.term.c.id).where(
                s.term.c.name == changes["name"],
                s.term.c.source == SEMANTIC_SOURCE,
                s.term.c.id != live_id,
            )
        ):
            _conflict(
                conflicts,
                "term",
                live_id,
                term.id,
                "name",
                row["name"],
                changes.pop("name"),
                "name in use",
            )
        if not changes:
            continue
        # update_term also rewrites the denormalised term_name on the Term's
        # ColumnAttributes, which a rename must keep in step.
        update_term(live_id, **changes)
        changed.add(live_id)
        if "name" in changes and renamed_terms is not None:
            renamed_terms.add(live_id)
        new_text[live_id] = (
            changes.get("name", row["name"]),
            changes.get("description", row["description"]) or "",
        )

    if embed_buffer is not None:
        embed_buffer.replaced_semantic_ids.update(new_text)
    return changed


#: ColumnAttribute fields that copy the document's structure rather than a
#: person's wording, so certification does not protect them.
_ATTRIBUTE_STRUCTURE = ("term_name", "source_column", "table_id")


def _update_matched_attributes(
    matched: dict[str, tuple[str, dict[str, Any]]],
    context: dict[str, dict[str, Any]],
    conflicts: list[dict[str, Any]] | None,
    embed_buffer: ImportEmbedBuffer | None,
    renamed_terms: set[str] | None = None,
    *,
    declared_columns: dict[str, list[str]] | None = None,
    declared_sources: dict[str, set[tuple[str, str]]] | None = None,
    scope_columns: set[str] | None = None,
) -> set[str]:
    """Give matched ColumnAttributes the document's values (``replace``).

    ``name`` and ``description`` keep their stored values when the attribute
    is certified, reported in *conflicts*. The denormalised ``term_name``,
    ``source_column`` and ``table_id`` follow the document when their copied
    link is no longer kept. A shared attribute keeps its stored source while
    that column remains linked, including when it is outside a scoped import.
    Of the columns the document describes (*scope_columns*), it loses the links
    the document no longer declares; links to other columns stay. A removed or restored
    link counts as a change and re-embeds, so each database's vector follows
    the links. Returns the live ids changed.
    """
    if not matched:
        return set()
    stored = {
        row["id"]: row
        for row in store().query_read(
            select(
                s.column_attribute.c.id,
                s.column_attribute.c.name,
                s.column_attribute.c.description,
                s.column_attribute.c.certified,
                *(s.column_attribute.c[f] for f in _ATTRIBUTE_STRUCTURE),
            ).where(s.column_attribute.c.id.in_([live for live, _ in matched.values()]))
        )
    }
    stored_links: dict[str, set[str]] = {}
    stored_link_sources: dict[str, dict[str, tuple[str, str]]] = {}
    for link in store().query_read(
        select(
            s.column__has_attribute.c.attribute_id,
            s.column__has_attribute.c.column_id,
            s.catalog_column.c.name.label("source_column"),
            s.catalog_column.c.table_id,
        )
        .select_from(
            s.column__has_attribute.join(
                s.catalog_column,
                s.catalog_column.c.id == s.column__has_attribute.c.column_id,
            )
        )
        .where(
            s.column__has_attribute.c.attribute_id.in_(
                [live for live, _ in matched.values()]
            )
        )
    ):
        stored_links.setdefault(link["attribute_id"], set()).add(link["column_id"])
        stored_link_sources.setdefault(link["attribute_id"], {})[link["column_id"]] = (
            link["source_column"],
            link["table_id"],
        )
    changed: set[str] = set()
    for yaml_id, (live_id, props) in matched.items():
        row = stored.get(live_id)
        if row is None:
            continue
        changes: dict[str, Any] = {}
        for field in ("name", "description"):
            value = props.get(field)
            if (value or "") == (row[field] or ""):
                continue
            if row["certified"]:
                _conflict(
                    conflicts,
                    "column_attribute",
                    live_id,
                    yaml_id,
                    field,
                    row[field],
                    value,
                    "certified",
                )
                continue
            changes[field] = value
        declared = set((declared_columns or {}).get(yaml_id) or ())
        linked = stored_links.get(live_id, set())
        obsolete = (linked & (scope_columns or set())) - declared if declared else set()
        stored_source = (row["source_column"] or "", row["table_id"] or "")
        source_still_linked = stored_source in (
            (declared_sources or {}).get(yaml_id, set())
        ) or any(
            source == stored_source and column_id not in obsolete
            for column_id, source in stored_link_sources.get(live_id, {}).items()
        )
        for field in _ATTRIBUTE_STRUCTURE:
            if source_still_linked and field in ("source_column", "table_id"):
                continue
            if (props.get(field) or "") != (row[field] or ""):
                changes[field] = props.get(field)
        restored = declared - linked
        # Renaming the Term already rewrote term_name here, so nothing above
        # differs, but the vector still embeds the old name.
        term_renamed = context[yaml_id]["live_term_id"] in (renamed_terms or set())
        if not changes and not term_renamed and not obsolete and not restored:
            continue
        if changes:
            store().query_write(
                update(s.column_attribute)
                .where(s.column_attribute.c.id == live_id)
                .values(**changes)
            )
        # A moved attribute keeps only its declared links: the import links
        # those afterwards, and inserting alone would leave the old ones standing.
        if obsolete:
            store().query_write(
                s.column__has_attribute.delete().where(
                    s.column__has_attribute.c.attribute_id == live_id,
                    s.column__has_attribute.c.column_id.in_(sorted(obsolete)),
                )
            )
        if "term_name" in changes:
            store().query_write(
                s.column_attribute__term.delete().where(
                    s.column_attribute__term.c.attribute_id == live_id
                )
            )
        changed.add(live_id)
        if embed_buffer is not None and (
            changes or term_renamed or obsolete or restored
        ):
            embed_buffer.replaced_semantic_ids.add(live_id)
    return changed


def _mark_term_dependents(
    term_ids: set[str],
    embed_buffer: ImportEmbedBuffer | None,
    links: tuple[Any, ...] = (s.column_attribute__term, s.sql_attribute__term),
) -> None:
    """Mark for re-embedding the attributes linked to *term_ids* through *links*.

    A rename reaches both kinds: ``update_term`` rewrites ``term_name`` on all
    of the Term's ColumnAttributes, including those a database-scoped document
    leaves out, and its SqlAttributes embed the name through their link. A
    move between databases reaches only SqlAttributes, which are placed by
    their Terms' databases. Rows this import created are already current.
    """
    if embed_buffer is None or not term_ids:
        return
    created_now = {row["metadata"].get("id") for row in embed_buffer.semantic_rows}
    for link in links:
        for row in store().query_read(
            select(link.c.attribute_id).where(link.c.term_id.in_(sorted(term_ids)))
        ):
            if row["attribute_id"] not in created_now:
                embed_buffer.replaced_semantic_ids.add(row["attribute_id"])


def _queue_replacement_rows(embed_buffer: ImportEmbedBuffer) -> None:
    """Build the replaced entities' vectors from what the import committed.

    The flush deletes a replaced id's vectors in every database, so each entity
    gets a row for every database it belongs to now: a Term for each database
    it represents a table in, a ColumnAttribute for each database it has a
    column in, and a SqlAttribute for its Terms' databases. Reading committed
    rows rather than the document keeps representation moves, rejected
    renames, and links outside a scoped document in step. An id nothing could
    be built for keeps its vectors.
    """
    ids = sorted(embed_buffer.replaced_semantic_ids)
    if not ids:
        return
    rows = embed_buffer.semantic_rows
    built: set[str] = set()

    terms = store().query_read(
        select(s.term.c.id, s.term.c.name, s.term.c.description).where(
            s.term.c.id.in_(ids)
        )
    )
    term_places = _term_database_names([t["id"] for t in terms])
    # Certified reference names are part of the text, so a vector rebuilt
    # here keeps them, or loses one whose match went.
    term_references = fetch_certified_term_references(t["id"] for t in terms)
    for term in terms:
        for database_name in term_places.get(term["id"]) or [""]:
            new = build_term_semantic_rows(
                database_name=database_name,
                live_id=term["id"],
                name=term["name"],
                description=term["description"] or "",
                reference_terms=term_references.get(term["id"]),
            )
            rows.extend(new)
            if new:
                built.add(term["id"])

    # One row per database an attribute has a column in, from its own source
    # column where that database holds it.
    attribute, column, table = s.column_attribute, s.catalog_column, s.catalog_table
    contexts = store().query_read(
        select(
            attribute.c.id,
            attribute.c.name,
            attribute.c.description,
            attribute.c.term_name,
            attribute.c.source_column,
            attribute.c.table_id.label("own_table_id"),
            column.c.id.label("column_id"),
            column.c.name.label("column_name"),
            column.c.description.label("column_description"),
            column.c.sample_values,
            column.c.is_unique,
            table.c.id.label("table_id"),
            table.c.name.label("table_name"),
            s.catalog_schema.c.name.label("schema_name"),
            s.catalog_database.c.name.label("database_name"),
        )
        .select_from(
            attribute.join(
                s.column__has_attribute,
                s.column__has_attribute.c.attribute_id == attribute.c.id,
            )
            .join(column, column.c.id == s.column__has_attribute.c.column_id)
            .join(table, table.c.id == column.c.table_id)
            .join(s.catalog_schema, s.catalog_schema.c.id == table.c.schema_id)
            .join(
                s.catalog_database,
                s.catalog_database.c.id == s.catalog_schema.c.database_id,
            )
        )
        .where(attribute.c.id.in_(ids))
    )
    contexts.sort(
        key=lambda c: (
            c["id"],
            c["database_name"],
            (c["table_id"], c["column_name"])
            != (c["own_table_id"], c["source_column"]),
            c["column_id"],
        )
    )
    attribute_references = fetch_certified_attribute_references(
        ctx["id"] for ctx in contexts
    )
    placed: set[tuple[str, str]] = set()
    for ctx in contexts:
        if (ctx["id"], ctx["database_name"]) in placed:
            continue
        placed.add((ctx["id"], ctx["database_name"]))
        new = build_column_attribute_semantic_rows(
            database_name=ctx["database_name"],
            live_id=ctx["id"],
            name=ctx["name"],
            description=ctx["description"] or "",
            column_description=ctx["column_description"] or "",
            term_name=ctx["term_name"],
            source_column=ctx["column_name"],
            table_id=ctx["table_id"],
            table_name=ctx["table_name"],
            is_unique=bool(ctx["is_unique"]),
            sample_values=ctx["sample_values"],
            schema_name=ctx["schema_name"],
            reference_attributes=attribute_references.get(ctx["id"]),
        )
        rows.extend(new)
        if new:
            built.add(ctx["id"])

    remaining = [i for i in ids if i not in built]
    sql_terms: dict[str, list[str]] = {}
    for row in store().query_read(
        select(
            s.sql_attribute__term.c.attribute_id, s.sql_attribute__term.c.term_id
        ).where(s.sql_attribute__term.c.attribute_id.in_(remaining))
    ):
        sql_terms.setdefault(row["attribute_id"], []).append(row["term_id"])
    sql_places = _term_database_names(
        sorted({t for ts in sql_terms.values() for t in ts})
    )
    for attr_id, term_ids in sql_terms.items():
        docs = fetch_sql_attribute_docs(attr_id)
        if not docs:
            continue
        places = list(dict.fromkeys(p for t in term_ids for p in sql_places.get(t, [])))
        for database_name in places or [None]:
            new = build_sql_attribute_rows_from_docs(docs, database_name)
            rows.extend(new)
            if new:
                built.add(attr_id)

    embed_buffer.replaced_semantic_ids.intersection_update(built)


def _import_terms(
    document: AutoOntologyModelDocument,
    id_map: dict[str, str],
    created: dict[str, int],
    skipped: dict[str, int],
    embed_buffer: ImportEmbedBuffer | None,
    *,
    replace: bool = False,
    updated: dict[str, int] | None = None,
    conflicts: list[dict[str, Any]] | None = None,
    renamed_terms: set[str] | None = None,
) -> None:
    terms = document.semantic_layer.terms
    term_results = _resolve_entities_batch(
        s.term,
        [
            (
                term.id,
                {
                    "name": term.name,
                    "description": term.description,
                    "source": SEMANTIC_SOURCE,
                    "generation_status": term.generation_status,
                    "generation_note": term.generation_note,
                },
            )
            for term in terms
        ],
    )

    matched = {
        term.id: term_results[term.id][0]
        for term in terms
        if not term_results[term.id][1]
    }
    changed = (
        _update_matched_terms(terms, matched, conflicts, embed_buffer, renamed_terms)
        if replace
        else set()
    )

    # Under replace, a representation change is an update. A Term has a vector
    # in each database it represents a table in, so one that moves between
    # databases is re-embedded, with the SqlAttributes placed by it.
    matched_ids = [
        live for live, was_created in term_results.values() if not was_created
    ]
    links_before = _term_tables(matched_ids) if replace else {}
    placed_before = _term_database_names(matched_ids) if replace else {}

    represents_rows: list[dict[str, Any]] = []
    newly_created: list[str] = []
    for term in terms:
        live_term_id, was_created = term_results[term.id]
        id_map[term.id] = live_term_id
        if was_created:
            created["terms"] += 1
            newly_created.append(live_term_id)
        elif live_term_id in changed and updated is not None:
            updated["terms"] += 1
        else:
            skipped["terms"] += 1
        # The payload is authoritative about which tables represent a term --
        # but only for the tables it carries. Scoped to those, so a term also
        # represented in a database outside this export keeps that link: the
        # unscoped delete removed it and the re-insert could not restore it,
        # because the id does not resolve. Before out-of-scope references were
        # skipped rather than rejected this could not happen, since such a
        # document aborted the import outright.
        # `id_map.values()` is every live id this document resolved. Only table
        # ids can match `table_id`, so the wider list is harmless and avoids
        # threading the document's table set through here.
        store().query_write(
            s.table__term.delete().where(
                s.table__term.c.term_id == live_term_id,
                s.table__term.c.table_id.in_(list(id_map.values())),
            )
        )
        for table_id in term.represents:
            live_table_id = _remap_optional(id_map, table_id)
            if live_table_id is None:
                # A table from another database this term also represents. The
                # export records it on purpose; this document cannot create it.
                logger.debug(
                    "import: term %s represents out-of-scope table %s; skipping",
                    term.id,
                    table_id,
                )
                continue
            represents_rows.append({"term_id": live_term_id, "table_id": live_table_id})
    _link(s.table__term, represents_rows)
    if replace:
        links_after = _term_tables(matched_ids)
        for live in matched_ids:
            if live in changed or links_before.get(live) == links_after.get(live):
                continue
            skipped["terms"] -= 1
            if updated is not None:
                updated["terms"] += 1
        placed_after = _term_database_names(matched_ids)
        moved = {
            live
            for live in matched_ids
            if set(placed_before.get(live, [])) != set(placed_after.get(live, []))
        }
        if embed_buffer is not None:
            embed_buffer.replaced_semantic_ids.update(moved)
            _mark_term_dependents(moved, embed_buffer, links=(s.sql_attribute__term,))

    if embed_buffer is not None and newly_created:
        db_names = _database_names_for_terms(newly_created)
        for term in terms:
            live_term_id, was_created = term_results[term.id]
            if not was_created:
                continue
            embed_buffer.semantic_rows.extend(
                build_term_semantic_rows(
                    database_name=db_names.get(live_term_id, ""),
                    live_id=live_term_id,
                    name=term.name,
                    description=term.description,
                ),
            )


def _import_column_attributes(
    document: AutoOntologyModelDocument,
    id_map: dict[str, str],
    created: dict[str, int],
    skipped: dict[str, int],
    embed_buffer: ImportEmbedBuffer | None,
    column_meta: dict[str, ColumnCatalogMeta],
    *,
    replace: bool = False,
    updated: dict[str, int] | None = None,
    conflicts: list[dict[str, Any]] | None = None,
    renamed_terms: set[str] | None = None,
) -> None:
    attr_items: list[tuple[str, dict[str, Any]]] = []
    context: dict[str, dict[str, Any]] = {}
    # An attribute shared by several columns is exported once per column, so
    # one attribute id can carry several declarations. Every one of them is a
    # link to keep; the last alone would drop the others.
    declared_columns: dict[str, list[str]] = {}
    declared_sources: dict[str, set[tuple[str, str]]] = {}

    # The name each Term has after _import_terms, which is the document's only
    # when the Term was created or renamed. A rename rejected as certified or
    # taken keeps the stored name, and attributes must copy that one:
    # fetch_column_attributes_by_term_id matches through term_name.
    live_term_ids = [
        _remap(id_map, term.id, kind="term") for term in document.semantic_layer.terms
    ]
    effective_names = {
        row["id"]: row["name"]
        for row in store().query_read(
            select(s.term.c.id, s.term.c.name).where(s.term.c.id.in_(live_term_ids))
        )
    }

    for term in document.semantic_layer.terms:
        live_term_id = _remap(id_map, term.id, kind="term")
        term_name = effective_names.get(live_term_id, term.name)
        for attr in term.columns_attributes:
            col_ctx = column_meta.get(attr.column_id)
            # Deliberately '' when the column is unknown: the schema keeps
            # table_id NOT NULL but not a foreign key, exactly so this import
            # stays legal. Bound once here because the embedding context needs
            # the same value -- computing it twice is how the two drifted apart.
            live_table_id = (
                _remap(id_map, col_ctx.table_yaml_id, kind="column attribute table")
                if col_ctx
                else ""
            )
            attr_items.append(
                (
                    attr.id,
                    {
                        "name": attr.name,
                        "description": attr.description,
                        "source": SEMANTIC_SOURCE,
                        "term_name": term_name,
                        "source_column": col_ctx.name if col_ctx else "",
                        "table_id": live_table_id,
                    },
                ),
            )
            live_column_id = _remap(
                id_map, attr.column_id, kind="column attribute column"
            )
            columns = declared_columns.setdefault(attr.id, [])
            if live_column_id not in columns:
                columns.append(live_column_id)
            declared_sources.setdefault(attr.id, set()).add(
                (col_ctx.name if col_ctx else "", live_table_id)
            )
            context[attr.id] = {
                "attr": attr,
                "term": term,
                "col_ctx": col_ctx,
                "live_term_id": live_term_id,
                "live_table_id": live_table_id,
                "term_name": term_name,
            }

    attr_results = _resolve_entities_batch(s.column_attribute, attr_items)
    changed: set[str] = set()
    if replace:
        props_by_id = dict(attr_items)
        changed = _update_matched_attributes(
            {
                attr_id: (live_id, props_by_id[attr_id])
                for attr_id, (live_id, was_created) in attr_results.items()
                if not was_created
            },
            context,
            conflicts,
            embed_buffer,
            renamed_terms or set(),
            declared_columns=declared_columns,
            declared_sources=declared_sources,
            # Only links to columns this document describes are its to
            # remove: a database-scoped document leaves other databases alone.
            scope_columns={id_map[c] for c in column_meta if c in id_map},
        )

    has_attribute_rows: list[dict[str, Any]] = []
    property_of_rows: list[dict[str, Any]] = []
    for attr_id, (live_attr_id, was_created) in attr_results.items():
        ctx = context[attr_id]
        attr, term, col_ctx = ctx["attr"], ctx["term"], ctx["col_ctx"]
        id_map[attr_id] = live_attr_id
        if was_created:
            created["column_attributes"] += 1
        elif live_attr_id in changed and updated is not None:
            updated["column_attributes"] += 1
        else:
            skipped["column_attributes"] += 1

        has_attribute_rows.extend(
            {"column_id": column_id, "attribute_id": live_attr_id}
            for column_id in declared_columns[attr_id]
        )
        property_of_rows.append(
            {"attribute_id": live_attr_id, "term_id": ctx["live_term_id"]}
        )
        if was_created and embed_buffer is not None and col_ctx is not None:
            embed_buffer.semantic_rows.extend(
                build_column_attribute_semantic_rows(
                    database_name=col_ctx.database_name,
                    live_id=live_attr_id,
                    name=attr.name,
                    description=attr.description,
                    column_description=col_ctx.description,
                    term_name=ctx["term_name"],
                    source_column=col_ctx.name,
                    table_id=ctx["live_table_id"],
                    table_name=col_ctx.table_name,
                    is_unique=col_ctx.is_unique,
                    sample_values=col_ctx.sample_values,
                    schema_name=col_ctx.schema_name,
                ),
            )

    _link(s.column__has_attribute, has_attribute_rows)
    _link(s.column_attribute__term, property_of_rows)


def _import_semantic_fks(
    document: AutoOntologyModelDocument, id_map: dict[str, str]
) -> None:
    rows = []
    for fk in document.semantic_layer.semantic_fks:
        column_id = _remap_optional(id_map, fk.column_id)
        attribute_id = _remap_optional(id_map, fk.column_attribute_id)
        if column_id is None or attribute_id is None:
            # The pair reaches an attribute whose term fell outside this export.
            logger.debug(
                "import: semantic fk %s -> %s is out of scope; skipping",
                fk.column_id,
                fk.column_attribute_id,
            )
            continue
        rows.append(
            {
                "column_id": column_id,
                "attribute_id": attribute_id,
                "use_in_join_paths": fk.use_in_join_paths,
            }
        )
    if rows:
        statement = insert(s.column__semantic_fk).values(rows)
        store().query_write(
            statement.on_conflict_do_update(
                index_elements=[
                    s.column__semantic_fk.c.column_id,
                    s.column__semantic_fk.c.attribute_id,
                ],
                set_={
                    "use_in_join_paths": statement.excluded.use_in_join_paths,
                },
            )
        )


def _cached_dialects_and_schemas(
    cache: dict[str | None, tuple[list[str], dict[str, Any]]],
    database_name: str | None,
) -> tuple[list[str], dict[str, Any]]:
    """Memoised ``(dialects, schemas)`` for the life of one import.

    ``get_schemas`` rebuilds a database's whole catalog snapshot per call, which
    is fine once and expensive across hundreds of attributes that share a
    handful of database names. Scoped to one call, so it cannot serve stale data
    across imports.
    """
    if database_name not in cache:
        cache[database_name] = (get_dialects(database_name), get_schemas(database_name))
    return cache[database_name]


def _safe_cached_dialects_and_schemas(
    cache: dict[str | None, tuple[list[str], dict[str, Any]]],
    database_name: str | None,
) -> tuple[list[str], dict[str, Any]]:
    """Like :func:`_cached_dialects_and_schemas`, but never raises.

    Used by the export path's ``sql_column_resolver``, where
    ``sql_column_is`` is a best-effort cross-reference: a broken connector
    or a transient catalog-lookup error for one database must not fail the
    whole export. The failure is cached too (as empty dialects/schemas), so
    a persistently broken *database_name* doesn't re-raise on every
    sql_attribute/custom_analysis that references it.
    """
    if database_name not in cache:
        try:
            cache[database_name] = (
                get_dialects(database_name),
                get_schemas(database_name),
            )
        except Exception:
            logger.debug(
                "Could not build dialects/schemas for database %r; "
                "sql_column_is will be empty for SQL referencing it",
                database_name,
                exc_info=True,
            )
            cache[database_name] = ([], {})
    return cache[database_name]


def _persist_sql_object(
    *,
    node_label: str,
    node_id: str,
    name: str,
    description: str,
    sql: str,
    database_name: str | None,
    schema_cache: dict[str | None, tuple[list[str], dict[str, Any]]],
    extra_props: dict[str, Any] | None = None,
) -> None:
    """Parse the SQL and link the owner to it through the catalog write path.

    Reuses ``add_query`` rather than writing the statement here, so an imported
    statement lands with the same table and column links an ingested one gets —
    which is what makes the SQL attribute show up in the exploration graph and
    the zone checks afterwards.
    """
    dialects, schemas = _cached_dialects_and_schemas(schema_cache, database_name)
    try:
        query_obj = validate_sql(sql, dialects, schemas)
    except SqlParseError as exc:
        raise ModelImportValidationError(f"{node_label} {name!r}: {exc}") from exc
    props: dict[str, Any] = {"name": name, "description": description}
    if extra_props:
        props.update(extra_props)
    node = CatalogNode(
        name=name,
        label=node_label,
        props=props,
        existing_id=node_id,
        match_props={"id": node_id},
    )
    query_obj.sql_node.match_props = {"sql_full_query": sql}
    query_obj.edges.append((node, query_obj.sql_node, {Props.ANALYSIS_ID: node_id}))
    add_query(query_obj.get_edges())


def _import_sql_attributes(
    document: AutoOntologyModelDocument,
    id_map: dict[str, str],
    created: dict[str, int],
    skipped: dict[str, int],
    embed_buffer: ImportEmbedBuffer | None,
    term_names: dict[str, str],
    schema_cache: dict[str | None, tuple[list[str], dict[str, Any]]],
) -> None:
    grouped: list[tuple[str, ModelSqlAttribute]] = [
        (_YAML_KEY_TO_SOURCE[key], attr)
        for key in _YAML_SOURCE_KEYS
        for attr in getattr(document.semantic_layer.sql_attributes, key)
    ]
    attr_results = _resolve_entities_batch(
        s.sql_attribute,
        [
            (
                attr.id,
                {
                    "name": attr.name,
                    "description": attr.description,
                    "expression": attr.sql,
                    "source": source,
                },
            )
            for source, attr in grouped
        ],
    )
    for _source, attr in grouped:
        id_map[attr.id] = attr_results[attr.id][0]

    # SQL parsing is inherently per-item, but the resolve and the database-name
    # lookups it needs are batched up front.
    newly_created_terms = list(
        {
            _remap(id_map, attr.term_id, kind="sql attribute term")
            for _source, attr in grouped
            if attr_results[attr.id][1]
        }
    )
    db_names = _database_names_for_terms(newly_created_terms)

    for source, attr in grouped:
        live_attr_id, was_created = attr_results[attr.id]
        if not was_created:
            skipped["sql_attributes"] += 1
            continue
        created["sql_attributes"] += 1
        live_term_id = _remap(id_map, attr.term_id, kind="sql attribute term")
        database_name = db_names.get(live_term_id)
        detach_existing_sql_edges(live_attr_id)
        _persist_sql_object(
            node_label="SqlAttribute",
            node_id=live_attr_id,
            name=attr.name,
            description=attr.description,
            sql=attr.sql,
            database_name=database_name,
            schema_cache=schema_cache,
            extra_props={"expression": attr.sql, "source": source},
        )
        link_to_term(live_attr_id, live_term_id)
        if embed_buffer is not None:
            embed_buffer.semantic_rows.append(
                build_sql_attribute_semantic_row(
                    live_id=live_attr_id,
                    name=attr.name,
                    description=attr.description,
                    term_name=term_names.get(attr.term_id, ""),
                    sql=attr.sql,
                    database_name=database_name,
                ),
            )


def _import_custom_analyses(
    document: AutoOntologyModelDocument,
    id_map: dict[str, str],
    created: dict[str, int],
    skipped: dict[str, int],
    embed_buffer: ImportEmbedBuffer | None,
    schema_cache: dict[str | None, tuple[list[str], dict[str, Any]]],
) -> None:
    analyses = document.semantic_layer.custom_analyses
    results = _resolve_entities_batch(
        s.custom_analysis,
        [
            (analysis.id, {"name": analysis.name, "description": analysis.description})
            for analysis in analyses
        ],
    )
    for analysis in analyses:
        id_map[analysis.id] = results[analysis.id][0]

    live_column: dict[str, str | None] = {}
    lookup_ids: list[str] = []
    for analysis in analyses:
        _live_id, was_created = results[analysis.id]
        column_id: str | None = None
        if was_created and analysis.sql_column_is:
            try:
                column_id = _remap(
                    id_map, analysis.sql_column_is[0], kind="custom analysis column"
                )
            except ModelImportValidationError:
                column_id = None
        live_column[analysis.id] = column_id
        if column_id:
            lookup_ids.append(column_id)

    db_names = _database_names_for_columns(lookup_ids)

    for analysis in analyses:
        live_ca_id, was_created = results[analysis.id]
        if not was_created:
            skipped["custom_analyses"] += 1
            continue
        created["custom_analyses"] += 1
        column_id = live_column.get(analysis.id)
        database_name = db_names.get(column_id) if column_id else None
        detach_ca_sql_edges(live_ca_id)
        _persist_sql_object(
            node_label="CustomAnalysis",
            node_id=live_ca_id,
            name=analysis.name,
            description=analysis.description,
            sql=analysis.sql,
            database_name=database_name,
            schema_cache=schema_cache,
        )
        if embed_buffer is not None:
            embed_buffer.semantic_rows.append(
                build_custom_analysis_semantic_row(
                    live_id=live_ca_id,
                    name=analysis.name,
                    description=analysis.description,
                    sql=analysis.sql,
                    database_name=database_name,
                ),
            )

# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Model YAML export and import.

Two things carry the weight here.

**The round trip must be idempotent.** Export a catalog, import it back, import
it again — the second import must create nothing. That is the plan's Done
criterion, and it exercises the `imported_id` matching that the
whole import turns on: an entity is found by the YAML id against `imported_id`
*or* the live id, so a document lands once however many times it is applied.

**Bug 3.** The catalog stores `'YES'`/`'NO'` and the old reader was `bool(...)`,
so every column in every export claimed to be nullable. It is asserted directly
against both stored values, because the failure was invisible — a bool is what
the schema expects, and `True` is a plausible one.
"""

from __future__ import annotations

import os
import uuid

import pytest

pytest.importorskip("sqlalchemy")

from sqlalchemy import select  # noqa: E402

from auto_ontology.dal import model_interchange as mi  # noqa: E402
from auto_ontology.dal import schema as s  # noqa: E402
from auto_ontology.dal.session import store  # noqa: E402
from auto_ontology.server.model_interchange.schemas import AutoOntologyModelDocument  # noqa: E402
from auto_ontology.semantic.constants import SEMANTIC_SOURCE  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def require_schema():
    if not os.environ.get("POSTGRES_USER"):
        pytest.skip("POSTGRES_* not set")
    try:
        store().query_read("SELECT 1 FROM catalog_database LIMIT 1")
    except Exception as exc:  # noqa: BLE001
        pytest.skip(f"auto_ontology schema unavailable (alembic upgrade head): {exc}")


def _add(table, **values) -> str:
    return store().query_write(table.insert().values(**values).returning(table.c.id))[
        0
    ]["id"]


def _link(table, **values) -> None:
    store().query_write(table.insert().values(**values))


class World:
    """A small but complete catalog: two tables, a key, a term, an attribute."""

    def __init__(self, prefix: str) -> None:
        self.prefix = prefix
        self.database = _add(s.catalog_database, name=prefix)
        self.schema = _add(s.catalog_schema, database_id=self.database, name="public")

        self.orders = _add(
            s.catalog_table,
            schema_id=self.schema,
            name="orders",
            description="an order",
            table_type="base table",
            pk=["id"],
        )
        self.customers = _add(s.catalog_table, schema_id=self.schema, name="customers")
        self.order_id = _add(
            s.catalog_column,
            table_id=self.orders,
            name="id",
            data_type="integer",
            ordinal_position=1,
            is_nullable=False,
        )
        self.customer_ref = _add(
            s.catalog_column,
            table_id=self.orders,
            name="customer_id",
            data_type="integer",
            ordinal_position=2,
            is_nullable=True,
        )
        self.customer_id = _add(
            s.catalog_column,
            table_id=self.customers,
            name="id",
            data_type="integer",
            ordinal_position=1,
            is_nullable=False,
        )
        _link(
            s.column__foreign_key,
            source_column_id=self.customer_ref,
            target_column_id=self.customer_id,
        )
        _link(
            s.table__join,
            source_table_id=self.orders,
            target_table_id=self.customers,
            join_columns=[{"source": "customer_id", "target": "id"}],
        )

        self.term = _add(
            s.term,
            name=f"{prefix}-Order",
            description="a purchase",
            source=SEMANTIC_SOURCE,
        )
        _link(s.table__term, table_id=self.orders, term_id=self.term)
        self.attribute = _add(
            s.column_attribute,
            name=f"{prefix}-order-id",
            description="the identifier",
            source_column="id",
            term_name=f"{prefix}-Order",
            table_id=self.orders,
        )
        _link(
            s.column__has_attribute,
            column_id=self.order_id,
            attribute_id=self.attribute,
        )
        _link(s.column_attribute__term, attribute_id=self.attribute, term_id=self.term)
        _link(
            s.column__semantic_fk,
            column_id=self.customer_ref,
            attribute_id=self.attribute,
        )


def _cleanup(prefix: str) -> None:
    store().query_write(
        s.catalog_database.delete().where(s.catalog_database.c.name.like(f"{prefix}%"))
    )
    for table in (s.term, s.column_attribute, s.sql_attribute, s.custom_analysis):
        store().query_write(table.delete().where(table.c.name.like(f"{prefix}%")))


@pytest.fixture
def world():
    prefix = f"m-{uuid.uuid4().hex[:8]}"
    w = World(prefix)
    yield w
    _cleanup(prefix)


def _reid(document, seed: str):
    """Rewrite every id, as an export from another deployment would look.

    A document exported here carries this store's live ids, and the import
    matches those against `catalog_table.id` — so re-importing it *adopts* the
    rows rather than copying them, which is correct and is what
    `test_importing_onto_the_source_catalog_adopts_it` asserts. To exercise the
    create path the ids have to be foreign, which is exactly what a document
    from a different deployment has.
    """
    mapping: dict[str, str] = {}

    def new(old: str) -> str:
        return mapping.setdefault(old, f"{seed}-{uuid.uuid4().hex[:8]}")

    for database in document.data_layer.databases:
        database.id = new(database.id)
        for schema in database.schemas:
            schema.id = new(schema.id)
            for table in schema.tables:
                table.id = new(table.id)
                for column in table.columns:
                    column.id = new(column.id)
    for fk in document.data_layer.foreign_keys:
        fk.source_column_id = new(fk.source_column_id)
        fk.target_column_id = new(fk.target_column_id)
    for join in document.data_layer.joins:
        join.source_table_id = new(join.source_table_id)
        join.target_table_id = new(join.target_table_id)
    for term in document.semantic_layer.terms:
        term.id = new(term.id)
        term.represents = [new(table_id) for table_id in term.represents]
        # Names are re-seeded too. `term` is UNIQUE(name, source) and
        # `column_attribute` has a five-part merge key, so a document whose
        # entities merely *look* like existing ones collides — which is the
        # constraint doing its job, and is pinned separately below rather than
        # fought here. A genuinely foreign document has foreign names.
        term.name = f"{seed}-{term.name}"
        for attr in term.columns_attributes:
            attr.id = new(attr.id)
            attr.column_id = new(attr.column_id)
            attr.name = f"{seed}-{attr.name}"
    for fk in document.semantic_layer.semantic_fks:
        fk.column_id = new(fk.column_id)
        fk.column_attribute_id = new(fk.column_attribute_id)
    return document


def _document(world: World):
    rows = mi.fetch_export_rows([world.database])
    return mi.assemble_export_document(
        rows,
        dialect_by_db_name={world.prefix: "postgres"},
        sql_column_resolver=lambda sql, database_name: [],
    )


@pytest.mark.parametrize(
    ("condition_column", "should_publish"),
    [("customer_id", True), ("missing_customer_id", False)],
    ids=["valid-control", "unresolved-column"],
)
def test_bound_import_does_not_publish_analysis_with_an_unresolved_column(
    world: World,
    monkeypatch: pytest.MonkeyPatch,
    condition_column: str,
    should_publish: bool,
) -> None:
    import yaml
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from sqlalchemy.exc import ProgrammingError

    from auto_ontology.connectors.postgres import PostgresDatabase
    from auto_ontology.infra.postgres import get_postgres_connection_string
    from auto_ontology.server import sql_utils
    from auto_ontology.server.model_interchange.router import router
    from auto_ontology.server.model_interchange.schemas import ModelCustomAnalysis

    # The real Postgres source and the already-ingested catalog agree. Only the
    # imported expression names a nonexistent column, not the catalog payload.
    schema = f"import_680_{uuid.uuid4().hex}"
    store().query_write(f"CREATE SCHEMA {schema}")
    try:
        store().query_write(
            f"CREATE TABLE {schema}.orders (id integer, customer_id integer)"
        )
        store().query_write(f"INSERT INTO {schema}.orders VALUES (1, 9), (2, 20)")
        store().query_write(
            s.catalog_schema.update()
            .where(s.catalog_schema.c.id == world.schema)
            .values(name=schema)
        )
        sql = (
            f"SELECT SUM(CASE WHEN {condition_column} >= 20 THEN customer_id END) "
            f"AS bulk_units FROM {schema}.orders"
        )
        # These are fixed fixture queries. The importer itself must not execute
        # user-provided SQL to determine whether it is valid.
        if should_publish:
            assert store().query_read(sql)[0]["bulk_units"] == 20
        else:
            with pytest.raises(ProgrammingError, match="does not exist"):
                store().query_read(sql)

        document = _document(world)
        name = f"{world.prefix}-bulk-units"
        document.semantic_layer.custom_analyses.append(
            ModelCustomAnalysis(
                id=f"{world.prefix}-analysis",
                name=name,
                sql=sql,
                sql_column_is=[world.customer_ref],
            )
        )
        app = FastAPI()
        app.include_router(router, prefix="/api")
        with (
            PostgresDatabase(get_postgres_connection_string()) as connector,
            TestClient(app) as client,
        ):
            # This catalog fixture has its own logical name but shares the
            # disposable PostgreSQL database with the metadata store.
            monkeypatch.setattr(connector, "_database_name", world.prefix)
            monkeypatch.setattr(sql_utils, "get_connectors", lambda: [connector])
            assert sql_utils.get_dialects(world.prefix) == ["postgres"]
            response = client.post(
                "/api/model/import?replace=false&embed=false",
                content=yaml.safe_dump(document.model_dump()),
                headers={"Content-Type": "application/yaml"},
            )
        exported = [
            analysis.sql
            for analysis in _document(world).semantic_layer.custom_analyses
            if analysis.name == name
        ]
        if should_publish:
            assert response.status_code == 200
            assert exported == [sql]
        else:
            assert response.status_code == 422
            detail = response.json()["detail"]
            assert name in detail
            assert condition_column in detail
            assert exported == [], f"HTTP {response.status_code} published {exported}"
    finally:
        store().query_write(f"DROP SCHEMA {schema} CASCADE")


# --------------------------------------------------------------------------
# Bug 3 — nullability
# --------------------------------------------------------------------------


def test_nullability_survives_the_export(world) -> None:
    """Bug 3, asserted against both stored values.

    `bool('NO')` is `True`, so before this every column exported as nullable —
    and nothing failed, because a bool is exactly what the schema expects.
    """
    document = _document(world)
    columns = {
        column.name: column
        for database in document.data_layer.databases
        for schema in database.schemas
        for table in schema.tables
        if table.name == "orders"
        for column in table.columns
    }
    assert columns["id"].is_nullable is False
    assert columns["customer_id"].is_nullable is True


def test_an_undetermined_column_exports_as_nullable() -> None:
    """NULL means the connector could not tell, and absent has always meant
    nullable — the permissive reading for a constraint we cannot prove.

    The export schema types ``is_nullable`` as a plain ``bool``, so this is the
    one place the store's three states collapse into two.
    """
    assert mi._nullable_or_default(None) is True
    assert mi._nullable_or_default(True) is True
    assert mi._nullable_or_default(False) is False


# --------------------------------------------------------------------------
# Export
# --------------------------------------------------------------------------


def test_export_carries_the_catalog(world) -> None:
    document = _document(world)
    database = document.data_layer.databases[0]

    assert database.id == world.database
    assert database.dialect == "postgres"
    tables = {table.name: table for table in database.schemas[0].tables}
    assert set(tables) == {"orders", "customers"}
    assert tables["orders"].description == "an order"
    assert tables["orders"].pk == ["id"]
    assert [c.name for c in tables["orders"].columns] == ["id", "customer_id"]


def test_export_carries_keys_joins_and_semantics(world) -> None:
    document = _document(world)

    assert [
        (fk.source_column_id, fk.target_column_id)
        for fk in document.data_layer.foreign_keys
    ] == [(world.customer_ref, world.customer_id)]
    assert [
        (j.source_table_id, j.target_table_id, j.join_columns)
        for j in document.data_layer.joins
    ] == [(world.orders, world.customers, [{"source": "customer_id", "target": "id"}])]

    term = document.semantic_layer.terms[0]
    assert term.id == world.term
    assert term.represents == [world.orders]
    assert [a.id for a in term.columns_attributes] == [world.attribute]
    assert [
        (fk.column_id, fk.column_attribute_id, fk.use_in_join_paths)
        for fk in document.semantic_layer.semantic_fks
    ] == [(world.customer_ref, world.attribute, True)]


def test_an_empty_id_list_exports_everything_not_nothing(world) -> None:
    """

    Reading it the other way would silently produce an empty document, which
    looks like a successful export of a catalog with nothing in it.
    """
    ids = {
        database.id
        for database in mi.assemble_export_document(
            mi.fetch_export_rows([]),
            dialect_by_db_name={},
            sql_column_resolver=lambda sql, database_name: [],
        ).data_layer.databases
    }
    assert world.database in ids
    # A *second* database, created here rather than assumed: the fixture builds
    # exactly one, so asserting `> 1` against whatever else happens to be in the
    # store passes only on a developer's dirty database and fails on a clean one.
    other = _add(s.catalog_database, name=f"{world.prefix}-second")
    # Down to a column: the export walks the whole hierarchy and joins through
    # catalog_column, so a database with no columns does not appear at all.
    other_schema = _add(s.catalog_schema, database_id=other, name="shop")
    other_table = _add(s.catalog_table, schema_id=other_schema, name="elsewhere")
    _add(
        s.catalog_column,
        table_id=other_table,
        name="id",
        data_type="integer",
        ordinal_position=1,
    )
    try:
        ids_again = {
            database.id
            for database in mi.assemble_export_document(
                mi.fetch_export_rows([]),
                dialect_by_db_name={},
                sql_column_resolver=lambda sql, database_name: [],
            ).data_layer.databases
        }
        assert {world.database, other} <= ids_again
    finally:
        store().query_write(
            s.catalog_database.delete().where(s.catalog_database.c.id == other)
        )


def test_validate_database_ids_rejects_an_unknown_one(world) -> None:
    mi.validate_database_ids([world.database])
    with pytest.raises(mi.UnknownDatabaseIdsError) as raised:
        mi.validate_database_ids([world.database, "no-such-database"])
    assert raised.value.database_ids == ["no-such-database"]


def test_validate_accepts_an_empty_list() -> None:
    """Empty means everything, so there is nothing to validate."""
    mi.validate_database_ids([])


def test_a_join_leaving_the_scope_is_not_exported(world) -> None:
    """Otherwise the document carries a join the importer cannot resolve."""
    other_prefix = f"{world.prefix}-other"
    other_db = _add(s.catalog_database, name=other_prefix)
    other_schema = _add(s.catalog_schema, database_id=other_db, name="public")
    outside = _add(s.catalog_table, schema_id=other_schema, name="elsewhere")
    _link(
        s.table__join,
        source_table_id=world.orders,
        target_table_id=outside,
        join_columns=[{"source": "x", "target": "y"}],
    )

    document = _document(world)
    targets = {join.target_table_id for join in document.data_layer.joins}
    assert outside not in targets
    assert world.customers in targets


# --------------------------------------------------------------------------
# The round trip
# --------------------------------------------------------------------------


def test_importing_an_export_into_an_empty_store_recreates_it(world) -> None:
    target = f"{world.prefix}-copy"
    document = _reid(_document(world), target)
    document.data_layer.databases[0].schemas[0].database_name = target
    document.semantic_layer.semantic_fks[0].use_in_join_paths = False

    try:
        summary = mi.apply_import_model(document, replace=False)

        assert summary["created"]["databases"] == 1
        assert summary["created"]["tables"] == 2
        assert summary["created"]["columns"] == 3
        assert summary["created"]["terms"] == 1
        assert summary["created"]["column_attributes"] == 1

        copied = store().query_read(
            select(s.catalog_database.c.id).where(s.catalog_database.c.name == target)
        )
        assert copied
        copied_semantic_fk = store().query_read(
            select(s.column__semantic_fk.c.use_in_join_paths)
            .select_from(
                s.column__semantic_fk.join(
                    s.catalog_column,
                    s.catalog_column.c.id == s.column__semantic_fk.c.column_id,
                )
            )
            .where(
                s.catalog_column.c.imported_id
                == document.semantic_layer.semantic_fks[0].column_id
            )
        )
        assert copied_semantic_fk == [{"use_in_join_paths": False}]
    finally:
        _cleanup(f"{world.prefix}-copy")


def test_fallback_term_provenance_survives_the_round_trip(world) -> None:
    store().query_write(
        s.term.update()
        .where(s.term.c.id == world.term)
        .values(
            generation_status="fallback",
            generation_note="the model returned no structured result",
        )
    )
    target = f"{world.prefix}-copy"
    document = _reid(_document(world), target)
    document.data_layer.databases[0].schemas[0].database_name = target
    exported_term = document.semantic_layer.terms[0]

    try:
        assert exported_term.generation_status == "fallback"
        assert (
            exported_term.generation_note == "the model returned no structured result"
        )

        mi.apply_import_model(document, replace=False)

        imported = store().query_read(
            select(s.term.c.generation_status, s.term.c.generation_note).where(
                s.term.c.imported_id == exported_term.id
            )
        )
        assert imported == [
            {
                "generation_status": "fallback",
                "generation_note": "the model returned no structured result",
            }
        ]
    finally:
        _cleanup(f"{world.prefix}-copy")


def test_the_round_trip_is_idempotent(world) -> None:
    """Idempotence.

    A second import of the same document must create nothing. This is what
    `imported_id` buys, and it is the difference between a re-import being a
    no-op and a re-import doubling the catalog.
    """
    target = f"{world.prefix}-copy"
    document = _reid(_document(world), target)
    document.data_layer.databases[0].schemas[0].database_name = target

    try:
        mi.apply_import_model(document, replace=False)
        second = mi.apply_import_model(document, replace=False)

        assert sum(second["created"].values()) == 0, second["created"]
        assert second["skipped"]["databases"] == 1
        assert second["skipped"]["tables"] == 2
        assert second["skipped"]["columns"] == 3
        assert second["skipped"]["terms"] == 1
    finally:
        _cleanup(f"{world.prefix}-copy")


def test_importing_onto_the_source_catalog_adopts_it(world) -> None:
    """The YAML ids *are* the live ids here, so nothing should be created.

    This is the `n.id = imported_id` half of the match, and the reason a first
    import onto an existing catalog does not duplicate every row.
    """
    summary = mi.apply_import_model(_document(world), replace=False)
    assert sum(summary["created"].values()) == 0, summary["created"]


def test_reimport_updates_semantic_fk_join_path_selection(world) -> None:
    document = _document(world)
    document.semantic_layer.semantic_fks[0].use_in_join_paths = False

    mi.apply_import_model(document, replace=False)

    selected = store().query_read(
        select(s.column__semantic_fk.c.use_in_join_paths).where(
            s.column__semantic_fk.c.column_id == world.customer_ref,
            s.column__semantic_fk.c.attribute_id == world.attribute,
        )
    )
    assert selected == [{"use_in_join_paths": False}]


def test_an_adopted_row_is_stamped_so_the_next_import_is_faster(world) -> None:
    mi.apply_import_model(_document(world), replace=False)
    row = store().query_read(
        select(s.catalog_table.c.imported_id).where(
            s.catalog_table.c.id == world.orders
        )
    )[0]
    assert row["imported_id"] == world.orders


def test_nullability_survives_the_whole_round_trip(world) -> None:
    """Bug 3 again, end to end: export, import, re-export.

    The export path alone can look correct while the import path writes a value
    that reads back inverted; only a round trip catches that.
    """
    target = f"{world.prefix}-copy"
    document = _reid(_document(world), target)
    document.data_layer.databases[0].schemas[0].database_name = target

    try:
        mi.apply_import_model(document, replace=False)
        copied_id = store().query_read(
            select(s.catalog_database.c.id).where(s.catalog_database.c.name == target)
        )[0]["id"]

        reexported = mi.assemble_export_document(
            mi.fetch_export_rows([copied_id]),
            dialect_by_db_name={},
            sql_column_resolver=lambda sql, database_name: [],
        )
        columns = {
            column.name: column
            for schema in reexported.data_layer.databases[0].schemas
            for table in schema.tables
            if table.name == "orders"
            for column in table.columns
        }
        assert columns["id"].is_nullable is False
        assert columns["customer_id"].is_nullable is True
    finally:
        _cleanup(f"{world.prefix}-copy")


def test_an_unresolvable_reference_is_rejected(world) -> None:
    """A payload naming an id it does not carry must fail, not half-apply."""
    document = _document(world)
    document.data_layer.foreign_keys[0].target_column_id = "no-such-column"

    with pytest.raises(mi.ModelImportValidationError, match="foreign-key"):
        mi.apply_import_model(document, replace=False)


def test_a_failed_import_leaves_nothing_behind(world) -> None:
    """The whole import is one transaction — the simplification Phase 10 banked.

    A failure anywhere rolls back everything, so an import cannot leave a
    catalog with half its semantics on top.
    """
    target = f"{world.prefix}-copy"
    document = _reid(_document(world), target)
    document.data_layer.databases[0].schemas[0].database_name = target
    # A structural reference, not a `represents` entry: an unresolvable foreign
    # key endpoint is a corrupt document and still raises, whereas a term
    # representing a table outside the export is expected and now skipped.
    document.data_layer.foreign_keys[0].target_column_id = "no-such-column"

    try:
        with pytest.raises(mi.ModelImportValidationError):
            mi.apply_import_model(document, replace=False)

        assert (
            store().query_read(
                select(s.catalog_database.c.id).where(
                    s.catalog_database.c.name == target
                )
            )
            == []
        )
    finally:
        _cleanup(f"{world.prefix}-copy")


# --------------------------------------------------------------------------
# replace
# --------------------------------------------------------------------------


def test_replace_drops_a_term_the_payload_omits(world) -> None:
    document = _document(world)
    stale = _add(
        s.term,
        name=f"{world.prefix}-Stale",
        source=SEMANTIC_SOURCE,
    )
    _link(s.table__term, table_id=world.orders, term_id=stale)

    mi.apply_import_model(document, replace=True)

    assert store().query_read(select(s.term.c.id).where(s.term.c.id == stale)) == []
    assert store().query_read(select(s.term.c.id).where(s.term.c.id == world.term))


def test_a_cross_database_term_stays_importable(world) -> None:
    """A scoped export must be importable on its own.

    A Term can be represented by tables in more than one database. `_scoped_ids`
    drops the out-of-scope ones at export, so the document only references
    tables it carries; the importer is *also* tolerant of ids it cannot resolve
    (`_remap_optional`), so a document produced elsewhere still imports.

    Belt and braces, and deliberately so: the export half keeps documents
    self-contained, the import half stops one bad reference aborting a whole
    import. Either alone leaves a gap — before both, such an export raised
    ModelImportValidationError and could not be imported anywhere.
    """
    other_prefix = f"{world.prefix}-other"
    other_db = _add(s.catalog_database, name=other_prefix)
    other_schema = _add(s.catalog_schema, database_id=other_db, name="public")
    outside = _add(s.catalog_table, schema_id=other_schema, name="elsewhere")

    shared = _add(s.term, name=f"{world.prefix}-Shared", source=SEMANTIC_SOURCE)
    _link(s.table__term, table_id=world.orders, term_id=shared)
    _link(s.table__term, table_id=outside, term_id=shared)

    document = _document(world)
    represents = {term.id: term.represents for term in document.semantic_layer.terms}
    assert represents[shared] == [world.orders], (
        "the export carries only the table this document also carries"
    )
    assert outside not in represents[shared], (
        "the out-of-scope table is dropped, so the document imports anywhere"
    )

    mi.apply_import_model(document, replace=True)

    linked = {
        row["table_id"]
        for row in store().query_read(
            select(s.table__term.c.table_id).where(s.table__term.c.term_id == shared)
        )
    }
    assert world.orders in linked, "the in-scope table is represented"


def test_replace_keeps_a_term_that_left_this_databases_scope(world) -> None:
    """A term representing a table outside the import is not `replace`'s to drop.

    The same all-or-nothing rule the reads and the reset apply: it belongs to
    that other database too.
    """
    other_prefix = f"{world.prefix}-other"
    other_db = _add(s.catalog_database, name=other_prefix)
    other_schema = _add(s.catalog_schema, database_id=other_db, name="public")
    outside = _add(s.catalog_table, schema_id=other_schema, name="elsewhere")

    document = _document(world)

    # Created *after* the export, so the payload does not mention it at all.
    shared = _add(s.term, name=f"{world.prefix}-Shared", source=SEMANTIC_SOURCE)
    _link(s.table__term, table_id=world.orders, term_id=shared)
    _link(s.table__term, table_id=outside, term_id=shared)

    mi.apply_import_model(document, replace=True)

    assert store().query_read(select(s.term.c.id).where(s.term.c.id == shared))


def test_replace_leaves_the_catalog_alone(world) -> None:
    """`replace` is about semantics; a table the payload omits is not deleted."""
    extra = _add(s.catalog_table, schema_id=world.schema, name="untouched")
    document = _document(world)
    document.data_layer.databases[0].schemas[0].tables = [
        table
        for table in document.data_layer.databases[0].schemas[0].tables
        if table.name != "untouched"
    ]

    mi.apply_import_model(document, replace=True)

    assert store().query_read(
        select(s.catalog_table.c.id).where(s.catalog_table.c.id == extra)
    )


def test_an_import_cannot_duplicate_a_term_name(world) -> None:
    """A constraint the graph did not have, and a behaviour change.

    `term` is `UNIQUE(name, source)`, so importing a document whose term shares
    a name with an existing one raises rather than creating a duplicate.

    Left to surface: the constraint describes a genuine ambiguity between two
    terms, and swallowing it would leave a duplicate no read can choose
    between.
    """
    document = _reid(_document(world), f"{world.prefix}-copy")
    document.data_layer.databases[0].schemas[0].database_name = f"{world.prefix}-copy"
    # Same name as the term already in the store, but a foreign id.
    document.semantic_layer.terms[0].name = f"{world.prefix}-Order"

    try:
        with pytest.raises(Exception, match="uq_term_name_source|already exists"):
            mi.apply_import_model(document, replace=False)
    finally:
        _cleanup(f"{world.prefix}-copy")


# --------------------------------------------------------------------------
# #525 — replace=true applies edits to matched terms and column attributes
# --------------------------------------------------------------------------


def _term_row(term_id: str) -> dict:
    return store().query_read(
        select(s.term.c.name, s.term.c.description).where(s.term.c.id == term_id)
    )[0]


def _attribute_row(attr_id: str) -> dict:
    return store().query_read(
        select(
            s.column_attribute.c.name,
            s.column_attribute.c.description,
            s.column_attribute.c.term_name,
        ).where(s.column_attribute.c.id == attr_id)
    )[0]


def _edited(world: World, **term_edits):
    """Export, then edit the term and its attribute as a person would."""
    document = _document(world)
    term = document.semantic_layer.terms[0]
    for field, value in term_edits.items():
        setattr(term, field, value)
    term.columns_attributes[0].description = "the order's identifier, edited"
    return document


def test_replace_applies_edits_to_matched_terms_and_attributes(world) -> None:
    """The issue's reproduction: export, edit descriptions, import with replace."""
    summary = mi.apply_import_model(
        _edited(world, description="a customer's purchase, edited"), replace=True
    )

    assert _term_row(world.term)["description"] == "a customer's purchase, edited"
    assert (
        _attribute_row(world.attribute)["description"]
        == "the order's identifier, edited"
    )
    assert summary["updated"]["terms"] == 1
    assert summary["updated"]["column_attributes"] == 1
    assert summary["skipped"]["terms"] == 0
    assert summary["conflicts"] == []


def test_replace_keeps_certified_fields_and_reports_them(world) -> None:
    store().query_write(
        s.term.update()
        .where(s.term.c.id == world.term)
        .values(description_certified=True)
    )
    store().query_write(
        s.column_attribute.update()
        .where(s.column_attribute.c.id == world.attribute)
        .values(certified=True)
    )

    summary = mi.apply_import_model(
        _edited(world, description="overwritten?"), replace=True
    )

    assert _term_row(world.term)["description"] == "a purchase"
    assert _attribute_row(world.attribute)["description"] == "the identifier"
    reported = {(c["entity"], c["field"], c["reason"]) for c in summary["conflicts"]}
    assert reported == {
        ("term", "description", "certified"),
        ("column_attribute", "description", "certified"),
    }
    assert summary["updated"]["terms"] == 0


def test_replace_renames_a_term_and_its_attributes_follow(world) -> None:
    new_name = f"{world.prefix}-Purchase"

    mi.apply_import_model(_edited(world, name=new_name), replace=True)

    assert _term_row(world.term)["name"] == new_name
    assert _attribute_row(world.attribute)["term_name"] == new_name


def test_a_rename_onto_another_terms_name_is_reported_not_fatal(world) -> None:
    taken = f"{world.prefix}-Taken"
    _add(s.term, name=taken, source=SEMANTIC_SOURCE)

    summary = mi.apply_import_model(_edited(world, name=taken), replace=True)

    assert _term_row(world.term)["name"] == f"{world.prefix}-Order"
    assert ("term", "name", "name in use") in {
        (c["entity"], c["field"], c["reason"]) for c in summary["conflicts"]
    }


def test_an_additive_import_still_leaves_matched_rows_alone(world) -> None:
    summary = mi.apply_import_model(
        _edited(world, description="not applied without replace"), replace=False
    )

    assert _term_row(world.term)["description"] == "a purchase"
    assert summary["skipped"]["terms"] == 1
    assert summary["updated"]["terms"] == 0


def test_an_identical_replace_import_updates_nothing(world) -> None:
    summary = mi.apply_import_model(_document(world), replace=True)

    assert sum(summary["updated"].values()) == 0
    assert summary["skipped"]["terms"] == 1


def test_replace_queues_changed_rows_for_reembedding(world) -> None:
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    buffer = ImportEmbedBuffer()

    mi.apply_import_model(
        _edited(world, description="re-embed me"), replace=True, embed_buffer=buffer
    )

    assert {world.term, world.attribute} <= buffer.replaced_semantic_ids
    queued = {row["metadata"]["id"] for row in buffer.semantic_rows}
    assert world.term in queued


def _attribute_columns(attr_id: str) -> set[str]:
    return {
        row["column_id"]
        for row in store().query_read(
            select(s.column__has_attribute.c.column_id).where(
                s.column__has_attribute.c.attribute_id == attr_id
            )
        )
    }


def test_a_rename_alone_reembeds_the_terms_attributes(world: World) -> None:
    """The rename rewrites each attribute's term_name, which its vector embeds,
    so the attribute is re-embedded even when nothing else about it changed."""
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    document = _document(world)
    new_name = f"{world.prefix}-Purchase"
    document.semantic_layer.terms[0].name = new_name
    buffer = ImportEmbedBuffer()

    summary = mi.apply_import_model(document, replace=True, embed_buffer=buffer)

    assert _attribute_row(world.attribute)["term_name"] == new_name
    assert world.attribute in buffer.replaced_semantic_ids
    queued = {row["metadata"]["id"]: row for row in buffer.semantic_rows}
    assert world.attribute in queued
    assert summary["updated"]["column_attributes"] == 1


def test_a_rejected_rename_keeps_attributes_on_the_stored_name(world: World) -> None:
    """A certified name keeps its value, so the attributes must keep copying it:
    the Term's attribute list is matched through term_name."""
    from auto_ontology.dal.terms import fetch_column_attributes_by_term_id

    store().query_write(
        s.term.update().where(s.term.c.id == world.term).values(name_certified=True)
    )
    document = _document(world)
    document.semantic_layer.terms[0].name = f"{world.prefix}-Rejected"

    summary = mi.apply_import_model(document, replace=True)

    stored = f"{world.prefix}-Order"
    assert _term_row(world.term)["name"] == stored
    assert _attribute_row(world.attribute)["term_name"] == stored
    assert [a["id"] for a in fetch_column_attributes_by_term_id(world.term)] == [
        world.attribute
    ]
    assert ("term", "name", "certified") in {
        (c["entity"], c["field"], c["reason"]) for c in summary["conflicts"]
    }


def test_moving_an_attribute_replaces_its_column_link(world: World) -> None:
    document = _document(world)
    document.semantic_layer.terms[0].columns_attributes[
        0
    ].column_id = world.customer_ref

    mi.apply_import_model(document, replace=True)
    again = mi.apply_import_model(document, replace=True)

    assert _attribute_columns(world.attribute) == {world.customer_ref}
    assert _attribute_row(world.attribute)["term_name"] == f"{world.prefix}-Order"
    assert again["updated"]["column_attributes"] == 0


def _shared_attribute_document(world: World) -> AutoOntologyModelDocument:
    """The attribute linked to orders.id and orders.customer_id, declared once
    per column, the stored source (orders.id) first and the other last."""
    _link(
        s.column__has_attribute,
        column_id=world.customer_ref,
        attribute_id=world.attribute,
    )
    document = _document(world)
    declarations = document.semantic_layer.terms[0].columns_attributes
    order = {world.order_id: 0, world.customer_ref: 1}
    declarations.sort(key=lambda declaration: order[declaration.column_id])
    assert [d.column_id for d in declarations] == [world.order_id, world.customer_ref]
    return document


def test_a_shared_attribute_keeps_every_declared_link(world: World) -> None:
    """An unchanged export of an attribute on two columns re-imports as is:
    neither link is dropped, and nothing counts as updated or re-embedded."""
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    document = _shared_attribute_document(world)
    buffer = ImportEmbedBuffer()

    summary = mi.apply_import_model(document, replace=True, embed_buffer=buffer)

    assert _attribute_columns(world.attribute) == {world.order_id, world.customer_ref}
    stored_source = store().query_read(
        select(s.column_attribute.c.source_column).where(
            s.column_attribute.c.id == world.attribute
        )
    )[0]["source_column"]
    assert stored_source == "id"
    assert summary["updated"]["column_attributes"] == 0
    assert world.attribute not in buffer.replaced_semantic_ids


def test_every_declared_column_is_linked(world: World) -> None:
    document = _shared_attribute_document(world)
    store().query_write(
        s.column__has_attribute.delete().where(
            s.column__has_attribute.c.column_id == world.customer_ref
        )
    )

    summary = mi.apply_import_model(document, replace=True)

    assert _attribute_columns(world.attribute) == {world.order_id, world.customer_ref}
    assert summary["updated"]["column_attributes"] == 1


def test_a_link_the_document_drops_is_removed(world: World) -> None:
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    document = _shared_attribute_document(world)
    declarations = document.semantic_layer.terms[0].columns_attributes
    del declarations[1]
    buffer = ImportEmbedBuffer()

    summary = mi.apply_import_model(document, replace=True, embed_buffer=buffer)

    assert _attribute_columns(world.attribute) == {world.order_id}
    assert summary["updated"]["column_attributes"] == 1
    # The vectors follow the links, so a removed link re-embeds.
    assert world.attribute in buffer.replaced_semantic_ids


def test_a_scoped_import_keeps_links_to_other_databases(world: World) -> None:
    """The document describes only its own database's columns, so a shared
    attribute's link into another database is not the import's to remove."""
    other_db = _add(s.catalog_database, name=f"{world.prefix}-other")
    other_schema = _add(s.catalog_schema, database_id=other_db, name="public")
    other_table = _add(s.catalog_table, schema_id=other_schema, name="returns")
    other_column = _add(
        s.catalog_column,
        table_id=other_table,
        name="order_id",
        data_type="integer",
        ordinal_position=1,
        is_nullable=True,
    )
    _link(s.column__has_attribute, column_id=other_column, attribute_id=world.attribute)
    document = _document(world)

    summary = mi.apply_import_model(document, replace=True)

    assert _attribute_columns(world.attribute) == {world.order_id, other_column}
    assert summary["updated"]["column_attributes"] == 0


def test_a_scoped_import_keeps_an_out_of_scope_attribute_source(
    world: World,
) -> None:
    """A retained external link remains the shared attribute's merge identity."""
    other_db = _add(s.catalog_database, name=f"{world.prefix}-other")
    other_schema = _add(s.catalog_schema, database_id=other_db, name="public")
    other_table = _add(s.catalog_table, schema_id=other_schema, name="returns")
    other_column = _add(
        s.catalog_column,
        table_id=other_table,
        name="return_id",
        data_type="integer",
        ordinal_position=1,
        is_nullable=False,
    )
    _link(s.column__has_attribute, column_id=other_column, attribute_id=world.attribute)
    store().query_write(
        s.column_attribute.update()
        .where(s.column_attribute.c.id == world.attribute)
        .values(source_column="return_id", table_id=other_table)
    )
    document = _document(world)

    summary = mi.apply_import_model(document, replace=True)

    row = store().query_read(
        select(
            s.column_attribute.c.source_column,
            s.column_attribute.c.table_id,
        ).where(s.column_attribute.c.id == world.attribute)
    )[0]
    assert _attribute_columns(world.attribute) == {world.order_id, other_column}
    assert (row["source_column"], row["table_id"]) == ("return_id", other_table)
    assert summary["updated"]["column_attributes"] == 0


def _other_database_column(world: World) -> tuple[str, str]:
    """A table and column in a second database, which the world's Term also
    represents. Named under the world's prefix so the fixture cleans it up."""
    other_db = _add(s.catalog_database, name=f"{world.prefix}-other")
    other_schema = _add(s.catalog_schema, database_id=other_db, name="sales")
    other_table = _add(s.catalog_table, schema_id=other_schema, name="returns")
    other_column = _add(
        s.catalog_column,
        table_id=other_table,
        name="order_id",
        data_type="integer",
        ordinal_position=1,
        is_nullable=True,
    )
    return other_table, other_column


def _queued(buffer, live_id: str) -> list[dict]:
    return [r for r in buffer.semantic_rows if r["metadata"].get("id") == live_id]


def test_a_shared_terms_vector_is_rebuilt_in_every_database(world: World) -> None:
    """The flush deletes a replaced Term's vectors by id, which removes the
    copy in every database it represents, so each copy must be rebuilt."""
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    other_table, _ = _other_database_column(world)
    _link(s.table__term, table_id=other_table, term_id=world.term)
    document = _document(world)
    document.semantic_layer.terms[0].description = "an order a customer placed"
    buffer = ImportEmbedBuffer()

    mi.apply_import_model(document, replace=True, embed_buffer=buffer)

    assert world.term in buffer.replaced_semantic_ids
    assert {r["metadata"]["database_name"] for r in _queued(buffer, world.term)} == {
        world.prefix,
        f"{world.prefix}-other",
    }


def test_a_rename_reembeds_attributes_outside_the_document(world: World) -> None:
    """A database-scoped document leaves out the shared Term's attribute in
    the other database, but the rename rewrote its term_name too."""
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    other_table, other_column = _other_database_column(world)
    outside = _add(
        s.column_attribute,
        name=f"{world.prefix}-returned-order",
        description="the returned order",
        source_column="order_id",
        term_name=f"{world.prefix}-Order",
        table_id=other_table,
    )
    _link(s.column__has_attribute, column_id=other_column, attribute_id=outside)
    _link(s.column_attribute__term, attribute_id=outside, term_id=world.term)
    document = _document(world)
    new_name = f"{world.prefix}-Purchase"
    document.semantic_layer.terms[0].name = new_name
    buffer = ImportEmbedBuffer()

    mi.apply_import_model(document, replace=True, embed_buffer=buffer)

    assert outside in buffer.replaced_semantic_ids
    rows = _queued(buffer, outside)
    assert rows and all(new_name in r["text"] for r in rows)
    assert {r["metadata"]["database_name"] for r in rows} == {f"{world.prefix}-other"}


def test_a_rename_reembeds_the_terms_sql_attributes(world: World) -> None:
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer
    from auto_ontology.server.model_interchange.schemas import ModelSqlAttribute

    document = _document(world)
    document.semantic_layer.sql_attributes.manual.append(
        ModelSqlAttribute(
            id=f"{world.prefix}-order-count",
            name=f"{world.prefix}-order-count",
            description="orders placed",
            sql="SELECT COUNT(*) FROM public.orders",
            term_id=document.semantic_layer.terms[0].id,
        )
    )
    mi.apply_import_model(document, replace=True)
    sql_attr = store().query_read(
        select(s.sql_attribute.c.id).where(
            s.sql_attribute.c.name == f"{world.prefix}-order-count"
        )
    )[0]["id"]
    new_name = f"{world.prefix}-Purchase"
    document.semantic_layer.terms[0].name = new_name
    buffer = ImportEmbedBuffer()

    mi.apply_import_model(document, replace=True, embed_buffer=buffer)

    assert sql_attr in buffer.replaced_semantic_ids
    rows = _queued(buffer, sql_attr)
    assert len(rows) == 1 and f"term: {new_name}" in rows[0]["text"]


def test_a_move_to_a_column_named_like_the_old_one_replaces_the_link(
    world: World,
) -> None:
    """The document gives the new column the old one's name, so source_column
    doesn't change; the live column ids still decide which link goes."""
    document = _document(world)
    document.semantic_layer.terms[0].columns_attributes[
        0
    ].column_id = world.customer_ref
    for database in document.data_layer.databases:
        for schema in database.schemas:
            for table in schema.tables:
                for column in table.columns:
                    if column.id == world.customer_ref:
                        column.name = "id"

    mi.apply_import_model(document, replace=True)

    assert _attribute_columns(world.attribute) == {world.customer_ref}


def test_a_created_sql_attribute_embeds_the_name_the_term_kept(world: World) -> None:
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer
    from auto_ontology.server.model_interchange.schemas import ModelSqlAttribute

    store().query_write(
        s.term.update().where(s.term.c.id == world.term).values(name_certified=True)
    )
    document = _document(world)
    document.semantic_layer.terms[0].name = f"{world.prefix}-Rejected"
    document.semantic_layer.sql_attributes.manual.append(
        ModelSqlAttribute(
            id=f"{world.prefix}-order-count",
            name=f"{world.prefix}-order-count",
            sql="SELECT COUNT(*) FROM public.orders",
            term_id=document.semantic_layer.terms[0].id,
        )
    )
    buffer = ImportEmbedBuffer()

    mi.apply_import_model(document, replace=True, embed_buffer=buffer)

    texts = [
        r["text"] for r in buffer.semantic_rows if r["text"].startswith("sql_attribute")
    ]
    assert texts and all(f"term: {world.prefix}-Order," in t for t in texts)


def test_a_term_moved_to_another_database_is_rebuilt_there(world: World) -> None:
    """The vectors follow the representation the import commits, not the one
    the Term had when its description changed."""
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    other_table, _ = _other_database_column(world)
    other_db = store().query_read(
        select(s.catalog_database.c.id).where(
            s.catalog_database.c.name == f"{world.prefix}-other"
        )
    )[0]["id"]
    rows = mi.fetch_export_rows([world.database, other_db])
    document = mi.assemble_export_document(
        rows,
        dialect_by_db_name={
            world.prefix: "postgres",
            f"{world.prefix}-other": "postgres",
        },
        sql_column_resolver=lambda sql, database_name: [],
    )
    term = document.semantic_layer.terms[0]
    term.represents = [other_table]
    term.description = "a returned order"
    buffer = ImportEmbedBuffer()

    mi.apply_import_model(document, replace=True, embed_buffer=buffer)

    represented = {
        row["table_id"]
        for row in store().query_read(
            select(s.table__term.c.table_id).where(
                s.table__term.c.term_id == world.term
            )
        )
    }
    assert represented == {other_table}
    assert world.term in buffer.replaced_semantic_ids
    assert {r["metadata"]["database_name"] for r in _queued(buffer, world.term)} == {
        f"{world.prefix}-other"
    }


def test_a_rename_rebuilds_an_attribute_in_each_of_its_databases(world: World) -> None:
    """One attribute with columns in two databases has a vector in each; a
    scoped rename must rebuild both, since the flush deletes by id."""
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    _, other_column = _other_database_column(world)
    _link(s.column__has_attribute, column_id=other_column, attribute_id=world.attribute)
    document = _document(world)
    new_name = f"{world.prefix}-Purchase"
    document.semantic_layer.terms[0].name = new_name
    buffer = ImportEmbedBuffer()

    mi.apply_import_model(document, replace=True, embed_buffer=buffer)

    rows = _queued(buffer, world.attribute)
    assert world.attribute in buffer.replaced_semantic_ids
    assert {r["metadata"]["database_name"] for r in rows} == {
        world.prefix,
        f"{world.prefix}-other",
    }
    assert all(new_name in r["text"] for r in rows)


def test_a_term_leaving_a_database_is_reembedded(world: World) -> None:
    """Only the representation changes, but the Term's vector in the database
    it left must go, so the move alone re-embeds it and counts as an update."""
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer
    from auto_ontology.server.model_interchange.schemas import ModelSqlAttribute

    other_table, _ = _other_database_column(world)
    _link(s.table__term, table_id=other_table, term_id=world.term)
    other_db = store().query_read(
        select(s.catalog_database.c.id).where(
            s.catalog_database.c.name == f"{world.prefix}-other"
        )
    )[0]["id"]
    rows = mi.fetch_export_rows([world.database, other_db])
    document = mi.assemble_export_document(
        rows,
        dialect_by_db_name={
            world.prefix: "postgres",
            f"{world.prefix}-other": "postgres",
        },
        sql_column_resolver=lambda sql, database_name: [],
    )
    document.semantic_layer.terms[0].represents = [world.orders]
    document.semantic_layer.sql_attributes.manual.append(
        ModelSqlAttribute(
            id=f"{world.prefix}-order-count",
            name=f"{world.prefix}-order-count",
            sql="SELECT COUNT(*) FROM public.orders",
            term_id=document.semantic_layer.terms[0].id,
        )
    )
    mi.apply_import_model(document, replace=False)
    sql_attr = store().query_read(
        select(s.sql_attribute.c.id).where(
            s.sql_attribute.c.name == f"{world.prefix}-order-count"
        )
    )[0]["id"]
    _link(s.table__term, table_id=other_table, term_id=world.term)
    buffer = ImportEmbedBuffer()

    summary = mi.apply_import_model(document, replace=True, embed_buffer=buffer)

    assert summary["updated"]["terms"] == 1
    assert world.term in buffer.replaced_semantic_ids
    # The SqlAttribute is placed by its Term's databases, so it moves too.
    assert sql_attr in buffer.replaced_semantic_ids
    assert {r["metadata"]["database_name"] for r in _queued(buffer, sql_attr)} == {
        world.prefix
    }
    assert {r["metadata"]["database_name"] for r in _queued(buffer, world.term)} == {
        world.prefix
    }

    again = ImportEmbedBuffer()
    repeat = mi.apply_import_model(document, replace=True, embed_buffer=again)
    assert world.term not in again.replaced_semantic_ids
    assert repeat["updated"]["terms"] == 0


def test_an_entity_with_no_buildable_vector_keeps_its_old_one(world: World) -> None:
    """An attribute with no name builds no vector; replacing would delete its
    old one and write nothing."""
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    store().query_write(
        s.column_attribute.update()
        .where(s.column_attribute.c.id == world.attribute)
        .values(name="")
    )
    document = _document(world)
    document.semantic_layer.terms[0].name = f"{world.prefix}-Purchase"
    buffer = ImportEmbedBuffer()

    mi.apply_import_model(document, replace=True, embed_buffer=buffer)

    assert world.term in buffer.replaced_semantic_ids
    assert world.attribute not in buffer.replaced_semantic_ids


# --------------------------------------------------------------------------
# Reference ontologies
# --------------------------------------------------------------------------
#
# A reference ontology is a named, versioned list of terms and attributes that
# belong to no table. It arrives as its own section of the same document and is
# written in the same transaction as the rest of it.


def _reference_terms() -> list[dict]:
    return [
        {
            "id": "acme.LegalEntity",
            "name": "Legal Entity",
            "description": "A person or organisation that can enter a contract.",
            "synonyms": ["Counterparty", "Customer"],
            "attributes": [
                {
                    "id": "acme.LegalName",
                    "name": "Legal Name",
                    "description": "The registered name.",
                    "datatype": "text",
                    "required": True,
                },
                {"id": "acme.TaxId", "name": "Tax Id", "datatype": "text"},
            ],
        },
        {
            "id": "acme.Contract",
            "name": "Contract",
            "description": "An agreement between legal entities.",
            "attributes": [
                {"id": "acme.ContractDate", "name": "Contract Date", "datatype": "date"}
            ],
        },
    ]


def _reference_document(
    name: str,
    *,
    version: str = "1.0.0",
    terms: list[dict] | None = None,
) -> AutoOntologyModelDocument:
    return AutoOntologyModelDocument.model_validate(
        {
            "reference_ontology": {
                "name": name,
                "version": version,
                "description": "Acme's core business vocabulary",
                "terms": _reference_terms() if terms is None else terms,
            }
        }
    )


@pytest.fixture
def reference():
    """A unique ontology name prefix, and every ontology under it removed after."""
    prefix = f"ref-{uuid.uuid4().hex[:8]}"
    yield prefix
    store().query_write(
        s.reference_ontology.delete().where(
            s.reference_ontology.c.name.like(f"{prefix}%")
        )
    )


def _stored_terms(name: str) -> dict[str, dict]:
    """The stored terms of one ontology, keyed by the id the document gave them."""
    from auto_ontology.dal import reference_ontologies as ro

    ontology = ro.fetch_reference_ontology(name)
    assert ontology is not None, f"no reference ontology called {name!r}"
    return {
        term["imported_id"]: term for term in ro.fetch_reference_terms(ontology["id"])
    }


def _attributes(term: dict) -> dict[str, dict]:
    return {attribute["imported_id"]: attribute for attribute in term["attributes"]}


def _ontology_exists(name: str) -> bool:
    from auto_ontology.dal import reference_ontologies as ro

    return ro.fetch_reference_ontology(name) is not None


def test_importing_a_reference_ontology_creates_its_terms_and_attributes(
    reference: str,
) -> None:
    from auto_ontology.dal import reference_ontologies as ro

    summary = mi.apply_import_model(_reference_document(reference), replace=False)

    assert summary["created"]["reference_terms"] == 2
    assert summary["created"]["reference_attributes"] == 3
    assert summary["reference_ontology"] == {
        "name": reference,
        "version": "1.0.0",
        "created": True,
        "removed": {"reference_terms": 0, "reference_attributes": 0},
        "removed_certified_matches": [],
    }

    ontology = ro.fetch_reference_ontology(reference)
    assert ontology is not None
    assert ontology["version"] == "1.0.0"
    assert ontology["description"] == "Acme's core business vocabulary"
    assert reference in {row["name"] for row in ro.list_reference_ontologies()}

    terms = _stored_terms(reference)
    assert set(terms) == {"acme.LegalEntity", "acme.Contract"}
    legal_entity = terms["acme.LegalEntity"]
    assert legal_entity["name"] == "Legal Entity"
    assert legal_entity["synonyms"] == ["Counterparty", "Customer"]
    attributes = _attributes(legal_entity)
    assert set(attributes) == {"acme.LegalName", "acme.TaxId"}
    assert attributes["acme.LegalName"]["name"] == "Legal Name"
    assert attributes["acme.LegalName"]["description"] == "The registered name."
    assert attributes["acme.LegalName"]["datatype"] == "text"
    assert attributes["acme.LegalName"]["required"] is True
    # An attribute that does not say is not required.
    assert attributes["acme.TaxId"]["required"] is False
    assert set(_attributes(terms["acme.Contract"])) == {"acme.ContractDate"}


def test_importing_a_reference_ontology_twice_changes_nothing(reference: str) -> None:
    """The ids in the document find the rows the first import made.

    So the second import creates nothing, updates nothing, and every row keeps
    the id it was given the first time.
    """
    document = _reference_document(reference)
    mi.apply_import_model(document, replace=True)
    before = _stored_terms(reference)

    second = mi.apply_import_model(document, replace=True)

    assert second["created"]["reference_terms"] == 0
    assert second["created"]["reference_attributes"] == 0
    assert second["updated"]["reference_terms"] == 0
    assert second["updated"]["reference_attributes"] == 0
    assert second["skipped"]["reference_terms"] == 2
    assert second["skipped"]["reference_attributes"] == 3
    assert second["reference_ontology"]["created"] is False
    after = _stored_terms(reference)
    assert {key: term["id"] for key, term in after.items()} == {
        key: term["id"] for key, term in before.items()
    }
    assert {
        attribute["imported_id"]: attribute["id"]
        for term in after.values()
        for attribute in term["attributes"]
    } == {
        attribute["imported_id"]: attribute["id"]
        for term in before.values()
        for attribute in term["attributes"]
    }


def test_a_clash_inside_the_reference_ontology_writes_nothing(
    world: World, reference: str
) -> None:
    """A refused reference ontology takes the rest of the document with it."""
    target = f"{world.prefix}-copy"
    document = _reid(_document(world), target)
    document.data_layer.databases[0].schemas[0].database_name = target
    terms = _reference_terms()
    terms[1]["id"] = "acme.LegalEntity"
    document.reference_ontology = _reference_document(
        reference, terms=terms
    ).reference_ontology

    try:
        with pytest.raises(mi.ModelImportValidationError, match="acme.LegalEntity"):
            mi.apply_import_model(document, replace=False)

        assert not _ontology_exists(reference)
        assert (
            store().query_read(
                select(s.catalog_database.c.id).where(
                    s.catalog_database.c.name == target
                )
            )
            == []
        )
    finally:
        _cleanup(target)


def test_a_document_that_fails_part_way_leaves_no_reference_ontology(
    world: World, reference: str
) -> None:
    """One transaction: a database model that fails takes the ontology back out."""
    target = f"{world.prefix}-copy"
    document = _reid(_document(world), target)
    document.data_layer.databases[0].schemas[0].database_name = target
    document.data_layer.foreign_keys[0].target_column_id = "no-such-column"
    document.reference_ontology = _reference_document(reference).reference_ontology

    try:
        with pytest.raises(mi.ModelImportValidationError, match="foreign-key"):
            mi.apply_import_model(document, replace=False)

        assert not _ontology_exists(reference)
    finally:
        _cleanup(target)


def test_a_failed_reimport_keeps_the_previous_version(
    world: World, reference: str
) -> None:
    mi.apply_import_model(_reference_document(reference), replace=False)
    target = f"{world.prefix}-copy"
    document = _reid(_document(world), target)
    document.data_layer.databases[0].schemas[0].database_name = target
    document.data_layer.foreign_keys[0].target_column_id = "no-such-column"
    terms = _reference_terms()
    terms[0]["name"] = "Legal Party"
    document.reference_ontology = _reference_document(
        reference, version="2.0.0", terms=terms[:1]
    ).reference_ontology

    try:
        with pytest.raises(mi.ModelImportValidationError):
            mi.apply_import_model(document, replace=True)
    finally:
        _cleanup(target)

    from auto_ontology.dal import reference_ontologies as ro

    assert ro.fetch_reference_ontology(reference)["version"] == "1.0.0"
    terms_after = _stored_terms(reference)
    assert set(terms_after) == {"acme.LegalEntity", "acme.Contract"}
    assert terms_after["acme.LegalEntity"]["name"] == "Legal Entity"


def test_two_reference_ontologies_can_each_hold_a_customer(reference: str) -> None:
    """Names and ids are unique inside one ontology, not across them."""
    terms = [{"id": "x.Customer", "name": "Customer", "attributes": []}]
    terms[0]["attributes"] = [{"id": "x.Name", "name": "Name"}]
    first, second = f"{reference}-crm", f"{reference}-billing"

    mi.apply_import_model(_reference_document(first, terms=terms), replace=True)
    summary = mi.apply_import_model(
        _reference_document(second, terms=terms), replace=True
    )

    assert summary["created"]["reference_terms"] == 1
    assert summary["created"]["reference_attributes"] == 1
    in_first = _stored_terms(first)["x.Customer"]
    in_second = _stored_terms(second)["x.Customer"]
    assert in_first["name"] == in_second["name"] == "Customer"
    assert in_first["id"] != in_second["id"]
    assert (
        _attributes(in_first)["x.Name"]["id"] != _attributes(in_second)["x.Name"]["id"]
    )


def test_reference_terms_stay_out_of_the_glossary_search_and_export(
    world: World, reference: str
) -> None:
    """Reference terms belong to no table, so nothing that lists terms sees them.

    Not the term list or its count, not global search, not the model export, and
    no vector is queued for the agent's retrieval.
    """
    from auto_ontology.dal import search, terms as terms_dal
    from auto_ontology.server.model_interchange import service
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    unique = f"{reference}zq"
    reference_terms = _reference_terms()
    reference_terms[0]["name"] = f"{unique} Legal Entity"
    reference_terms[0]["synonyms"] = [f"{unique}alias"]
    reference_terms[0]["attributes"][0]["name"] = f"{unique} Legal Name"
    buffer = ImportEmbedBuffer()

    mi.apply_import_model(
        _reference_document(reference, terms=reference_terms),
        replace=False,
        embed_buffer=buffer,
    )

    assert buffer.semantic_rows == []
    assert buffer.data_rows == []
    assert buffer.replaced_semantic_ids == set()
    assert terms_dal.fetch_all_terms(search=unique) == []
    assert terms_dal.count_terms(search=unique) == 0
    assert (
        search.fetch_global_search(
            search.search_tokens(unique),
            set(search.SEARCH_OBJECT_TYPES),
            include_description=True,
            synonym_tokens=search.synonym_word_tokens(f"{unique}alias"),
        )
        == []
    )

    exported = mi.assemble_export_document(
        mi.fetch_export_rows([]),
        dialect_by_db_name={},
        sql_column_resolver=lambda sql, database_name: [],
    )
    assert exported.reference_ontology is None
    assert unique not in service._dump_yaml(exported)
    assert "reference_ontology" not in service._dump_yaml(_document(world))


def test_a_document_can_carry_a_database_model_and_a_reference_ontology(
    world: World, reference: str
) -> None:
    target = f"{world.prefix}-copy"
    document = _reid(_document(world), target)
    document.data_layer.databases[0].schemas[0].database_name = target
    document.reference_ontology = _reference_document(reference).reference_ontology

    try:
        summary = mi.apply_import_model(document, replace=True)

        assert summary["created"]["databases"] == 1
        assert summary["created"]["terms"] == 1
        assert summary["created"]["column_attributes"] == 1
        assert summary["created"]["reference_terms"] == 2
        assert summary["created"]["reference_attributes"] == 3
        assert set(_stored_terms(reference)) == {"acme.LegalEntity", "acme.Contract"}
    finally:
        _cleanup(target)


def test_a_reference_only_replace_leaves_the_database_model_alone(
    world: World, reference: str
) -> None:
    """``replace`` removes what the document's own scope no longer holds.

    A document that carries no database has no database scope, so a replacing
    import of a reference ontology alone cannot remove any term or attribute.
    """
    mi.apply_import_model(_reference_document(reference), replace=True)

    assert store().query_read(select(s.term.c.id).where(s.term.c.id == world.term))
    assert store().query_read(
        select(s.column_attribute.c.id).where(
            s.column_attribute.c.id == world.attribute
        )
    )


def test_a_database_only_replace_leaves_reference_ontologies_alone(
    world: World, reference: str
) -> None:
    mi.apply_import_model(_reference_document(reference), replace=False)

    mi.apply_import_model(_document(world), replace=True)

    assert set(_stored_terms(reference)) == {"acme.LegalEntity", "acme.Contract"}


def _second_version() -> list[dict]:
    """Version two: one term changed, one gone, one new; one attribute changed."""
    terms = _reference_terms()
    legal_entity = terms[0]
    legal_entity["name"] = "Legal Party"
    legal_entity["description"] = "Anyone who can sign."
    legal_entity["synonyms"] = ["Party"]
    legal_entity["attributes"][1]["datatype"] = "varchar"
    invoice = {
        "id": "acme.Invoice",
        "name": "Invoice",
        "attributes": [{"id": "acme.InvoiceTotal", "name": "Invoice Total"}],
    }
    return [legal_entity, invoice]


def test_a_new_version_under_replace_updates_adds_and_removes(
    reference: str,
) -> None:
    from auto_ontology.dal import reference_ontologies as ro

    mi.apply_import_model(_reference_document(reference), replace=True)
    before = _stored_terms(reference)

    summary = mi.apply_import_model(
        _reference_document(reference, version="2.0.0", terms=_second_version()),
        replace=True,
    )

    assert summary["created"]["reference_terms"] == 1
    assert summary["updated"]["reference_terms"] == 1
    assert summary["skipped"]["reference_terms"] == 0
    assert summary["created"]["reference_attributes"] == 1
    assert summary["updated"]["reference_attributes"] == 1
    assert summary["skipped"]["reference_attributes"] == 1
    assert summary["reference_ontology"] == {
        "name": reference,
        "version": "2.0.0",
        "created": False,
        "removed": {"reference_terms": 1, "reference_attributes": 1},
        "removed_certified_matches": [],
    }

    assert ro.fetch_reference_ontology(reference)["version"] == "2.0.0"
    after = _stored_terms(reference)
    assert set(after) == {"acme.LegalEntity", "acme.Invoice"}
    legal_entity = after["acme.LegalEntity"]
    assert legal_entity["id"] == before["acme.LegalEntity"]["id"]
    assert legal_entity["name"] == "Legal Party"
    assert legal_entity["description"] == "Anyone who can sign."
    assert legal_entity["synonyms"] == ["Party"]
    assert _attributes(legal_entity)["acme.TaxId"]["datatype"] == "varchar"


def test_a_new_version_without_replace_only_adds(reference: str) -> None:
    """Without replace the import adds terms and attributes and changes nothing.

    An import without replace needs no edit permission, so it must not be a way
    to rewrite a reference ontology: the version, the description and every
    term and attribute already stored stay as they are, counted as skipped.
    """
    from auto_ontology.dal import reference_ontologies as ro

    mi.apply_import_model(_reference_document(reference), replace=False)
    before = _stored_terms(reference)
    second = _second_version()
    second[1]["attributes"].append({"id": "acme.InvoiceDate", "name": "Invoice Date"})
    # A new attribute on a term that is already stored is added to it.
    second[0]["attributes"].append({"id": "acme.Lei", "name": "LEI"})

    summary = mi.apply_import_model(
        _reference_document(reference, version="2.0.0", terms=second),
        replace=False,
    )

    assert summary["created"]["reference_terms"] == 1
    assert summary["created"]["reference_attributes"] == 3
    assert summary["updated"]["reference_terms"] == 0
    assert summary["updated"]["reference_attributes"] == 0
    assert summary["skipped"]["reference_terms"] == 1
    assert summary["skipped"]["reference_attributes"] == 2
    assert summary["reference_ontology"]["removed"] == {
        "reference_terms": 0,
        "reference_attributes": 0,
    }
    ontology = ro.fetch_reference_ontology(reference)
    assert ontology["version"] == "1.0.0"
    assert ontology["description"] == "Acme's core business vocabulary"
    after = _stored_terms(reference)
    assert set(after) == {"acme.LegalEntity", "acme.Contract", "acme.Invoice"}
    legal_entity = after["acme.LegalEntity"]
    assert legal_entity == {
        **before["acme.LegalEntity"],
        "attributes": legal_entity["attributes"],
    }
    assert legal_entity["name"] == "Legal Entity"
    assert legal_entity["synonyms"] == ["Counterparty", "Customer"]
    attributes = _attributes(legal_entity)
    assert set(attributes) == {"acme.LegalName", "acme.TaxId", "acme.Lei"}
    assert attributes["acme.TaxId"]["datatype"] == "text"
    assert set(_attributes(after["acme.Contract"])) == {"acme.ContractDate"}
    assert set(_attributes(after["acme.Invoice"])) == {
        "acme.InvoiceTotal",
        "acme.InvoiceDate",
    }


def test_without_replace_a_new_attribute_cannot_take_a_kept_attributes_name(
    reference: str,
) -> None:
    mi.apply_import_model(_reference_document(reference), replace=False)
    terms = _reference_terms()
    terms[0]["attributes"] = [{"id": "acme.RegisteredName", "name": "Legal Name"}]

    with pytest.raises(mi.ModelImportValidationError, match="Legal Name"):
        mi.apply_import_model(
            _reference_document(reference, terms=terms), replace=False
        )


def _revision(name: str) -> int:
    from auto_ontology.dal import reference_ontologies as ro

    return ro.fetch_reference_ontology(name)["revision"]


def test_the_revision_moves_only_when_the_ontology_changes(reference: str) -> None:
    """The match step checks a term again once the revision has moved on."""
    mi.apply_import_model(_reference_document(reference), replace=True)
    first = _revision(reference)

    mi.apply_import_model(_reference_document(reference), replace=True)
    mi.apply_import_model(_reference_document(reference), replace=False)
    assert _revision(reference) == first

    mi.apply_import_model(_reference_document(reference, version="1.0.1"), replace=True)
    assert _revision(reference) == first + 1

    mi.apply_import_model(
        _reference_document(reference, terms=_second_version()), replace=True
    )
    assert _revision(reference) == first + 2

    terms = _second_version() + [{"id": "acme.Payment", "name": "Payment"}]
    mi.apply_import_model(_reference_document(reference, terms=terms), replace=False)
    assert _revision(reference) == first + 3


def _required_flipped() -> list[dict]:
    """The first version with only the attributes' ``required`` turned around."""
    terms = _reference_terms()
    terms[0]["attributes"][0]["required"] = False
    terms[0]["attributes"][1]["required"] = True
    return terms


def test_a_new_version_under_replace_updates_required(reference: str) -> None:
    """``required`` is updated like any other field of an attribute.

    It says nothing about what the attribute means, so a change to it alone
    leaves the revision where it was, and queues nothing for embedding: no
    term is checked again and nothing is re-embedded.
    """
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    mi.apply_import_model(_reference_document(reference), replace=True)
    before = _attributes(_stored_terms(reference)["acme.LegalEntity"])
    revision = _revision(reference)
    buffer = ImportEmbedBuffer()

    summary = mi.apply_import_model(
        _reference_document(reference, terms=_required_flipped()),
        replace=True,
        embed_buffer=buffer,
    )

    assert summary["updated"]["reference_attributes"] == 2
    assert summary["skipped"]["reference_attributes"] == 1
    assert summary["updated"]["reference_terms"] == 0
    after = _attributes(_stored_terms(reference)["acme.LegalEntity"])
    assert after["acme.LegalName"]["required"] is False
    assert after["acme.TaxId"]["required"] is True
    assert {key: row["id"] for key, row in after.items()} == {
        key: row["id"] for key, row in before.items()
    }
    assert _revision(reference) == revision
    assert buffer.reference_rows == []
    assert buffer.reference_ontology_ids == set()
    assert buffer.replaced_semantic_ids == set()


def test_a_new_version_without_replace_keeps_required(reference: str) -> None:
    mi.apply_import_model(_reference_document(reference), replace=False)

    summary = mi.apply_import_model(
        _reference_document(reference, terms=_required_flipped()), replace=False
    )

    assert summary["updated"]["reference_attributes"] == 0
    assert summary["skipped"]["reference_attributes"] == 3
    attributes = _attributes(_stored_terms(reference)["acme.LegalEntity"])
    assert attributes["acme.LegalName"]["required"] is True
    assert attributes["acme.TaxId"]["required"] is False


@pytest.mark.parametrize("replace", [True, False])
def test_an_attribute_dropped_from_a_term_follows_replace(
    reference: str, replace: bool
) -> None:
    mi.apply_import_model(_reference_document(reference), replace=False)
    terms = _reference_terms()
    terms[0]["attributes"] = terms[0]["attributes"][:1]

    summary = mi.apply_import_model(
        _reference_document(reference, terms=terms), replace=replace
    )

    kept = set(_attributes(_stored_terms(reference)["acme.LegalEntity"]))
    if replace:
        assert kept == {"acme.LegalName"}
        assert summary["reference_ontology"]["removed"]["reference_attributes"] == 1
    else:
        assert kept == {"acme.LegalName", "acme.TaxId"}
        assert summary["reference_ontology"]["removed"]["reference_attributes"] == 0


def test_two_terms_can_swap_names_between_versions(reference: str) -> None:
    """Names are unique within the ontology at every step of the update."""
    mi.apply_import_model(_reference_document(reference), replace=True)
    terms = _reference_terms()
    terms[0]["name"], terms[1]["name"] = terms[1]["name"], terms[0]["name"]
    attributes = terms[0]["attributes"]
    attributes[0]["name"], attributes[1]["name"] = (
        attributes[1]["name"],
        attributes[0]["name"],
    )

    summary = mi.apply_import_model(
        _reference_document(reference, terms=terms), replace=True
    )

    assert summary["updated"]["reference_terms"] == 2
    assert summary["updated"]["reference_attributes"] == 2
    after = _stored_terms(reference)
    assert after["acme.LegalEntity"]["name"] == "Contract"
    assert after["acme.Contract"]["name"] == "Legal Entity"
    assert _attributes(after["acme.LegalEntity"])["acme.TaxId"]["name"] == "Legal Name"


def test_an_attribute_moved_to_another_term_keeps_its_row(reference: str) -> None:
    """An attribute is found by its id across the ontology, not within its term."""
    mi.apply_import_model(_reference_document(reference), replace=True)
    before = _attributes(_stored_terms(reference)["acme.LegalEntity"])
    terms = _reference_terms()
    tax_id = terms[0]["attributes"].pop()
    terms[1]["attributes"].append(tax_id)

    summary = mi.apply_import_model(
        _reference_document(reference, terms=terms), replace=True
    )

    assert summary["updated"]["reference_attributes"] == 1
    assert summary["reference_ontology"]["removed"]["reference_attributes"] == 0
    after = _stored_terms(reference)
    moved = _attributes(after["acme.Contract"])["acme.TaxId"]
    assert moved["id"] == before["acme.TaxId"]["id"]
    assert "acme.TaxId" not in _attributes(after["acme.LegalEntity"])


def test_a_new_term_cannot_take_the_name_of_one_that_was_kept(
    reference: str,
) -> None:
    """Without replace, a term left out of the document stays, and keeps its name.

    A new term with that name would be a second term of the same name in one
    ontology, so the import is refused rather than failing on the constraint.
    """
    mi.apply_import_model(_reference_document(reference), replace=False)
    clash = [{"id": "acme.Agreement", "name": "Contract"}]

    with pytest.raises(mi.ModelImportValidationError, match="Contract"):
        mi.apply_import_model(
            _reference_document(reference, version="2.0.0", terms=clash),
            replace=False,
        )

    assert set(_stored_terms(reference)) == {"acme.LegalEntity", "acme.Contract"}


def test_with_replace_a_new_term_may_reuse_a_removed_terms_name(
    reference: str,
) -> None:
    mi.apply_import_model(_reference_document(reference), replace=True)
    renamed = [{"id": "acme.Agreement", "name": "Contract"}]

    mi.apply_import_model(_reference_document(reference, terms=renamed), replace=True)

    assert {key: term["name"] for key, term in _stored_terms(reference).items()} == {
        "acme.Agreement": "Contract"
    }


# --------------------------------------------------------------------------
# Matches in the export and the import
# --------------------------------------------------------------------------
#
# A match links a discovered term to a reference term, or a discovered
# attribute to a reference attribute. The document names the reference side by
# its ontology's name and the id the ontology's document gave it, never by this
# store's row id, so a match survives a trip to another store.


def _put_match(kind: str, discovered_id: str, reference_id: str, status: str) -> None:
    """Store one match with *status*, whatever was there for the pair before."""
    from sqlalchemy.dialects.postgresql import insert

    if kind == "term":
        link, keys = (
            s.term__reference_term,
            {"term_id": discovered_id, "reference_term_id": reference_id},
        )
    else:
        link, keys = (
            s.column_attribute__reference_attribute,
            {"attribute_id": discovered_id, "reference_attribute_id": reference_id},
        )
    store().query_write(
        insert(link)
        .values(**keys, status=status)
        .on_conflict_do_update(index_elements=list(keys), set_={"status": status})
    )


def _wipe_matches(world: World) -> None:
    store().query_write(
        s.term__reference_term.delete().where(
            s.term__reference_term.c.term_id == world.term
        )
    )
    store().query_write(
        s.column_attribute__reference_attribute.delete().where(
            s.column_attribute__reference_attribute.c.attribute_id == world.attribute
        )
    )


def _term_matches(term_id: str) -> set[tuple[str, str, str]]:
    """(ontology name, reference term id, status) for each match of a term."""
    from auto_ontology.dal.reference_matches import fetch_term_matches

    return {
        (
            row["reference_ontology_name"],
            row["reference_term_imported_id"],
            row["status"],
        )
        for row in fetch_term_matches(term_id)
    }


def _attribute_matches(attribute_id: str) -> set[tuple[str, str, str]]:
    from auto_ontology.dal.reference_matches import fetch_attribute_matches

    return {
        (
            row["reference_ontology_name"],
            row["reference_attribute_imported_id"],
            row["status"],
        )
        for row in fetch_attribute_matches(attribute_id)
    }


class Matched:
    """The world's term and attribute matched into two reference ontologies.

    In ``<reference>``: the term certified to Legal Entity and rejected from
    Contract, the attribute suggested to Legal Name. In ``<reference>-b``: the
    term suggested to Customer.
    """

    def __init__(self, world: World, reference: str) -> None:
        self.first, self.second = reference, f"{reference}-b"
        mi.apply_import_model(_reference_document(self.first), replace=True)
        mi.apply_import_model(
            _reference_document(
                self.second,
                version="7",
                terms=[{"id": "b.Customer", "name": "Customer"}],
            ),
            replace=True,
        )
        self.put(world)

    def put(self, world: World) -> None:
        first, second = _stored_terms(self.first), _stored_terms(self.second)
        legal_entity = first["acme.LegalEntity"]
        _put_match("term", world.term, legal_entity["id"], "certified")
        _put_match("term", world.term, first["acme.Contract"]["id"], "rejected")
        _put_match("term", world.term, second["b.Customer"]["id"], "suggested")
        _put_match(
            "attribute",
            world.attribute,
            _attributes(legal_entity)["acme.LegalName"]["id"],
            "suggested",
        )

    def term_matches(self) -> set[tuple[str, str, str]]:
        return {
            (self.first, "acme.Contract", "rejected"),
            (self.first, "acme.LegalEntity", "certified"),
            (self.second, "b.Customer", "suggested"),
        }

    def attribute_matches(self) -> set[tuple[str, str, str]]:
        return {(self.first, "acme.LegalName", "suggested")}


@pytest.fixture
def matched(world: World, reference: str) -> Matched:
    return Matched(world, reference)


def test_an_export_carries_the_matches_of_terms_and_attributes(
    world: World, matched: Matched
) -> None:
    """Every status is exported, so a rejection is remembered after a trip.

    Sorted by ontology name, then id, and named by ontology and document id.
    """
    from auto_ontology.server.model_interchange import service

    document = _document(world)

    term = document.semantic_layer.terms[0]
    assert [match.model_dump() for match in term.matches] == [
        {
            "ontology": matched.first,
            "version": "1.0.0",
            "id": "acme.Contract",
            "status": "rejected",
        },
        {
            "ontology": matched.first,
            "version": "1.0.0",
            "id": "acme.LegalEntity",
            "status": "certified",
        },
        {
            "ontology": matched.second,
            "version": "7",
            "id": "b.Customer",
            "status": "suggested",
        },
    ]
    assert [match.model_dump() for match in term.columns_attributes[0].matches] == [
        {
            "ontology": matched.first,
            "version": "1.0.0",
            "id": "acme.LegalName",
            "status": "suggested",
        }
    ]
    dumped = service._dump_yaml(document)
    assert "matches:" in dumped
    # A reference, not a copy: the ontology itself stays out of the export.
    assert document.reference_ontology is None
    assert "reference_ontology" not in dumped
    assert "Legal Entity" not in dumped


def test_a_term_without_matches_exports_as_before(world: World) -> None:
    """No empty ``matches`` key, so existing exports read exactly as they did."""
    import yaml

    from auto_ontology.server.model_interchange import service

    dumped = service._dump_yaml(_document(world))

    assert "matches" not in dumped
    term = yaml.safe_load(dumped)["semantic_layer"]["terms"][0]
    assert list(term) == [
        "id",
        "name",
        "description",
        "generation_status",
        "generation_note",
        "represents",
        "columns_attributes",
    ]
    assert list(term["columns_attributes"][0]) == [
        "id",
        "name",
        "description",
        "column_id",
    ]


@pytest.mark.parametrize("replace", [True, False])
def test_importing_an_export_restores_wiped_matches(
    world: World, matched: Matched, replace: bool
) -> None:
    document = _document(world)
    _wipe_matches(world)

    summary = mi.apply_import_model(document, replace=replace)

    assert _term_matches(world.term) == matched.term_matches()
    assert _attribute_matches(world.attribute) == matched.attribute_matches()
    assert summary["created"]["term_matches"] == 3
    assert summary["created"]["attribute_matches"] == 1
    assert summary["unresolved_matches"] == []
    assert summary["conflicts"] == []


@pytest.mark.parametrize("replace", [True, False])
def test_importing_an_export_into_its_own_store_changes_no_match(
    world: World, matched: Matched, replace: bool
) -> None:
    document = _document(world)

    summary = mi.apply_import_model(document, replace=replace)

    assert _term_matches(world.term) == matched.term_matches()
    assert _attribute_matches(world.attribute) == matched.attribute_matches()
    for key in ("term_matches", "attribute_matches"):
        assert summary["created"][key] == 0
        assert summary["updated"][key] == 0
    assert summary["skipped"]["term_matches"] == 3
    assert summary["skipped"]["attribute_matches"] == 1
    assert summary["conflicts"] == []


def test_matches_are_found_by_ontology_name_and_id_not_by_row_id(
    world: World, matched: Matched
) -> None:
    """Another store holds the same ontology under row ids of its own."""
    document = _document(world)
    before = _stored_terms(matched.first)["acme.LegalEntity"]["id"]
    for name in (matched.first, matched.second):
        store().query_write(
            s.reference_ontology.delete().where(s.reference_ontology.c.name == name)
        )
    assert _term_matches(world.term) == set()
    mi.apply_import_model(_reference_document(matched.first), replace=True)
    mi.apply_import_model(
        _reference_document(
            matched.second,
            version="8",
            terms=[{"id": "b.Customer", "name": "Customer"}],
        ),
        replace=True,
    )
    assert _stored_terms(matched.first)["acme.LegalEntity"]["id"] != before

    summary = mi.apply_import_model(document, replace=True)

    # A different stored version is not an error: the version is informational.
    assert _term_matches(world.term) == matched.term_matches()
    assert _attribute_matches(world.attribute) == matched.attribute_matches()
    assert summary["unresolved_matches"] == []


def test_a_match_the_store_cannot_resolve_is_skipped_and_reported(
    world: World, matched: Matched
) -> None:
    """Like a table id from outside the document: reported, not fatal."""
    from auto_ontology.server.model_interchange.schemas import ModelReferenceMatch

    document = _document(world)
    term = document.semantic_layer.terms[0]
    attribute = term.columns_attributes[0]
    term.matches.append(
        ModelReferenceMatch(
            ontology=f"{matched.first}-missing", id="x.Thing", status="certified"
        )
    )
    attribute.matches.append(
        ModelReferenceMatch(
            ontology=matched.first, id="acme.Missing", status="rejected"
        )
    )
    _wipe_matches(world)

    summary = mi.apply_import_model(document, replace=True)

    assert _term_matches(world.term) == matched.term_matches()
    assert _attribute_matches(world.attribute) == matched.attribute_matches()
    assert summary["skipped"]["term_matches"] == 1
    assert summary["skipped"]["attribute_matches"] == 1
    assert summary["unresolved_matches"] == [
        {
            "entity": "term",
            "id": world.term,
            "yaml_id": term.id,
            "name": term.name,
            "ontology": f"{matched.first}-missing",
            "reference_id": "x.Thing",
            "status": "certified",
            "reason": "no reference ontology with this name",
        },
        {
            "entity": "column_attribute",
            "id": world.attribute,
            "yaml_id": attribute.id,
            "name": attribute.name,
            "ontology": matched.first,
            "reference_id": "acme.Missing",
            "status": "rejected",
            "reason": "no reference attribute with this id in the ontology",
        },
    ]


def test_a_document_with_an_ontology_and_matches_to_it_imports_in_one_go(
    world: World, matched: Matched
) -> None:
    """The ontology section is imported first, so the matches resolve."""
    document = _document(world)
    document.reference_ontology = _reference_document(matched.first).reference_ontology
    for name in (matched.first, matched.second):
        store().query_write(
            s.reference_ontology.delete().where(s.reference_ontology.c.name == name)
        )
    target = f"{world.prefix}-copy"
    document = _reid(document, target)
    document.data_layer.databases[0].schemas[0].database_name = target

    try:
        summary = mi.apply_import_model(document, replace=False)

        term_id = store().query_read(
            select(s.term.c.id).where(
                s.term.c.imported_id == document.semantic_layer.terms[0].id
            )
        )[0]["id"]
        attribute_id = store().query_read(
            select(s.column_attribute.c.id).where(
                s.column_attribute.c.imported_id
                == document.semantic_layer.terms[0].columns_attributes[0].id
            )
        )[0]["id"]
        assert _term_matches(term_id) == {
            (matched.first, "acme.Contract", "rejected"),
            (matched.first, "acme.LegalEntity", "certified"),
        }
        assert _attribute_matches(attribute_id) == matched.attribute_matches()
        # The second ontology was not in the document, so its match is reported.
        assert [
            (row["ontology"], row["reference_id"])
            for row in summary["unresolved_matches"]
        ] == [(matched.second, "b.Customer")]
    finally:
        _cleanup(target)


def _with_term_match(
    document: AutoOntologyModelDocument, ontology: str, reference_id: str, status: str
) -> AutoOntologyModelDocument:
    from auto_ontology.server.model_interchange.schemas import ModelReferenceMatch

    document.semantic_layer.terms[0].matches = [
        ModelReferenceMatch(ontology=ontology, id=reference_id, status=status)
    ]
    return document


@pytest.mark.parametrize(
    ("stored", "document_status", "kept"),
    [
        pytest.param("certified", "suggested", "certified", id="certified-wins"),
        pytest.param("rejected", "certified", "rejected", id="rejected-wins"),
        pytest.param("certified", "rejected", "certified", id="certified-not-rejected"),
    ],
)
def test_a_persons_decision_wins_over_the_document(
    world: World, reference: str, stored: str, document_status: str, kept: str
) -> None:
    mi.apply_import_model(_reference_document(reference), replace=True)
    legal_entity = _stored_terms(reference)["acme.LegalEntity"]["id"]
    document = _with_term_match(
        _document(world), reference, "acme.LegalEntity", document_status
    )
    _put_match("term", world.term, legal_entity, stored)

    summary = mi.apply_import_model(document, replace=True)

    assert _term_matches(world.term) == {(reference, "acme.LegalEntity", kept)}
    assert summary["updated"]["term_matches"] == 0
    assert summary["conflicts"] == [
        {
            "entity": "term",
            "id": world.term,
            "yaml_id": world.term,
            "field": "reference_match",
            "kept": {"ontology": reference, "id": "acme.LegalEntity", "status": kept},
            "document": {
                "ontology": reference,
                "id": "acme.LegalEntity",
                "status": document_status,
            },
            "reason": stored,
        }
    ]


def test_a_suggestion_takes_the_documents_status(world: World, reference: str) -> None:
    mi.apply_import_model(_reference_document(reference), replace=True)
    legal_entity = _stored_terms(reference)["acme.LegalEntity"]["id"]
    document = _with_term_match(
        _document(world), reference, "acme.LegalEntity", "certified"
    )
    _put_match("term", world.term, legal_entity, "suggested")

    summary = mi.apply_import_model(document, replace=True)

    assert _term_matches(world.term) == {(reference, "acme.LegalEntity", "certified")}
    assert summary["updated"]["term_matches"] == 1
    assert summary["conflicts"] == []


def test_under_replace_a_documents_match_displaces_a_stored_suggestion(
    world: World, reference: str
) -> None:
    """One live match per ontology: the document's takes a suggestion's place."""
    mi.apply_import_model(_reference_document(reference), replace=True)
    contract = _stored_terms(reference)["acme.Contract"]["id"]
    document = _with_term_match(
        _document(world), reference, "acme.LegalEntity", "certified"
    )
    _put_match("term", world.term, contract, "suggested")

    summary = mi.apply_import_model(document, replace=True)

    assert _term_matches(world.term) == {(reference, "acme.LegalEntity", "certified")}
    assert summary["created"]["term_matches"] == 1
    assert summary["conflicts"] == []


def test_an_import_records_who_created_and_changed_its_matches(
    world: World, reference: str
) -> None:
    from auto_ontology.dal.reference_matches import fetch_term_matches
    from auto_ontology.server.model_interchange.schemas import ModelReferenceMatch

    mi.apply_import_model(_reference_document(reference), replace=True)
    stored = _stored_terms(reference)
    _put_match("term", world.term, stored["acme.LegalEntity"]["id"], "suggested")
    document = _document(world)
    document.semantic_layer.terms[0].matches = [
        ModelReferenceMatch(
            ontology=reference, id="acme.LegalEntity", status="certified"
        ),
        ModelReferenceMatch(ontology=reference, id="acme.Contract", status="rejected"),
    ]

    mi.apply_import_model(document, replace=True, user_id="importer-1")

    who = {
        row["reference_term_imported_id"]: (
            row["status"],
            row["created_by"],
            row["modified_by"],
        )
        for row in fetch_term_matches(world.term)
    }
    assert who == {
        # Changed from the stored suggestion: the change is the importer's.
        "acme.LegalEntity": ("certified", None, "importer-1"),
        # Created by the import.
        "acme.Contract": ("rejected", "importer-1", "importer-1"),
    }


def test_without_replace_a_stored_suggestion_is_not_displaced(
    world: World, reference: str
) -> None:
    """An import without replace only adds, so the stored suggestion stays.

    The document's match would be a second live match in the ontology, so it is
    left out and reported.
    """
    mi.apply_import_model(_reference_document(reference), replace=True)
    contract = _stored_terms(reference)["acme.Contract"]["id"]
    document = _with_term_match(
        _document(world), reference, "acme.LegalEntity", "certified"
    )
    _put_match("term", world.term, contract, "suggested")

    summary = mi.apply_import_model(document, replace=False)

    assert _term_matches(world.term) == {(reference, "acme.Contract", "suggested")}
    assert summary["created"]["term_matches"] == 0
    assert [
        (conflict["kept"]["id"], conflict["document"]["id"], conflict["reason"])
        for conflict in summary["conflicts"]
    ] == [("acme.Contract", "acme.LegalEntity", "suggested")]


@pytest.mark.parametrize("replace", [True, False])
def test_a_stored_certified_match_is_not_displaced(
    world: World, reference: str, replace: bool
) -> None:
    mi.apply_import_model(_reference_document(reference), replace=True)
    contract = _stored_terms(reference)["acme.Contract"]["id"]
    document = _with_term_match(
        _document(world), reference, "acme.LegalEntity", "suggested"
    )
    _put_match("term", world.term, contract, "certified")

    summary = mi.apply_import_model(document, replace=replace)

    assert _term_matches(world.term) == {(reference, "acme.Contract", "certified")}
    assert summary["created"]["term_matches"] == 0
    assert summary["skipped"]["term_matches"] == 1
    assert summary["conflicts"] == [
        {
            "entity": "term",
            "id": world.term,
            "yaml_id": world.term,
            "field": "reference_match",
            "kept": {
                "ontology": reference,
                "id": "acme.Contract",
                "status": "certified",
            },
            "document": {
                "ontology": reference,
                "id": "acme.LegalEntity",
                "status": "suggested",
            },
            "reason": "certified",
        }
    ]


def test_replace_removes_suggestions_the_document_omits_and_keeps_decisions(
    world: World, matched: Matched
) -> None:
    _wipe_matches(world)
    document = _document(world)
    matched.put(world)

    summary = mi.apply_import_model(document, replace=True)

    assert _term_matches(world.term) == {
        (matched.first, "acme.Contract", "rejected"),
        (matched.first, "acme.LegalEntity", "certified"),
    }
    assert _attribute_matches(world.attribute) == set()
    assert summary["conflicts"] == []


def test_without_replace_stored_matches_stay_and_new_ones_are_added(
    world: World, reference: str
) -> None:
    from auto_ontology.server.model_interchange.schemas import ModelReferenceMatch

    mi.apply_import_model(_reference_document(reference), replace=True)
    stored = _stored_terms(reference)
    legal_entity = stored["acme.LegalEntity"]
    document = _with_term_match(
        _document(world), reference, "acme.LegalEntity", "certified"
    )
    document.semantic_layer.terms[0].columns_attributes[0].matches = [
        ModelReferenceMatch(ontology=reference, id="acme.TaxId", status="rejected")
    ]
    _put_match("term", world.term, legal_entity["id"], "suggested")
    _put_match(
        "attribute",
        world.attribute,
        _attributes(legal_entity)["acme.LegalName"]["id"],
        "suggested",
    )

    summary = mi.apply_import_model(document, replace=False)

    assert _term_matches(world.term) == {(reference, "acme.LegalEntity", "suggested")}
    assert _attribute_matches(world.attribute) == {
        (reference, "acme.LegalName", "suggested"),
        (reference, "acme.TaxId", "rejected"),
    }
    assert summary["skipped"]["term_matches"] == 1
    assert summary["created"]["attribute_matches"] == 1
    assert summary["updated"]["term_matches"] == 0


def test_two_live_matches_in_one_ontology_refuse_the_document(
    world: World, reference: str
) -> None:
    """Refused before anything is written, the rest of the document included."""
    from auto_ontology.server.model_interchange.schemas import ModelReferenceMatch

    mi.apply_import_model(_reference_document(reference), replace=True)
    target = f"{world.prefix}-copy"
    document = _reid(_document(world), target)
    document.data_layer.databases[0].schemas[0].database_name = target
    document.semantic_layer.terms[0].matches = [
        ModelReferenceMatch(
            ontology=reference, id="acme.LegalEntity", status="certified"
        ),
        ModelReferenceMatch(ontology=reference, id="acme.Contract", status="suggested"),
    ]

    try:
        with pytest.raises(mi.ModelImportValidationError, match="acme.Contract"):
            mi.apply_import_model(document, replace=True)

        assert (
            store().query_read(
                select(s.catalog_database.c.id).where(
                    s.catalog_database.c.name == target
                )
            )
            == []
        )
    finally:
        _cleanup(target)


def test_a_shared_attributes_matches_are_read_once(
    world: World, matched: Matched
) -> None:
    """An attribute on two columns is exported twice, each with its matches."""
    document = _shared_attribute_document(world)
    declarations = document.semantic_layer.terms[0].columns_attributes
    assert all(declaration.matches for declaration in declarations)
    _wipe_matches(world)

    summary = mi.apply_import_model(document, replace=True)

    assert _attribute_matches(world.attribute) == matched.attribute_matches()
    assert summary["created"]["attribute_matches"] == 1


def test_a_new_version_keeps_the_matches_of_a_term_it_keeps(
    world: World, matched: Matched
) -> None:
    """The term is renamed in the new version; its id, and so its matches, stay."""
    mi.apply_import_model(
        _reference_document(matched.first, version="2.0.0", terms=_second_version()),
        replace=True,
    )

    assert _term_matches(world.term) == {
        (matched.first, "acme.LegalEntity", "certified"),
        (matched.second, "b.Customer", "suggested"),
    }
    assert _attribute_matches(world.attribute) == matched.attribute_matches()


# --------------------------------------------------------------------------
# Certified matches and the vectors the agent searches
# --------------------------------------------------------------------------
#
# A certified match adds the reference name to the discovered term's or
# attribute's embedded text. So an import that changes a certified match, or
# changes the reference term a certified match points at, queues the discovered
# side to be embedded again; one that touches only suggestions queues nothing.


def _queued_texts(buffer, node_id: str) -> list[str]:
    return [
        row["text"]
        for row in buffer.semantic_rows
        if row["metadata"].get("id") == node_id
    ]


def _certify(world: World, reference: str) -> None:
    """The world's term certified to Legal Entity, its attribute to Legal Name."""
    mi.apply_import_model(_reference_document(reference), replace=True)
    legal_entity = _stored_terms(reference)["acme.LegalEntity"]
    _put_match("term", world.term, legal_entity["id"], "certified")
    _put_match(
        "attribute",
        world.attribute,
        _attributes(legal_entity)["acme.LegalName"]["id"],
        "certified",
    )


def _renamed_terms() -> list[dict]:
    terms = _reference_terms()
    terms[0] = {
        **terms[0],
        "name": "Legal Person",
        "attributes": [
            {**terms[0]["attributes"][0], "name": "Registered Name"},
            terms[0]["attributes"][1],
        ],
    }
    return terms


def test_an_import_that_certifies_a_match_queues_the_term_again(
    world: World, reference: str
) -> None:
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    mi.apply_import_model(_reference_document(reference), replace=True)
    legal_entity = _stored_terms(reference)["acme.LegalEntity"]["id"]
    _put_match("term", world.term, legal_entity, "suggested")
    document = _with_term_match(
        _document(world), reference, "acme.LegalEntity", "certified"
    )
    buffer = ImportEmbedBuffer()

    mi.apply_import_model(document, replace=True, embed_buffer=buffer)

    assert world.term in buffer.replaced_semantic_ids
    assert _queued_texts(buffer, world.term) == [
        f"Term: {world.prefix}-Order. a purchase. "
        "Reference term: Legal Entity (Counterparty, Customer)."
    ]


def test_an_import_that_creates_a_term_with_a_certified_match_embeds_it_once(
    world: World, reference: str
) -> None:
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    mi.apply_import_model(_reference_document(reference), replace=True)
    target = f"{world.prefix}-copy"
    document = _reid(_document(world), target)
    document.data_layer.databases[0].schemas[0].database_name = target
    document = _with_term_match(document, reference, "acme.LegalEntity", "certified")
    buffer = ImportEmbedBuffer()

    try:
        summary = mi.apply_import_model(document, replace=True, embed_buffer=buffer)
        assert summary["created"]["terms"] == 1
        term_id = next(
            row["metadata"]["id"]
            for row in buffer.semantic_rows
            if row["metadata"].get("label") == "Term"
        )
        assert _queued_texts(buffer, term_id) == [
            f"Term: {target}-{world.prefix}-Order. a purchase. "
            "Reference term: Legal Entity (Counterparty, Customer)."
        ]
    finally:
        _cleanup(target)


def test_an_import_that_only_suggests_queues_nothing(
    world: World, reference: str
) -> None:
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    mi.apply_import_model(_reference_document(reference), replace=True)
    document = _with_term_match(
        _document(world), reference, "acme.LegalEntity", "suggested"
    )
    buffer = ImportEmbedBuffer()

    summary = mi.apply_import_model(document, replace=True, embed_buffer=buffer)

    assert summary["created"]["term_matches"] == 1
    assert world.term not in buffer.replaced_semantic_ids
    assert _queued_texts(buffer, world.term) == []


def test_renaming_a_reference_term_re_embeds_what_is_certified_to_it(
    world: World, reference: str
) -> None:
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    _certify(world, reference)
    buffer = ImportEmbedBuffer()

    mi.apply_import_model(
        _reference_document(reference, version="2", terms=_renamed_terms()),
        replace=True,
        embed_buffer=buffer,
    )

    assert {world.term, world.attribute} <= buffer.replaced_semantic_ids
    assert _queued_texts(buffer, world.term) == [
        f"Term: {world.prefix}-Order. a purchase. "
        "Reference term: Legal Person (Counterparty, Customer)."
    ]
    assert _queued_texts(buffer, world.attribute) == [
        f"ColumnAttribute: {world.prefix}-order-id of Term {world.prefix}-Order. "
        "Reference attribute: Registered Name of Legal Person."
    ]


def test_new_synonyms_re_embed_but_a_new_description_does_not(
    world: World, reference: str
) -> None:
    """The reference description is not part of the discovered term's text."""
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    _certify(world, reference)
    described = _reference_terms()
    described[0] = {**described[0], "description": "Reworded."}
    buffer = ImportEmbedBuffer()

    mi.apply_import_model(
        _reference_document(reference, terms=described),
        replace=True,
        embed_buffer=buffer,
    )

    assert world.term not in buffer.replaced_semantic_ids
    assert world.attribute not in buffer.replaced_semantic_ids

    renamed = _reference_terms()
    renamed[0] = {**renamed[0], "synonyms": ["Party"]}
    buffer = ImportEmbedBuffer()

    mi.apply_import_model(
        _reference_document(reference, terms=renamed),
        replace=True,
        embed_buffer=buffer,
    )

    assert _queued_texts(buffer, world.term) == [
        f"Term: {world.prefix}-Order. a purchase. Reference term: Legal Entity (Party)."
    ]
    # The attribute's text names the reference term, not its synonyms.
    assert world.attribute not in buffer.replaced_semantic_ids


def test_removing_a_reference_term_re_embeds_what_was_certified_to_it(
    world: World, reference: str
) -> None:
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    _certify(world, reference)
    buffer = ImportEmbedBuffer()

    mi.apply_import_model(
        _reference_document(reference, terms=_reference_terms()[1:]),
        replace=True,
        embed_buffer=buffer,
    )

    assert _term_matches(world.term) == set()
    assert _queued_texts(buffer, world.term) == [
        f"Term: {world.prefix}-Order. a purchase"
    ]
    assert _queued_texts(buffer, world.attribute) == [
        f"ColumnAttribute: {world.prefix}-order-id of Term {world.prefix}-Order."
    ]


def test_renaming_a_reference_term_only_suggested_queues_nothing(
    world: World, reference: str
) -> None:
    from auto_ontology.server.model_interchange.embed import ImportEmbedBuffer

    mi.apply_import_model(_reference_document(reference), replace=True)
    legal_entity = _stored_terms(reference)["acme.LegalEntity"]
    _put_match("term", world.term, legal_entity["id"], "suggested")
    buffer = ImportEmbedBuffer()

    mi.apply_import_model(
        _reference_document(reference, terms=_renamed_terms()),
        replace=True,
        embed_buffer=buffer,
    )

    assert world.term not in buffer.replaced_semantic_ids

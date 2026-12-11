# SPDX-FileCopyrightText: Copyright (c) 2024-2026, NVIDIA CORPORATION & AFFILIATES.
# All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Pydantic models for the Auto Ontology model interchange YAML document."""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class ModelFormat(str, Enum):
    """Serialisation dialect of an exchanged model document."""

    AUTO_ONTOLOGY = "auto_ontology"
    OSSIE = "ossie"


class ExportRequest(BaseModel):
    """Export scope: empty ``databases`` exports every catalog database."""

    databases: list[str] = Field(default_factory=list)
    format: ModelFormat = ModelFormat.AUTO_ONTOLOGY
    include_ontology: bool = Field(
        default=False,
        description=(
            "Apache Ossie only: also export the terms as an Ossie ontology, with a "
            "mapping onto the semantic model, as a zip of the three documents."
        ),
    )

    @model_validator(mode="after")
    def _ontology_is_an_ossie_document(self) -> ExportRequest:
        if self.include_ontology and self.format is not ModelFormat.OSSIE:
            raise ValueError("include_ontology applies only to the ossie format")
        return self


class ImportRequest(BaseModel):
    """Optional import flags when YAML is supplied as raw body text."""

    replace: bool = True


class ModelColumn(BaseModel):
    id: str
    name: str = ""
    description: str = ""
    type: str = ""
    # Typed rather than `list[str]`: an integer column's samples round-trip as
    # numbers, so a re-import can still tell 1 from '1' (see
    # ``auto_ontology.utils.sample_values.dump_sample_values``).
    sample_values: list[Any] = Field(default_factory=list)
    is_nullable: bool = True
    is_unique: bool = False


class ModelTable(BaseModel):
    id: str
    name: str = ""
    description: str = ""
    pk: list[str] = Field(default_factory=list)
    type: str = ""
    columns: list[ModelColumn] = Field(default_factory=list)


class ModelSchema(BaseModel):
    id: str
    name: str = ""
    database_name: str = ""
    tables: list[ModelTable] = Field(default_factory=list)


class ModelDatabase(BaseModel):
    id: str
    dialect: str = ""
    schemas: list[ModelSchema] = Field(default_factory=list)


class ModelForeignKey(BaseModel):
    source_column_id: str
    target_column_id: str


class ModelJoin(BaseModel):
    source_table_id: str
    target_table_id: str
    join_columns: list[dict[str, str]] = Field(default_factory=list)


class ModelDataLayer(BaseModel):
    databases: list[ModelDatabase] = Field(default_factory=list)
    foreign_keys: list[ModelForeignKey] = Field(default_factory=list)
    joins: list[ModelJoin] = Field(default_factory=list)


class ModelReferenceMatch(BaseModel):
    """A link from a term or attribute to a term or attribute of a reference ontology.

    The reference side is named the way any store can find it: by the
    ontology's name and the id the ontology's document gave the term or
    attribute. ``version`` is the ontology's version when the match was
    exported; it is for the reader, and a different stored version is not an
    error. ``suggested`` is what the match step proposed, ``certified`` and
    ``rejected`` are a person's decisions.
    """

    model_config = ConfigDict(coerce_numbers_to_str=True)

    ontology: str
    version: str = ""
    id: str
    status: Literal["suggested", "certified", "rejected"]


def _no_matches(value: list[ModelReferenceMatch]) -> bool:
    return not value


class ModelColumnAttribute(BaseModel):
    id: str
    name: str = ""
    description: str = ""
    column_id: str = ""
    # Left out of a dump when empty, so an attribute with no match reads
    # exactly as it did before matches existed.
    matches: list[ModelReferenceMatch] = Field(
        default_factory=list, exclude_if=_no_matches
    )


class ModelTerm(BaseModel):
    id: str
    name: str = ""
    description: str = ""
    generation_status: Literal["generated", "fallback"] = "generated"
    generation_note: str | None = None
    represents: list[str] = Field(default_factory=list)
    columns_attributes: list[ModelColumnAttribute] = Field(default_factory=list)
    # As on an attribute: absent when empty.
    matches: list[ModelReferenceMatch] = Field(
        default_factory=list, exclude_if=_no_matches
    )


class ModelSemanticFk(BaseModel):
    column_attribute_id: str
    column_id: str
    use_in_join_paths: bool = True


class ModelSqlAttribute(BaseModel):
    id: str
    name: str = ""
    description: str = ""
    sql: str = ""
    sql_column_is: list[str] = Field(default_factory=list)
    term_id: str = ""


class ModelSqlAttributesBySource(BaseModel):
    manual: list[ModelSqlAttribute] = Field(default_factory=list)
    table: list[ModelSqlAttribute] = Field(default_factory=list)
    sql: list[ModelSqlAttribute] = Field(default_factory=list)
    bridge_table: list[ModelSqlAttribute] = Field(default_factory=list)


class ModelCustomAnalysis(BaseModel):
    id: str
    name: str = ""
    description: str = ""
    sql: str = ""
    sql_column_is: list[str] = Field(default_factory=list)


class ModelSemanticLayer(BaseModel):
    terms: list[ModelTerm] = Field(default_factory=list)
    semantic_fks: list[ModelSemanticFk] = Field(default_factory=list)
    sql_attributes: ModelSqlAttributesBySource = Field(
        default_factory=ModelSqlAttributesBySource,
    )
    custom_analyses: list[ModelCustomAnalysis] = Field(default_factory=list)


class ModelReferenceAttribute(BaseModel):
    """A property of a reference term. It belongs to no column."""

    # YAML reads an unquoted ``7`` or ``2.1`` as a number; these are labels.
    model_config = ConfigDict(coerce_numbers_to_str=True)

    id: str
    name: str
    description: str = ""
    datatype: str = ""
    #: Whether something matched to the reference term must have this attribute.
    required: bool = False


class ModelReferenceTerm(BaseModel):
    """A business concept in a reference ontology. It belongs to no table."""

    model_config = ConfigDict(coerce_numbers_to_str=True)

    id: str
    name: str
    description: str = ""
    synonyms: list[str] = Field(default_factory=list)
    attributes: list[ModelReferenceAttribute] = Field(default_factory=list)


class ModelReferenceOntology(BaseModel):
    """A named, versioned vocabulary imported from outside.

    Its terms and attributes are not tied to any table or column. The ids are
    chosen by whoever writes the document and must stay the same between
    versions: they are how a later import finds the same term or attribute.
    """

    model_config = ConfigDict(coerce_numbers_to_str=True)

    name: str
    version: str = ""
    description: str = ""
    terms: list[ModelReferenceTerm] = Field(default_factory=list)


class AutoOntologyModelDocument(BaseModel):
    """Top-level Auto Ontology model document exchanged as YAML.

    A document can hold a database model, a reference ontology, or both.
    """

    data_layer: ModelDataLayer = Field(default_factory=ModelDataLayer)
    semantic_layer: ModelSemanticLayer = Field(default_factory=ModelSemanticLayer)
    zones: list[dict[str, str]] = Field(default_factory=list)
    # Left out of a dump when absent, rather than written as null: an export
    # never carries one, so it reads exactly as before this section existed,
    # and the Ossie converter refuses any root key it does not know.
    reference_ontology: ModelReferenceOntology | None = Field(
        default=None, exclude_if=lambda value: value is None
    )

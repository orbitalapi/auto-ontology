# SPDX-FileCopyrightText: Copyright (c) 2026, COPYRIGHT-OWNER-TBC
# SPDX-License-Identifier: Apache-2.0

"""Match discovered terms and attributes to the terms of reference ontologies.

A reference ontology is a vocabulary imported from outside: an industry
standard, a company glossary, another deployment's terms. This step links each
discovered term to the reference term it means, or to none, and then each of
its attributes to one of that reference term's attributes, or to none. Every
link it makes is a *suggestion* a person can certify or reject
(``auto_ontology.dal.reference_matches``). It never changes a certified or
rejected match, and never renames or edits a discovered term or attribute.

It runs as the last stage of compilation and on demand, apart from the naming
step: naming runs once per table and never again for one that has a term, and
keeping it apart leaves the naming prompt as it was.

For each reference ontology, and each discovered term due a check:

1. **Candidates.** The reference terms nearest the discovered term's name,
   description and synonyms by vector search, plus any whose name or synonym is
   the discovered term's name or one of its synonyms. Reference terms the term
   was rejected from are dropped; at most :data:`MATCH_TOP_K` are kept. With no
   candidates the check is recorded and no model is asked.
2. **One model call** shows the term, its tables and columns, and the numbered
   candidates, and takes one number or none back. A number that was not shown
   is thrown away. The term's previous suggestion in that ontology is replaced,
   or removed on "none".
3. **Attributes**, only once the term has a suggested or certified match: one
   call offers every attribute without a certified match the matched reference
   term's attributes, less any it rejected, and takes one or none back for
   each. A term with a certified match skips straight to this.

A term is due a check when it was never checked against the ontology, when the
ontology's revision has moved on since, or when the caller forces it. A failed
model call, search or write leaves the term unchecked, so the next run retries
it. With no reference ontology in the store the step returns at once.

The rules are pure functions (:func:`is_due`, :func:`exact_name_hits`,
:func:`merge_candidates`, :func:`chosen_candidate`,
:func:`plan_attribute_matches`, :func:`chosen_attributes`), so each is testable
on hand-built rows; :func:`match_reference_ontologies` is the I/O around them.
"""

from __future__ import annotations

import logging
from collections.abc import Collection, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import Field

from auto_ontology.dal.reference_matches import (
    MatchStatus,
    fetch_attribute_match_rows,
    fetch_term_attributes,
    fetch_term_checks,
    fetch_term_match_rows,
    fetch_term_tables,
    fetch_terms_for_matching,
    record_term_check,
    replace_suggested_attribute_matches,
    replace_suggested_term_match,
)
from auto_ontology.dal.reference_ontologies import (
    fetch_reference_terms,
    list_reference_ontologies,
)
from auto_ontology.dal.session import write_transaction
from auto_ontology.semantic.cancellation import is_cancelled
from auto_ontology.semantic.reference_vectors import (
    reference_term_text,
    search_reference_terms,
)
from auto_ontology.utils.llm_invoke import (
    StrictLLMOutputModel,
    get_llm_client,
    invoke_with_structured_output,
)
from auto_ontology.utils.model_config import resolve
from auto_ontology.utils.retriever import embed_query
from auto_ontology.vdb import get_reference_vdb
from auto_ontology.vdb.postgres import PostgresVDB

logger = logging.getLogger(__name__)

#: The most candidates one model call is shown.
MATCH_TOP_K = 5
#: The most columns of one table the prompt lists.
_MAX_COLUMNS = 40
#: Longest description shown for any one column or reference term.
_MAX_DESCRIPTION = 300


# ---------------------------------------------------------------------------
# What the model answers
# ---------------------------------------------------------------------------


class ReferenceTermChoice(StrictLLMOutputModel):
    """The model's answer about one discovered term."""

    reason: str = Field(
        default="",
        description="One short sentence on why the candidate fits, or why none does.",
    )
    candidate: int | None = Field(
        description=(
            "The number of the one candidate that means the same business "
            "concept as the discovered term, or null when none does or you are "
            "unsure."
        ),
    )


class AttributeChoice(StrictLLMOutputModel):
    """One discovered attribute and the reference attribute it matches."""

    attribute: int = Field(description="The number of the discovered attribute.")
    reference_attribute: int | None = Field(
        description=(
            "The number of the reference attribute that holds the same fact, or "
            "null when none does or you are unsure."
        ),
    )


class ReferenceAttributeChoices(StrictLLMOutputModel):
    """The model's answer about one term's attributes."""

    matches: list[AttributeChoice] = Field(default_factory=list)


_TERM_SYSTEM = """\
You match a term discovered in a database to a term in a reference ontology: \
a vocabulary that already exists, such as an industry standard or a company \
glossary.

You are given the discovered term, the table or tables it describes with \
their columns, and a numbered list of candidate reference terms. Answer with \
the number of the one candidate that means the same business concept as the \
discovered term, or with null when none does.

Rules:
- Match on meaning, not on wording. A shared word is not enough, and a \
different name can still be the same concept.
- The candidate must be the kind of thing one row of the table is, not \
something related to it: an order line is not an order, and a customer's \
address is not a customer.
- A wrong match is worse than no match. When you are unsure, answer null: \
"none" is the right answer whenever no candidate clearly fits.
- Choose only a number from the list."""

_ATTRIBUTE_SYSTEM = """\
You match the attributes of a discovered term to the attributes of the \
reference term it was matched to.

You are given both terms, the discovered attributes (each a column of a \
table) numbered under "Discovered attributes", and the reference term's \
attributes numbered under "Reference attributes". For every discovered \
attribute, answer with the number of the reference attribute that holds the \
same fact, or null when none does.

Rules:
- Match on what the value records, not on how the column is named.
- A wrong match is worse than no match. When you are unsure, answer null.
- Never choose a number a discovered attribute is told not to choose.
- Answer once for every discovered attribute, using its number."""


# ---------------------------------------------------------------------------
# Pure rules
# ---------------------------------------------------------------------------


def is_due(checked_revision: int | None, revision: int, *, force: bool) -> bool:
    """Whether a term must be checked against an ontology at *revision*.

    *checked_revision* is the revision it was last checked against, or
    ``None`` when it never was.
    """
    return force or checked_revision is None or checked_revision != revision


def _fold(name: str) -> str:
    return " ".join(name.casefold().split())


def exact_name_hits(
    names: Iterable[str], reference_terms: Sequence[dict[str, Any]]
) -> list[str]:
    """The reference terms whose name or a synonym is one of *names*.

    Compared without case and with runs of spaces folded. In the order of
    *reference_terms*.
    """
    wanted = {_fold(name) for name in names if name and name.strip()}
    return [
        term["id"]
        for term in reference_terms
        if wanted & {_fold(n) for n in [term["name"], *(term.get("synonyms") or [])]}
    ]


def merge_candidates(
    exact: Sequence[str],
    nearest: Sequence[str],
    rejected: Collection[str],
    top_k: int = MATCH_TOP_K,
) -> list[str]:
    """The candidate ids to show the model: exact hits first, then the nearest.

    No id twice, none the term was rejected from, and at most *top_k*.
    """
    merged: list[str] = []
    for candidate in [*exact, *nearest]:
        if candidate not in rejected and candidate not in merged:
            merged.append(candidate)
    return merged[:top_k]


def chosen_candidate(
    answer: ReferenceTermChoice, candidates: Sequence[str]
) -> str | None:
    """The candidate id the model chose, or ``None`` for none or a number not shown."""
    number = answer.candidate
    if number is None or not 1 <= number <= len(candidates):
        return None
    return candidates[number - 1]


@dataclass(frozen=True)
class AttributeOffer:
    """One discovered attribute and the reference attributes it may match."""

    attribute_id: str
    offered: list[str]


def plan_attribute_matches(
    matched_reference_term: dict[str, Any] | None,
    attributes: Sequence[dict[str, Any]],
    match_rows: Sequence[dict[str, Any]],
) -> list[AttributeOffer]:
    """What each attribute is offered, given the term's match in this ontology.

    Nothing when the term has no match, or the reference term no attributes.
    An attribute with a certified match is not offered anything; one is never
    offered a reference attribute it was rejected from; one left with nothing
    to choose from is not offered at all. *match_rows* are the attributes'
    matches in this ontology, as ``fetch_attribute_match_rows`` returns them.
    """
    if matched_reference_term is None:
        return []
    reference_ids = [
        row["id"] for row in matched_reference_term.get("attributes") or []
    ]
    if not reference_ids:
        return []
    certified = {
        row["attribute_id"]
        for row in match_rows
        if row["status"] == MatchStatus.CERTIFIED.value
    }
    rejected = {
        (row["attribute_id"], row["reference_attribute_id"])
        for row in match_rows
        if row["status"] == MatchStatus.REJECTED.value
    }
    offers: list[AttributeOffer] = []
    for attribute in attributes:
        if attribute["id"] in certified:
            continue
        offered = [
            reference_id
            for reference_id in reference_ids
            if (attribute["id"], reference_id) not in rejected
        ]
        if offered:
            offers.append(AttributeOffer(attribute["id"], offered))
    return offers


def chosen_attributes(
    answer: ReferenceAttributeChoices,
    offers: Sequence[AttributeOffer],
    reference_attributes: Sequence[dict[str, Any]],
) -> dict[str, str]:
    """Attribute id -> the reference attribute id the model chose for it.

    Numbers are 1-based: an attribute's place in *offers*, a reference
    attribute's in *reference_attributes*. A pair the attribute was not offered,
    a number not shown, and every answer after an attribute's first are thrown
    away.
    """
    chosen: dict[str, str] = {}
    answered: set[int] = set()
    for match in answer.matches:
        if match.attribute in answered:
            continue
        answered.add(match.attribute)
        if not 1 <= match.attribute <= len(offers):
            continue
        number = match.reference_attribute
        if number is None or not 1 <= number <= len(reference_attributes):
            continue
        offer = offers[match.attribute - 1]
        reference_id = reference_attributes[number - 1]["id"]
        if reference_id in offer.offered:
            chosen[offer.attribute_id] = reference_id
    return chosen


# ---------------------------------------------------------------------------
# Prompts
# ---------------------------------------------------------------------------


def _short(text: str | None) -> str:
    text = " ".join((text or "").split())
    if len(text) > _MAX_DESCRIPTION:
        return text[: _MAX_DESCRIPTION - 1].rstrip() + "…"
    return text


def _dash(text: str | None) -> str:
    text = _short(text)
    return f" — {text}" if text else ""


def _term_prompt(
    term: dict[str, Any],
    tables: Sequence[dict[str, Any]],
    candidates: Sequence[dict[str, Any]],
) -> str:
    lines = [f"Discovered term: {term['name']}"]
    if term.get("description"):
        lines.append(f"Description: {_short(term['description'])}")
    if term.get("synonyms"):
        lines.append(f"Synonyms: {', '.join(term['synonyms'])}")
    for table in tables:
        qualified = (
            f"{table['schema_name']}.{table['name']}"
            if table.get("schema_name")
            else table["name"]
        )
        lines.append("")
        lines.append(f"Table: {qualified}{_dash(table.get('description'))}")
        lines.append("Columns:")
        columns = table.get("columns") or []
        for column in columns[:_MAX_COLUMNS]:
            lines.append(
                f"  - {column['name']} ({column.get('data_type') or 'unknown'})"
                f"{_dash(column.get('description'))}"
            )
        if len(columns) > _MAX_COLUMNS:
            lines.append(f"  … and {len(columns) - _MAX_COLUMNS} more")
    lines.append("")
    lines.append("Candidates:")
    for number, candidate in enumerate(candidates, start=1):
        synonyms = candidate.get("synonyms") or []
        also = f" (also called: {', '.join(synonyms)})" if synonyms else ""
        lines.append(
            f"  {number}. {candidate['name']}{_dash(candidate.get('description'))}"
            f"{also}"
        )
    return "\n".join(lines)


def _attribute_prompt(
    term: dict[str, Any],
    reference_term: dict[str, Any],
    attributes: dict[str, dict[str, Any]],
    offers: Sequence[AttributeOffer],
) -> str:
    reference_attributes = reference_term["attributes"]
    number_of = {row["id"]: n for n, row in enumerate(reference_attributes, start=1)}
    lines = [
        f"Discovered term {term['name']!r} matches reference term "
        f"{reference_term['name']!r}{_dash(reference_term.get('description'))}",
        "",
        "Discovered attributes:",
    ]
    for number, offer in enumerate(offers, start=1):
        attribute = attributes[offer.attribute_id]
        description = attribute.get("column_description") or attribute.get(
            "description"
        )
        line = (
            f"  {number}. {attribute['name']} "
            f"(column {attribute['source_column']}, "
            f"{attribute.get('data_type') or attribute.get('datatype') or 'unknown'})"
            f"{_dash(description)}"
        )
        ruled_out = sorted(
            number_of[reference_id]
            for reference_id in number_of
            if reference_id not in offer.offered
        )
        if ruled_out:
            line += f" [do not choose: {', '.join(map(str, ruled_out))}]"
        lines.append(line)
    lines.append("")
    lines.append("Reference attributes:")
    for number, reference in enumerate(reference_attributes, start=1):
        datatype = f" ({reference['datatype']})" if reference.get("datatype") else ""
        lines.append(
            f"  {number}. {reference['name']}{datatype}{_dash(reference.get('description'))}"
        )
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# The step
# ---------------------------------------------------------------------------


@dataclass
class ReferenceMatchSummary:
    """What one run of the match step did."""

    #: Term checks recorded, over every ontology.
    checked: int = 0
    #: Term suggestions written.
    suggested_terms: int = 0
    #: Attribute suggestions written.
    suggested_attributes: int = 0
    #: Terms whose check failed and will be retried on the next run.
    failed: int = 0


class _ModelUnavailable(RuntimeError):
    """No model client could be built, so no term can be checked this run."""


@dataclass
class _Run:
    """What one run shares across ontologies and terms."""

    #: Discovered term id -> its query vector, or ``None`` when embedding is off.
    vectors: dict[str, list[float] | None] = field(default_factory=dict)
    embedding_enabled: bool = True
    vdb: PostgresVDB | None = None
    llm: Any = None
    llm_failed: bool = False

    def model(self) -> Any:
        if self.llm is None:
            if self.llm_failed:
                raise _ModelUnavailable
            try:
                self.llm = get_llm_client(temperature=0.0)
            except Exception as exc:
                self.llm_failed = True
                raise _ModelUnavailable from exc
        return self.llm

    def close(self) -> None:
        if self.vdb is not None:
            self.vdb.close()


def match_reference_ontologies(
    database_name: str | None = None, *, force: bool = False
) -> ReferenceMatchSummary:
    """Match the discovered terms of *database_name*, or of every database.

    With *force*, every term is checked again, not only those due. Returns
    what was done. A term whose check fails is logged and left for the next
    run; the step itself does not raise for one.
    """
    summary = ReferenceMatchSummary()
    ontologies = list_reference_ontologies()
    if not ontologies:
        return summary
    terms = fetch_terms_for_matching(database_name)
    if not terms:
        return summary

    run = _Run(embedding_enabled=bool(resolve("EMBED", "API_KEY")))
    if not run.embedding_enabled:
        logger.info(
            "Reference matching without vector search: no embedding API key is "
            "set, so only exact name and synonym hits are candidates"
        )
    try:
        for ontology in ontologies:
            if is_cancelled():
                break
            _match_ontology(ontology, terms, run, force=force, summary=summary)
    except _ModelUnavailable:
        logger.warning(
            "Reference matching stopped: no model client could be built",
            exc_info=True,
        )
    finally:
        run.close()
    if is_cancelled():
        logger.info("Reference matching cancelled")
    logger.info(
        "Reference matching (database=%r): %d term(s) checked, %d term and %d "
        "attribute suggestion(s) written, %d left for the next run",
        database_name,
        summary.checked,
        summary.suggested_terms,
        summary.suggested_attributes,
        summary.failed,
    )
    return summary


def _match_ontology(
    ontology: dict[str, Any],
    terms: list[dict[str, Any]],
    run: _Run,
    *,
    force: bool,
    summary: ReferenceMatchSummary,
) -> None:
    ontology_id, revision = ontology["id"], ontology["revision"]
    term_ids = [term["id"] for term in terms]
    checks = fetch_term_checks(term_ids, ontology_id)
    due = [
        term for term in terms if is_due(checks.get(term["id"]), revision, force=force)
    ]
    if not due:
        return
    reference_terms = fetch_reference_terms(ontology_id)
    if not reference_terms:
        return
    by_id = {term["id"]: term for term in reference_terms}
    rows_by_term: dict[str, list[dict[str, Any]]] = {}
    for row in fetch_term_match_rows([term["id"] for term in due], ontology_id):
        rows_by_term.setdefault(row["term_id"], []).append(row)

    for term in due:
        if is_cancelled():
            return
        try:
            outcome = _match_term(
                term,
                ontology,
                reference_terms,
                by_id,
                rows_by_term.get(term["id"], []),
                run,
            )
        except _ModelUnavailable:
            raise
        except Exception:
            logger.exception(
                "Reference matching failed for term %r against %r",
                term["name"],
                ontology["name"],
            )
            outcome = None
        if outcome is None:
            summary.failed += 1
            continue
        summary.checked += 1
        summary.suggested_terms += outcome[0]
        summary.suggested_attributes += outcome[1]


def _match_term(
    term: dict[str, Any],
    ontology: dict[str, Any],
    reference_terms: list[dict[str, Any]],
    by_id: dict[str, dict[str, Any]],
    match_rows: list[dict[str, Any]],
    run: _Run,
) -> tuple[int, int] | None:
    """Check one term against one ontology and write the result.

    Returns the number of term and attribute suggestions written, or ``None``
    when the check failed and the term must be retried.
    """
    ontology_id = ontology["id"]
    certified = [
        row["reference_term_id"]
        for row in match_rows
        if row["status"] == MatchStatus.CERTIFIED.value
    ]
    if certified:
        matched: str | None = certified[0]
    else:
        rejected = {
            row["reference_term_id"]
            for row in match_rows
            if row["status"] == MatchStatus.REJECTED.value
        }
        candidates = merge_candidates(
            exact_name_hits([term["name"], *term["synonyms"]], reference_terms),
            _nearest_reference_terms(term, ontology_id, run),
            rejected,
        )
        if not candidates:
            matched = None
        else:
            answer = invoke_with_structured_output(
                run.model(),
                [
                    SystemMessage(content=_TERM_SYSTEM),
                    HumanMessage(
                        content=_term_prompt(
                            term,
                            fetch_term_tables(term["id"]),
                            [by_id[c] for c in candidates],
                        )
                    ),
                ],
                ReferenceTermChoice,
            )
            if answer is None:
                return None
            matched = chosen_candidate(answer, candidates)
            logger.debug(
                "Reference match for %r in %r: %s (%s)",
                term["name"],
                ontology["name"],
                by_id[matched]["name"] if matched else "none",
                answer.reason,
            )

    attribute_suggestions: dict[str, str] = {}
    attribute_ids: list[str] = []
    if matched is not None:
        attributes = fetch_term_attributes(term["id"])
        attribute_ids = [row["id"] for row in attributes]
        reference_term = by_id[matched]
        offers = plan_attribute_matches(
            reference_term,
            attributes,
            fetch_attribute_match_rows(attribute_ids, ontology_id),
        )
        if offers:
            answer = invoke_with_structured_output(
                run.model(),
                [
                    SystemMessage(content=_ATTRIBUTE_SYSTEM),
                    HumanMessage(
                        content=_attribute_prompt(
                            term,
                            reference_term,
                            {row["id"]: row for row in attributes},
                            offers,
                        )
                    ),
                ],
                ReferenceAttributeChoices,
            )
            if answer is None:
                return None
            attribute_suggestions = chosen_attributes(
                answer, offers, reference_term["attributes"]
            )

    with write_transaction():
        wrote_term = (
            False
            if certified
            else replace_suggested_term_match(term["id"], ontology_id, matched)
        )
        wrote_attributes = replace_suggested_attribute_matches(
            attribute_ids, ontology_id, attribute_suggestions
        )
        record_term_check(term["id"], ontology_id, ontology["revision"])
    return int(wrote_term), wrote_attributes


def _nearest_reference_terms(
    term: dict[str, Any], ontology_id: str, run: _Run
) -> list[str]:
    """The reference terms of one ontology nearest *term*, best first.

    The discovered term's query vector is embedded once per run and reused for
    every ontology. Empty when embedding is not configured. Raises when the
    embedding endpoint fails, so the term is retried rather than checked with
    exact hits alone.
    """
    if not run.embedding_enabled:
        return []
    if term["id"] not in run.vectors:
        run.vectors[term["id"]] = embed_query(
            reference_term_text(
                term["name"], term["synonyms"], term.get("description") or ""
            )
        )
    vector = run.vectors[term["id"]]
    if vector is None:
        return []
    if run.vdb is None:
        run.vdb = get_reference_vdb()
    return search_reference_terms(run.vdb, vector, ontology_id, MATCH_TOP_K)

"""Unit tests: dates, years, canonicalisation (S1)."""

import pytest

from hiresense import normalize as N
from hiresense.models import Job, Profile

pytestmark = pytest.mark.unit


def test_parse_month_valid_and_invalid():
    """T-UNIT-01 [DATA-03]"""
    assert N.parse_month("2021-03") == (2021, 3)
    for bad in ["2021-13", "March 2021", "", None, "2021-3-01", "20-01", 2021]:
        assert N.parse_month(bad) is None


def test_inclusive_month_count():
    """T-UNIT-02 [A-02]"""
    assert N.months_between((2020, 1), (2020, 12)) == 12
    assert N.months_between((2020, 1), (2020, 1)) == 1


def test_null_end_resolves_to_as_of():
    """T-UNIT-03 [A-01]"""
    span = N.job_span(Job(company="X", start="2026-01", end=None), as_of=(2026, 12))
    assert span.end == (2026, 12) and span.months == 12 and span.valid


def test_overlapping_jobs_are_merged():
    """T-UNIT-04 [A-02]"""
    p = Profile(id="p", jobs=[Job(start="2018-01", end="2020-12"), Job(start="2020-06", end="2022-06")])
    assert N.computed_months(p, as_of=(2026, 12)) == 54


def test_invalid_dates_excluded_and_reported():
    """T-UNIT-05 [EVID-05]"""
    p = Profile(
        id="p",
        jobs=[
            Job(start="2020-01", end="2020-12"),
            Job(start="2023-05", end="2021-01"),  # end before start
            Job(start="2027-03", end=None),  # future start
            Job(start="sometime", end="2022-01"),  # unparseable
        ],
    )
    assert N.computed_months(p, as_of=(2026, 12)) == 12
    assert sorted(N.date_contradictions(p, as_of=(2026, 12))) == [1, 2, 3]


@pytest.mark.parametrize("raw", ["Bangalore", "BLR", "bengaluru", "Bengaluru, KA", " Bengaluru, Karnataka "])
def test_city_canonicalisation(raw):
    """T-UNIT-06 [BRIEF-06]"""
    assert N.canonical_city(raw) == "bengaluru"


def test_city_unknown_and_missing():
    """T-UNIT-06 [BRIEF-06]"""
    assert N.canonical_city(None) is None
    assert N.canonical_city("Atlantis") == "atlantis"
    assert N.city_country("pune") == "india" and N.city_country("dubai") == "uae"


@pytest.mark.parametrize(
    "raw,canon",
    [("Apache Kafka", "kafka"), ("k8s", "kubernetes"), ("J2EE", "java"), ("Java 8", "java"),
     ("golang", "go"), ("Postgres", "postgresql"), ("C++", "cpp"), ("Spring Boot", "spring")],
)
def test_skill_canonicalisation(raw, canon):
    """T-UNIT-07 [BRIEF-06]"""
    assert N.canonical_skill(raw) == canon


def test_skill_mentions_in_text_respect_word_boundaries():
    """T-UNIT-07 [BRIEF-06]: JavaScript is not Java; scalable is not Scala."""
    found = N.skills_in_text("Built scalable JavaScript UIs and Apache Kafka consumers in Java/J2EE")
    assert "kafka" in found and "java" in found
    assert "scala" not in found
    assert "javascript" in found
    assert "java" not in N.skills_in_text("Wrote JavaScript only")


def test_synonyms_never_include_adjacent():
    """T-UNIT-08 [AGENT-06]"""
    syn = N.synonyms("kafka")
    assert "apache kafka" in syn
    assert not ({"rabbitmq", "pulsar", "kinesis"} & set(syn))


def test_adjacency_map_is_separate():
    """T-UNIT-09 [AGENT-05]"""
    assert {"pulsar", "kinesis", "rabbitmq"} <= set(N.adjacent("kafka"))
    assert "cpp" in N.adjacent("rust")
    assert N.adjacent("nonexistent-skill") == []

"""Checks on the measurement code and on the structure of the CI files themselves."""

import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "analysis"))

import concepts as C
import lockin as L
import measure as M

STEPS = {"lint", "test", "integration", "build", "release"}


@pytest.fixture(scope="module")
def sets():
    return L.load_all()


@pytest.mark.parametrize(
    ("line", "provider", "expected"),
    [
        ("- run: pip install -r requirements-dev.txt -e .", "github", "payload"),
        ("script: [sh ci.sh lint]", "gitlab", "payload"),
        ("steps { sh 'sh ci.sh lint' }", "jenkins", "payload"),
        ("stage('pytest') {", "jenkins", "glue"),
        ("cache: pip", "github", "glue"),
        (
            "- uses: actions/checkout@3d3c42e5aac5ba805825da76410c181273ba90b1",
            "github",
            "marketplace",
        ),
        ("- task: Cache@2", "azure", "marketplace"),
        ("python: circleci/python@4.0.1", "circleci", "marketplace"),
        ("- docker#v5.14.0:", "buildkite", "marketplace"),
        ("- pipe: atlassian/pypi-publish:0.3.1", "bitbucket", "marketplace"),
        (
            "withCredentials([string(credentialsId: 'pypi-token', variable: 'PYPI_TOKEN')]) {",
            "jenkins",
            "marketplace",
        ),
        ("- cp -r $(Pipeline.Workspace)/dist dist && sh ci.sh release", "azure", "payload"),
    ],
)
def test_classify(line, provider, expected):
    assert L.classify(line, provider) == expected


def test_comment_stripping_respects_quotes():
    line = 'key: "a # not a comment"  # comment'
    assert L.strip_comment(line, "#") == 'key: "a # not a comment"'
    assert L.strip_comment("x: 1#2", "#") == "x: 1#2"


def test_copy_share():
    assert L.copy_share(["a", "b", "b"], ["b", "b", "c", "d"]) == 0.5
    assert L.copy_share(["a"], []) == 0.0


def test_every_provider_has_both_styles(sets):
    for style in L.STYLES:
        for p in L.PROVIDERS:
            assert sets[(style, p)].lines, (style, p)


def test_thin_files_call_every_ci_step(sets):
    for p in L.PROVIDERS:
        called = set()
        for cmd in sets[("thin", p)].commands:
            called.update(re.findall(r"sh ci\.sh (\w+)", cmd))
        assert called == STEPS, p


def test_ci_sh_defines_every_step():
    text = (ROOT / "ci.sh").read_text()
    for step in STEPS:
        assert re.search(rf"^\s*{step}\)", text, re.MULTILINE), step


def test_thin_is_shorter_everywhere(sets):
    for p in L.PROVIDERS:
        assert len(sets[("thin", p)].lines) < len(sets[("native", p)].lines), p


@pytest.mark.parametrize("style", L.STYLES)
def test_jenkinsfiles_are_balanced(style):
    text = (L.PIPELINES / style / "jenkins" / "Jenkinsfile").read_text()
    code = re.sub(r"'[^'\n]*'|\"[^\"\n]*\"", "", text)
    for o, c in ("{}", "()", "[]"):
        assert code.count(o) == code.count(c), (style, o)


def test_grid_is_complete_and_sourced():
    keys = {k for k, _ in C.CONCEPTS}
    assert set(C.GRID) == keys
    for concept, row in C.GRID.items():
        assert set(row) == set(L.PROVIDERS), concept
        for provider, (cat, note, src) in row.items():
            assert cat in C.CATEGORIES, (concept, provider)
            assert note
            if src is not None:
                assert src in C.S, (concept, provider, src)
    assert set(C.OUTSIDE) == set(L.PROVIDERS)


def test_utc_drift_matches_dst_calendar():
    # 2027 summer time in the EU runs from 28 March to 31 October: 217 days start at UTC+2.
    assert M.utc_drift_days(2027, 2, 17, "Europe/Berlin", 3) == 217
    assert M.utc_drift_days(2027, 1, 17, "Europe/Berlin", 3) == 365 - 217

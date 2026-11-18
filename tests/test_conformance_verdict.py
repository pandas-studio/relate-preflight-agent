"""The conformance verdict (conformance/run.py) on synthetic JUnit reports."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "conformance_run", Path(__file__).resolve().parent.parent / "conformance" / "run.py"
)
run = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(run)

RO = "tests/test_config.py::test_neo4j_read_only_session_rejects_writes"
NOTE = "tests/test_config.py::test_neo4j_does_not_report_names_the_graph_does_not_hold"


def report(tmp_path: Path, *, passed: int, failures: dict, errors=(), skipped=()) -> Path:
    cases = [f'<testcase classname="tests.test_a" name="p{i}"/>' for i in range(passed)]
    for tid, message in failures.items():
        module, name = tid.split("::")
        classname = module.removesuffix(".py").replace("/", ".")
        cases.append(
            f'<testcase classname="{classname}" name="{name}">'
            f'<failure message="{message}">x</failure></testcase>'
        )
    cases += [
        f'<testcase classname="tests.test_b" name="{e}"><error message="boom"/></testcase>'
        for e in errors
    ]
    cases += [
        f'<testcase classname="tests.test_c" name="{s}"><skipped/></testcase>' for s in skipped
    ]
    path = tmp_path / "junit.xml"
    path.write_text(f"<testsuites><testsuite>{''.join(cases)}</testsuite></testsuites>")
    return path


GOOD = {
    RO: "Failed: DID NOT RAISE ClientError",
    NOTE: "AssertionError: assert [] == [&lt;Notificatio...DEPRECATION'&gt;]\nmore",
}


def judge(path: Path, returncode: int = 1) -> bool:
    return run.verdict(returncode, run.junit_results(path), run.expected_failures(), "t")[0]


def test_baseline_passes(tmp_path):
    assert judge(report(tmp_path, passed=386, failures=GOOD))


@pytest.mark.parametrize(
    "case",
    [
        dict(passed=0, failures=GOOD),
        dict(passed=385, failures=GOOD),
        dict(passed=386, failures={RO: GOOD[RO]}),
        dict(passed=386, failures={RO: "RuntimeError: unrelated", NOTE: GOOD[NOTE]}),
        dict(passed=386, failures={**GOOD, "tests/test_x.py::test_other": "AssertionError"}),
        dict(passed=386, failures=GOOD, errors=["e1"]),
        dict(passed=386, failures=GOOD, skipped=["s1"]),
    ],
    ids=[
        "no passes",
        "one pass short",
        "expected failure passed",
        "unrelated exception",
        "extra failure",
        "an error",
        "a skip",
    ],
)
def test_deviations_fail(tmp_path, case):
    assert not judge(report(tmp_path, **case))


def test_wrong_exit_status_fails(tmp_path):
    assert not judge(report(tmp_path, passed=386, failures=GOOD), returncode=0)


def test_class_based_test_ids(tmp_path):
    path = tmp_path / "junit.xml"
    path.write_text(
        '<testsuite><testcase classname="tests.test_x.TestThing" name="test_y">'
        '<failure message="m"/></testcase></testsuite>'
    )
    assert set(run.junit_results(path)["failed"]) == {"tests/test_x.py::TestThing::test_y"}

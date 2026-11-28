"""Offline evaluation runner executing every scenario test once without network access."""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import unittest
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from scripts.evaluation_scenarios import SCENARIOS  # noqa: E402

_ORIG_SOCKET = socket.socket
_ORIG_CREATE_CONNECTION = socket.create_connection
_LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


def block_network() -> None:
    """Patch socket so any connection outside localhost raises OSError."""

    class OfflineSocket(_ORIG_SOCKET):  # type: ignore[misc,valid-type]
        def connect(self, address: Any) -> Any:
            host = address[0] if isinstance(address, tuple) and address else ""
            if str(host) not in _LOCAL_HOSTS:
                raise OSError(f"Network access is blocked during offline evaluation ({address!r}).")
            return super().connect(address)

        def connect_ex(self, address: Any) -> int:
            host = address[0] if isinstance(address, tuple) and address else ""
            if str(host) not in _LOCAL_HOSTS:
                raise OSError(f"Network access is blocked during offline evaluation ({address!r}).")
            return super().connect_ex(address)

    def _blocked_create_connection(address: Any, *args: Any, **kwargs: Any) -> Any:
        host = address[0] if isinstance(address, tuple) and address else ""
        if str(host) not in _LOCAL_HOSTS:
            raise OSError(f"Network access is blocked during offline evaluation ({address!r}).")
        return _ORIG_CREATE_CONNECTION(address, *args, **kwargs)

    socket.socket = OfflineSocket  # type: ignore[misc]
    socket.create_connection = _blocked_create_connection  # type: ignore[assignment]


class RecordingResult(unittest.TestResult):
    """Unittest result collector recording outcome and one-line reason per test ID."""

    def __init__(self) -> None:
        super().__init__()
        self.outcomes: dict[str, tuple[str, str]] = {}

    def _first_line(self, err: Any) -> str:
        _, exc_value, _ = err
        text = str(exc_value).strip().splitlines()
        return text[0] if text else exc_value.__class__.__name__

    def addSuccess(self, test: unittest.TestCase) -> None:
        super().addSuccess(test)
        tid = test.id()
        if tid not in self.outcomes:
            self.outcomes[tid] = ("passed", "")

    def addFailure(self, test: unittest.TestCase, err: Any) -> None:
        super().addFailure(test, err)
        self.outcomes[test.id()] = ("failed", self._first_line(err))

    def addError(self, test: unittest.TestCase, err: Any) -> None:
        super().addError(test, err)
        self.outcomes[test.id()] = ("error", self._first_line(err))

    def addSkip(self, test: unittest.TestCase, reason: str) -> None:
        super().addSkip(test, reason)
        self.outcomes[test.id()] = ("skipped", reason or "skipped")

    def addSubTest(
        self,
        test: unittest.TestCase,
        subtest: unittest.TestCase,
        err: Any,
    ) -> None:
        super().addSubTest(test, subtest, err)
        if err is not None:
            self.outcomes[test.id()] = ("failed", self._first_line(err))


def load_tests(
    test_ids: list[str],
) -> tuple[unittest.TestSuite, dict[str, str]]:
    """Load each test ID individually; record missing or broken IDs as load errors."""
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    load_errors: dict[str, str] = {}

    for tid in test_ids:
        try:
            loaded = loader.loadTestsFromName(tid)
            if loaded.countTestCases() == 0:
                load_errors[tid] = "Test ID resolved to zero test cases."
            else:
                suite.addTests(loaded)
        except Exception as exc:
            load_errors[tid] = f"Load error: {exc}"

    return suite, load_errors


def evaluate() -> dict[str, Any]:
    """Run all scenario tests once offline and compute the structured evaluation report."""
    os.environ["GROQ_API_KEY"] = ""
    os.environ["HF_HUB_OFFLINE"] = "1"
    block_network()

    unique_ids: list[str] = []
    seen: set[str] = set()
    for scenario in SCENARIOS:
        for tid in scenario.tests:
            if tid not in seen:
                seen.add(tid)
                unique_ids.append(tid)

    suite, load_errors = load_tests(unique_ids)
    result = RecordingResult()
    suite.run(result)

    scenario_reports: list[dict[str, Any]] = []
    scenarios_passed = 0
    total_test_links = 0
    passed_test_links = 0

    for scenario in SCENARIOS:
        tests_passed = 0
        failures: list[dict[str, str]] = []

        for tid in scenario.tests:
            total_test_links += 1
            if tid in load_errors:
                failures.append({"test_id": tid, "status": "load_error", "reason": load_errors[tid]})
                continue
            outcome = result.outcomes.get(tid)
            if outcome is None:
                failures.append({"test_id": tid, "status": "not_run", "reason": "Test did not run."})
                continue
            status, reason = outcome
            if status == "passed":
                tests_passed += 1
                passed_test_links += 1
            else:
                failures.append({"test_id": tid, "status": status, "reason": reason})

        passed = len(scenario.tests) > 0 and tests_passed == len(scenario.tests) and not failures
        if passed:
            scenarios_passed += 1

        scenario_reports.append(
            {
                "number": scenario.number,
                "name": scenario.name,
                "category": scenario.category,
                "checks": scenario.checks,
                "tests": list(scenario.tests),
                "tests_total": len(scenario.tests),
                "tests_passed": tests_passed,
                "passed": passed,
                "failures": failures,
            }
        )

    total_scenarios = len(SCENARIOS)
    pass_percentage = (
        round((scenarios_passed / total_scenarios) * 100.0, 1)
        if total_scenarios > 0
        else 0.0
    )

    return {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "offline": True,
        "totals": {
            "scenarios_total": total_scenarios,
            "scenarios_passed": scenarios_passed,
            "scenarios_failed": total_scenarios - scenarios_passed,
            "pass_percentage": pass_percentage,
            "unique_tests_total": len(unique_ids),
            "test_links_total": total_test_links,
            "test_links_passed": passed_test_links,
        },
        "scenarios": scenario_reports,
    }


def short(test_id: str) -> str:
    """Shorten a dotted unittest ID to Class.method for console output."""
    parts = test_id.split(".")
    return ".".join(parts[-2:]) if len(parts) >= 2 else test_id


def print_report(report: dict[str, Any]) -> None:
    """Print a clean console summary grouped by scenario category."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in report["scenarios"]:
        grouped[item["category"]].append(item)

    print("Mini ClassBuild — Offline Evaluation Report")
    print("=" * 64)
    for category, items in grouped.items():
        print(f"\n[{category}]")
        for item in items:
            badge = "PASS" if item["passed"] else "FAIL"
            print(
                f"  #{item['number']:02d} [{badge}] {item['name']} "
                f"({item['tests_passed']}/{item['tests_total']} tests)"
            )
            for fail in item["failures"]:
                print(
                    f"        - {short(fail['test_id'])} ({fail['status']}): {fail['reason']}"
                )

    totals = report["totals"]
    print("\n" + "=" * 64)
    print(
        f"Scenarios: {totals['scenarios_passed']}/{totals['scenarios_total']} passed "
        f"({totals['pass_percentage']:.1f}%)"
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point supporting --no-json and --output-dir."""
    parser = argparse.ArgumentParser(description="Run Mini ClassBuild offline evaluation.")
    parser.add_argument(
        "--no-json",
        action="store_true",
        help="Print console report only without writing JSON files.",
    )
    parser.add_argument(
        "--output-dir",
        default="evaluation_results",
        help="Directory where JSON evaluation reports are written.",
    )
    args = parser.parse_args(argv)

    report = evaluate()
    print_report(report)

    if not args.no_json:
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
        timestamped = out_dir / f"evaluation-{stamp}.json"
        latest = out_dir / "latest.json"
        payload = json.dumps(report, indent=2, ensure_ascii=False)
        timestamped.write_text(payload, encoding="utf-8")
        latest.write_text(payload, encoding="utf-8")
        print(f"Saved JSON report to: {timestamped} and {latest}")

    return 0 if report["totals"]["scenarios_failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

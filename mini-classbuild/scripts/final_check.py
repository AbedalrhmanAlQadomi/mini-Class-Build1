"""One-command offline project verification script (Step 12)."""

from __future__ import annotations

import argparse
import importlib
import importlib.metadata
import os
import re
import subprocess
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

_PACKAGE_IMPORTS = {
    "groq": "groq",
    "python-dotenv": "dotenv",
    "streamlit": "streamlit",
    "pydantic": "pydantic",
    "pypdf": "pypdf",
    "sentence-transformers": "sentence_transformers",
    "numpy": "numpy",
}


@dataclass(frozen=True)
class CheckResult:
    """Outcome of one verification check."""

    name: str
    passed: bool
    summary: str
    details: str = ""


def _version_tuple(raw: str) -> tuple[int, ...]:
    nums = [int(part) for part in re.findall(r"\d+", raw)]
    return tuple(nums) if nums else (0,)


def parse_requirements(path: Path) -> list[tuple[str, str | None, str | None]]:
    """Read package names, minimum versions (>=), and upper bounds (<) from requirements.txt."""
    reqs: list[tuple[str, str | None, str | None]] = []
    if not path.exists():
        return reqs
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        match = re.match(r"^([A-Za-z0-9_.-]+)(.*)$", line)
        if not match:
            continue
        name = match.group(1).strip()
        spec = match.group(2).strip()
        min_ver: str | None = None
        max_ver: str | None = None
        for token in spec.split(","):
            token = token.strip()
            if token.startswith(">="):
                min_ver = token[2:].strip()
            elif token.startswith("<") and not token.startswith("<="):
                max_ver = token[1:].strip()
        reqs.append((name, min_ver, max_ver))
    return reqs


def child_environment() -> dict[str, str]:
    """Copy environment with GROQ_API_KEY blank and HF_HUB_OFFLINE=1."""
    env = dict(os.environ)
    env["GROQ_API_KEY"] = ""
    env["HF_HUB_OFFLINE"] = "1"
    return env


def run(command: list[str], timeout: int = 180) -> tuple[int, str, float]:
    """Run a command in the project root with a timeout; return (exit_code, output, duration)."""
    start = time.monotonic()
    try:
        proc = subprocess.run(
            command,
            cwd=str(PROJECT_ROOT),
            env=child_environment(),
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        combined = (proc.stdout or "") + (proc.stderr or "")
        return proc.returncode, combined.strip(), time.monotonic() - start
    except subprocess.TimeoutExpired as exc:
        out = ((exc.stdout or "") if isinstance(exc.stdout, str) else "") + (
            (exc.stderr or "") if isinstance(exc.stderr, str) else ""
        )
        return 124, f"Command timed out after {timeout}s.\n{out}".strip(), time.monotonic() - start


def check_python() -> CheckResult:
    """Verify Python 3.11+ is active."""
    ver = sys.version_info
    ok = (ver.major, ver.minor) >= (3, 11)
    ver_str = f"{ver.major}.{ver.minor}.{ver.micro}"
    return CheckResult(
        name="Python version",
        passed=ok,
        summary=f"Python {ver_str}" + (" (OK)" if ok else " (requires 3.11+)"),
        details=sys.executable,
    )


def check_dependencies() -> CheckResult:
    """Verify every package in requirements.txt is installed, meets version bounds, and imports."""
    req_path = PROJECT_ROOT / "requirements.txt"
    reqs = parse_requirements(req_path)
    if not reqs:
        return CheckResult(
            name="Dependencies",
            passed=False,
            summary="requirements.txt missing or empty",
            details=str(req_path),
        )

    issues: list[str] = []
    details_lines: list[str] = []

    for pkg_name, min_ver, max_ver in reqs:
        try:
            installed_ver = importlib.metadata.version(pkg_name)
        except importlib.metadata.PackageNotFoundError:
            issues.append(f"{pkg_name}: not installed")
            continue

        v_inst = _version_tuple(installed_ver)
        if min_ver and v_inst < _version_tuple(min_ver):
            issues.append(f"{pkg_name}: {installed_ver} < {min_ver}")
            continue
        if max_ver and v_inst >= _version_tuple(max_ver):
            issues.append(f"{pkg_name}: {installed_ver} >= {max_ver} (upper bound <{max_ver})")
            continue

        import_name = _PACKAGE_IMPORTS.get(pkg_name.lower(), pkg_name.replace("-", "_"))
        try:
            importlib.import_module(import_name)
        except Exception as exc:
            issues.append(f"{pkg_name}: import failed ({exc})")
            continue

        details_lines.append(f"{pkg_name}=={installed_ver} (OK)")

    if issues:
        return CheckResult(
            name="Dependencies",
            passed=False,
            summary=f"{len(issues)} issue(s): " + "; ".join(issues[:3]),
            details="\n".join(details_lines + issues),
        )
    return CheckResult(
        name="Dependencies",
        passed=True,
        summary=f"All {len(reqs)} requirements installed and importable",
        details="\n".join(details_lines),
    )


def check_unit_tests() -> CheckResult:
    """Run the full unittest suite via unittest discover."""
    code, output, duration = run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-t", ".", "-v"]
    )
    match = re.search(r"Ran (\d+) tests?", output)
    count = match.group(1) if match else "?"
    summary = (
        f"Ran {count} tests in {duration:.1f}s (OK)"
        if code == 0
        else f"Unit tests failed (exit {code}, {duration:.1f}s)"
    )
    return CheckResult("Unit tests", code == 0, summary, output)


def check_evaluation() -> CheckResult:
    """Run the offline evaluation suite without writing JSON files."""
    code, output, duration = run(
        [sys.executable, "scripts/run_evaluation.py", "--no-json"]
    )
    match = re.search(r"Scenarios:\s+(\d+/\d+\s+passed\s+\([^)]+\))", output)
    summary = (
        f"{match.group(1)} ({duration:.1f}s)"
        if match
        else (f"Passed ({duration:.1f}s)" if code == 0 else f"Failed (exit {code})")
    )
    return CheckResult("Offline evaluation", code == 0, summary, output)


def check_end_to_end() -> CheckResult:
    """Run the full offline end-to-end workflow test."""
    code, output, duration = run(
        [sys.executable, "-m", "unittest", "tests.test_end_to_end", "-v"]
    )
    summary = (
        f"End-to-end workflow passed ({duration:.1f}s)"
        if code == 0
        else f"End-to-end workflow failed (exit {code})"
    )
    return CheckResult("End-to-end test", code == 0, summary, output)


CHECKS: list[tuple[str, Callable[[], CheckResult], bool]] = [
    ("Python version", check_python, False),
    ("Dependencies", check_dependencies, False),
    ("Unit tests", check_unit_tests, True),
    ("Offline evaluation", check_evaluation, True),
    ("End-to-end test", check_end_to_end, True),
]


def main(argv: list[str] | None = None) -> int:
    """Execute all configured verification checks and print a pass/fail summary."""
    parser = argparse.ArgumentParser(description="Run final offline checks for Mini ClassBuild.")
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show full command output for every check.",
    )
    args = parser.parse_args(argv)

    results: list[CheckResult] = []
    deps_ok = True

    for name, fn, needs_deps in CHECKS:
        if needs_deps and not deps_ok:
            results.append(
                CheckResult(
                    name=name,
                    passed=False,
                    summary="Skipped because required dependencies are missing.",
                )
            )
            continue
        res = fn()
        if name == "Dependencies":
            deps_ok = res.passed
        results.append(res)

    print("Mini ClassBuild — Final Verification Summary")
    print("=" * 64)
    for res in results:
        badge = "PASS" if res.passed else "FAIL"
        print(f"[{badge}] {res.name}: {res.summary}")
        if args.verbose and res.details:
            print("-" * 64)
            print(res.details)
            print("-" * 64)

    passed_count = sum(1 for r in results if r.passed)
    print("=" * 64)
    print(f"Result: {passed_count}/{len(results)} checks passed.")
    return 0 if passed_count == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())

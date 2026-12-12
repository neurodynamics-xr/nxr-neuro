#!/usr/bin/env python3
"""CI test selection: which tests a change reaches, and which targets to build for them. Run after `cmake` configure (needs `ctest --show-only`).

    tools/ci_select.py --base SHA --head SHA [--exclude-slow]     prints CTEST_NAMES=<regex> and BUILD_TARGETS=<targets|all> (append to $GITHUB_ENV)
    tools/ci_select.py --all [--exclude-slow]                     everything (CTEST_NAMES empty, BUILD_TARGETS=all)
    ... --since SHA --carry FILE        a later run of the same pull request: only what changed since SHA (the head the previous run tested), plus the
                                        tests that run left unpassed (FILE: one name a line, or ALL); a fix never reruns what already passed
    ... --write-selection FILE          the selected names, one a line (ALL for everything): what stays pending until this run's tests pass

Rules (CONTRIBUTING.md, Continuous integration):
- a changed TEST source (`*/test/<stem>.cpp`) selects only that test; other files under a test folder (data, goldens, helpers, the .cmake) select their library's tests;
- a changed library source selects that library's tests (every kind) plus the INTEGRATION tests of the libraries that depend on it;
- a change to `tests/kinds.tsv` selects the tests whose rows it adds or edits;
- the guards (kind `guard`) always run; a shared build file (top-level CMakeLists.txt, .gitmodules, cmake/) selects everything. A change to the CI workflows or
  to this script selects the guards only: the run itself is their test.
"""
from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tests as T  # noqa: E402

# library label -> libraries that depend on it (their integration tests run)
DEPENDENTS = {
    "compute": ["pipelines_expression", "pipelines", "cli"],
    "instrument": ["pipelines", "cli"],
    "io_formats": ["io", "pipelines", "cli"],
    "io": ["pipelines", "cli"],
    "pipelines_expression": ["pipelines", "cli"],
    "pipelines": ["cli"],
    "cli": [],
}
PREFIXES = [("compute/", "compute"), ("instrument/", "instrument"), ("io/formats/", "io_formats"), ("io/", "io"), ("pipelines/expression/", "pipelines_expression"),
            ("pipelines/", "pipelines"), ("cli/", "cli")]


def lib_of(f: str) -> str | None:
    return next((lab for pre, lab in PREFIXES if f.startswith(pre)), None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base"); ap.add_argument("--head"); ap.add_argument("--all", action="store_true"); ap.add_argument("--exclude-slow", action="store_true")
    ap.add_argument("--since"); ap.add_argument("--carry"); ap.add_argument("--write-selection")
    a = ap.parse_args()
    ts = T.tests()
    pool = [t for t in ts if not (a.exclude_slow and "slow" in T.labels_of(t))]

    def everything(why: str) -> None:
        print(f"scope: all ({why})", file=sys.stderr)
        print("CTEST_NAMES="); print("BUILD_TARGETS=all")
        if a.write_selection:
            Path(a.write_selection).write_text("ALL\n")

    if a.all or not (a.base and a.head) or set(a.base) == {"0"}:
        everything("asked for"); return
    carried: set[str] = set()
    if a.carry and Path(a.carry).exists():
        lines = {x.strip() for x in Path(a.carry).read_text().splitlines() if x.strip()}
        if "ALL" in lines:
            everything("the previous run of this pull request left everything unpassed"); return
        carried = {n for n in lines if any(t["name"] == n for t in pool)}
    # the range: since the head the previous run tested (when it is an ancestor of this head), otherwise the whole pull request
    lo = a.base
    if a.since and subprocess.run(["git", "merge-base", "--is-ancestor", a.since, a.head], capture_output=True).returncode == 0:
        lo = a.since
        print(f"since {a.since[:12]} (the previous run's head); carried unpassed: {len(carried)}", file=sys.stderr)
    changed = subprocess.run(["git", "diff", "--name-only", f"{lo}...{a.head}"], capture_output=True, text=True, check=True).stdout.split()
    names: set[str] = {t["name"] for t in pool if "guard" in T.labels_of(t)} | carried
    allscope = False
    libs: set[str] = set()
    for f in changed:
        if f in ("CMakeLists.txt", ".gitmodules") or f.startswith("cmake/"):
            allscope = True; continue
        if f == "tests/kinds.tsv":
            # the kinds table only labels tests: the rows this change adds or edits select those tests (the guards run anyway)
            diff = subprocess.run(["git", "diff", "-U0", f"{a.base}...{a.head}", "--", f], capture_output=True, text=True, check=True).stdout
            for line in diff.splitlines():
                if line.startswith("+") and not line.startswith("+++") and line[1:].strip() and not line[1:].startswith("#"):
                    n = line[1:].split("\t")[0]
                    if any(t["name"] == n for t in pool): names.add(n)   # only a test this run may build and run (a test made slow leaves the pull-request pool)
            continue
        if f == "tools/gen_record_rows.py":
            libs.add("io"); continue
        if f.startswith(("bindings/", "docs/", "tools/", ".github/")) or "/" not in f or f.endswith(".md"):
            continue
        lib = lib_of(f)
        if lib is None:
            allscope = True; continue
        p = Path(f)
        if "test" in p.parts and p.suffix == ".cpp":
            hit = [t["name"] for t in pool if (t.get("command") or []) and "-P" not in t["command"] and Path(t["command"][0]).name == p.stem]
            if hit:
                names.update(hit); continue
        libs.add(lib)
    if allscope:
        everything("a shared build file changed"); return
    for lib in libs:
        for t in pool:
            lab = T.labels_of(t)
            if lib in lab or ("integration" in lab and any(lib in DEPENDENTS and (lab & {d}) for d in DEPENDENTS[lib])):
                names.add(t["name"])
    sel = [t for t in pool if t["name"] in names]
    print(f"scope: {len(sel)} tests; libraries {sorted(libs)}", file=sys.stderr)
    print("CTEST_NAMES=^(" + "|".join(re.escape(n) for n in sorted(names)) + ")$")
    if a.write_selection:
        Path(a.write_selection).write_text("".join(n + "\n" for n in sorted(names)))
    # every selected test must have its target built, or ctest reports it `Not Run` and the job fails (milestone #277's macOS job: 141 selected tests had
    # no command in ctest's listing nor in the registration, so only the command line was built); a test whose target is not known builds everything
    by_name = [t["name"] for t in sel if not (t.get("command") or [])]
    if by_name:
        print(f"{len(by_name)} selected test(s) had no command in ctest's listing or the registration; their targets are taken by name from build.ninja", file=sys.stderr)
    unknown = T.untargeted(sel)
    if unknown:
        print(f"{len(unknown)} selected test(s) with no known build target (e.g. {', '.join(unknown[:5])}): building all", file=sys.stderr)
        print("BUILD_TARGETS=all")
        return
    print("BUILD_TARGETS=" + " ".join(T.targets_for(sel)))


if __name__ == "__main__":
    main()

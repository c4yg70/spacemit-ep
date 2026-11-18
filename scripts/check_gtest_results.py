#!/usr/bin/env python3
"""Check all gtest JSON result files in a directory and report statistics.

Usage:
    python3 check_gtest_results.py <result_dir>

Exit code:
    0  - all tests passed
    -1 - at least one test failed or errored
"""

import argparse
import json
import os
import sys


def parse_args():
    parser = argparse.ArgumentParser(
        description="Check all gtest JSON result files in a directory and report statistics."
    )
    parser.add_argument(
        "result_dir",
        help="Directory containing gtest JSON output files",
    )
    return parser.parse_args()


def parse_gtest_json(filepath):
    """Parse a single gtest JSON output file.

    Returns (total, passed, skipped, failed_list) where failed_list contains
    tuples of (test_name, status, reason).
    """
    with open(filepath, "r") as f:
        data = json.load(f)

    total = 0
    passed = 0
    skipped = 0
    failed_list = []

    for suite in data.get("testsuites", []):
        suite_name = suite.get("name", "UnknownSuite")
        for case in suite.get("testsuite", []):
            total += 1
            case_name = f"{suite_name}.{case.get('name', 'Unknown')}"
            status = case.get("result", "UNKNOWN")
            if status == "COMPLETED" and "failures" not in case:
                passed += 1
            elif status == "SKIPPED":
                skipped += 1
            else:
                reason = ""
                failures = case.get("failures", [])
                if failures:
                    reason = failures[0].get("failure", "")[:120]
                failed_list.append((case_name, status, reason))

    return total, passed, skipped, failed_list


def main():
    args = parse_args()
    result_dir = args.result_dir

    if not os.path.isdir(result_dir):
        print(f"Error: '{result_dir}' is not a valid directory")
        sys.exit(-1)

    json_files = sorted(
        f for f in os.listdir(result_dir) if f.endswith(".json")
    )

    if not json_files:
        print(f"No JSON files found in '{result_dir}'")
        sys.exit(-1)

    grand_total = 0
    grand_passed = 0
    grand_skipped = 0
    all_failures = []

    for jf in json_files:
        filepath = os.path.join(result_dir, jf)
        try:
            total, passed, skipped, failed_list = parse_gtest_json(filepath)
        except (json.JSONDecodeError, KeyError) as e:
            print(f"[ERROR] Failed to parse '{jf}': {e}")
            all_failures.append((jf, "PARSE_ERROR", str(e)))
            continue

        failed = total - passed - skipped
        grand_total += total
        grand_passed += passed
        grand_skipped += skipped

        status_str = "PASS" if failed == 0 else "FAIL"
        print(
            f"[{status_str}] {jf}: {total} tests, {passed} passed, {failed} failed, {skipped} skipped")

        for name, status, reason in failed_list:
            all_failures.append((name, status, reason))
            print(f"       FAILED: {name} ({status})")
            if reason:
                print(f"               {reason}")

    # Summary
    grand_failed = grand_total - grand_passed - grand_skipped + sum(
        1 for _, s, _ in all_failures if s == "PARSE_ERROR"
    )
    print("\n" + "=" * 60)
    print(f"Total : {grand_total}")
    print(f"Passed: {grand_passed}")
    print(f"Skipped: {grand_skipped}")
    print(f"Failed: {grand_failed}")

    if any(s == "PARSE_ERROR" for _, s, _ in all_failures):
        parse_errors = sum(1 for _, s, _ in all_failures if s == "PARSE_ERROR")
        print(f"Parse Errors: {parse_errors} file(s)")
    print("=" * 60)

    if all_failures:
        print("\nRESULT: FAILED")
        sys.exit(-1)
    else:
        print("\nRESULT: PASSED")
        sys.exit(0)


if __name__ == "__main__":
    main()

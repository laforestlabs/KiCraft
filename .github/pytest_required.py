"""Fail a mandatory pytest lane if a selected test was skipped or xfailed."""

import sys

import pytest


class RequiredTests:
    skipped = False

    def pytest_runtest_logreport(self, report):
        if report.skipped:
            self.skipped = True

    pytest_collectreport = pytest_runtest_logreport


if __name__ == "__main__":
    required = RequiredTests()
    status = pytest.main(["-q", "-rsx", *sys.argv[1:]], plugins=[required])
    if required.skipped:
        print("A mandatory test did not run to completion.", file=sys.stderr)
    sys.exit(status or required.skipped)

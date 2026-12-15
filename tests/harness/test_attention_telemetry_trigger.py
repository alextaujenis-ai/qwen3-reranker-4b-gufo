#!/usr/bin/env python3
"""Tests for when the attention route line is printed.

`ReportAttentionRoute` (src/hip/runner.cpp) restates the WMMA/scalar route on
stderr. A served gate reads that line to know which kernel answered its own
traffic, so the trigger has to fire on anything that makes the previous line
stale: a route change in either direction, a change of pack size, or the
restatement cadence while nothing changes. The pack-size clause is what covers
a shape ramp -- a sweep that walks 1664 -> 8205 rows on the same route would
otherwise go silent for a whole cadence interval and leave the log's `rows=`
describing a forward the server stopped running.

The cadence reads the process-wide forward count, not the per-request one:
`forward_count_` resets at the top of every ScoreRows, so it is always 1 inside
a forward and a cadence built on it could never fire.

This models that predicate in pure integers and asserts a table of cases.

Run: python3 -m unittest discover -s tests/harness
"""
import os
import re
import unittest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RUNNER = os.path.join(REPO, "src", "hip", "runner.cpp")

with open(RUNNER) as _fh:
    RUNNER_SOURCE = _fh.read()


def constant(name):
    """The `constexpr std::size_t <name>{<n>};` declared in runner.cpp."""
    found = re.search(r"\b%s\s*\{\s*(\d+)u?\s*\}" % name, RUNNER_SOURCE)
    if found is None:
        raise AssertionError("%s is not declared in runner.cpp" % name)
    return int(found.group(1))


TELEMETRY_EVERY = constant("kAttentionTelemetryEveryForwards")


class RouteTelemetry:
    """Replica of ReportAttentionRoute's trigger and its two state fields."""

    def __init__(self, every=TELEMETRY_EVERY):
        self.every = every
        self.route_state = -1   # -1 until the first forward reports
        self.rows_state = 0
        self.forwards_total = 0
        self.lines = []

    def forward(self, launches, rows):
        # ScoreRows bumps the counters before the layer loop, so the forward
        # being reported is already counted in forwards_total.
        self.forwards_total += 1
        route = 1 if launches > 0 else 0
        route_changed = route != self.route_state
        rows_changed = rows != self.rows_state
        due = self.forwards_total % self.every == 0
        if not route_changed and not rows_changed and not due:
            return None
        self.route_state = route
        self.rows_state = rows
        line = {"route": "wmma" if route == 1 else "scalar", "rows": rows,
                "launches_fwd": launches, "forwards_total": self.forwards_total}
        if route != 1:
            line["reason"] = "launcher_refused"
        self.lines.append(line)
        return line


class DuePredicate(unittest.TestCase):
    def test_first_forward_reports_even_off_cadence(self):
        # route_state starts at -1, so the opening forward is a route change.
        reported = RouteTelemetry().forward(launches=36, rows=1664)
        self.assertIsNotNone(reported)
        self.assertEqual(reported["route"], "wmma")

    def test_route_flip_both_ways_reports(self):
        telemetry = RouteTelemetry()
        telemetry.forward(launches=36, rows=1664)
        self.assertEqual(telemetry.forward(launches=0, rows=1664)["route"],
                         "scalar")
        self.assertEqual(telemetry.forward(launches=36, rows=1664)["route"],
                         "wmma")

    def test_rows_change_reports_while_the_route_holds(self):
        # The clause this commit adds: a bigger pack on the same route.
        telemetry = RouteTelemetry()
        telemetry.forward(launches=36, rows=1664)
        reported = telemetry.forward(launches=36, rows=3328)
        self.assertIsNotNone(reported)
        self.assertEqual(reported["rows"], 3328)

    def test_identical_forward_off_cadence_stays_silent(self):
        telemetry = RouteTelemetry()
        telemetry.forward(launches=36, rows=1664)
        self.assertIsNone(telemetry.forward(launches=36, rows=1664))

    def test_rows_state_updates_so_the_next_match_is_silent(self):
        telemetry = RouteTelemetry()
        telemetry.forward(launches=36, rows=1664)
        self.assertEqual(telemetry.rows_state, 1664)
        telemetry.forward(launches=36, rows=3328)
        self.assertIsNone(telemetry.forward(launches=36, rows=3328))

    def test_pack_that_grows_reports_every_forward(self):
        # The shape ramp: every forward invalidates the previous line.
        telemetry = RouteTelemetry()
        rows = [1664, 3328, 4992, 6656, 8205]
        reported = [telemetry.forward(launches=36, rows=r) for r in rows]
        self.assertEqual([line["rows"] for line in reported], rows)

    def test_pack_that_returns_to_an_earlier_size_reports_again(self):
        # The state is the last reported size, not the set of sizes seen.
        telemetry = RouteTelemetry()
        telemetry.forward(launches=36, rows=1664)
        telemetry.forward(launches=36, rows=3328)
        self.assertEqual(telemetry.forward(launches=36, rows=1664)["rows"],
                         1664)

    def test_zero_row_forward_rides_the_route_change_alone(self):
        # rows_state starts at 0, so a first forward with 0 rows is not a rows
        # change: it reports on the -1 -> wmma route change, then goes silent.
        telemetry = RouteTelemetry()
        self.assertEqual(telemetry.rows_state, 0)
        self.assertIsNotNone(telemetry.forward(launches=36, rows=0))
        self.assertIsNone(telemetry.forward(launches=36, rows=0))

    def test_scalar_route_carries_the_refusal_reason(self):
        reported = RouteTelemetry().forward(launches=0, rows=1664)
        self.assertEqual(reported["route"], "scalar")
        self.assertEqual(reported["reason"], "launcher_refused")


class RestatementCadence(unittest.TestCase):
    def test_repeats_every_interval_while_nothing_changes(self):
        every = TELEMETRY_EVERY
        telemetry = RouteTelemetry()
        for _ in range(3 * every):
            telemetry.forward(launches=36, rows=1664)
        totals = [line["forwards_total"] for line in telemetry.lines]
        self.assertEqual(totals, [1, every, 2 * every, 3 * every])

    def test_cadence_counts_process_wide_forwards(self):
        # A request packs into several forwards and forward_count_ restarts each
        # request; the interval still lands on total forwards, not per-request.
        every = TELEMETRY_EVERY
        telemetry = RouteTelemetry()
        while telemetry.forwards_total < every:
            for _ in range(3):          # three packs in one ScoreRows call
                telemetry.forward(launches=36, rows=1664)
        totals = [line["forwards_total"] for line in telemetry.lines]
        self.assertIn(every, totals)
        self.assertEqual(totals[0], 1)

    def test_a_rows_change_on_a_due_forward_prints_one_line(self):
        every = TELEMETRY_EVERY
        telemetry = RouteTelemetry()
        for forward in range(1, every + 1):
            rows = 3328 if forward == every else 1664
            telemetry.forward(launches=36, rows=rows)
        self.assertEqual(len(telemetry.lines), 2)   # opening line + this one


class RunnerSourcePins(unittest.TestCase):
    """The model above has to track the predicate it was copied from."""

    def test_interval_is_the_declared_constant(self):
        self.assertEqual(TELEMETRY_EVERY, 64)

    def test_guard_uses_all_three_clauses(self):
        self.assertRegex(
            RUNNER_SOURCE,
            r"if \(!route_changed && !rows_changed && !due\) \{\s*\n\s*return;")

    def test_rows_state_is_updated_with_route_state(self):
        self.assertRegex(
            RUNNER_SOURCE,
            r"attention_route_state_ = route;\s*\n\s*attention_rows_state_ = "
            r"rows;")

    def test_line_carries_the_rows_field(self):
        self.assertIn("rows=%zu forwards=%zu forwards_total=%zu", RUNNER_SOURCE)


if __name__ == "__main__":
    unittest.main()

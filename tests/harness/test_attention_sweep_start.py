#!/usr/bin/env python3
"""Tests for the packed key-sweep start in the WMMA attention kernel.

A 32-row query block used to sweep every key tile from `key_begin`, even though
a packed batch's rows only ever see their own document's keys. The kernel now
starts the sweep at the block's first row window rounded DOWN to a whole key
tile: rounding down keeps the partial tile that straddles the window, and every
tile left behind is one the in-loop mask zeroes for all rows of the block -- an
all-masked tile leaves the running max, the running sum and the accumulators at
zero, so skipping it is numerically identical.

This covers that arithmetic, which is pure integers: no GPU, no compiler. The
clamp (never below `key_begin`, never above the block's first window, never
past `max_visible`) plus the two properties the correctness argument rests on,
checked over a real pack: a skipped tile is masked for every row of its block,
and a swept tile always intersects some row's window.

Tile and block constants are read out of attention_policy.hpp rather than
restated, so the replica follows the kernel.

Run: python3 -m unittest discover -s tests/harness
"""
import os
import re
import unittest

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
POLICY = os.path.join(REPO, "src", "hip", "kernels", "attention_policy.hpp")
KERNEL = os.path.join(REPO, "src", "hip", "kernels", "attention_wmma.hip")


def constant(path, name):
    """The `inline constexpr std::uint32_t <name>{<n>};` in a header."""
    with open(path) as fh:
        found = re.search(r"\b%s\s*\{\s*(\d+)u?\s*\}" % name, fh.read())
    if found is None:
        raise AssertionError("%s is not declared in %s" % (name, path))
    return int(found.group(1))


KEYS = constant(POLICY, "kWmmaAttentionKeys")
QUERY_ROWS = constant(POLICY, "kWmmaAttentionQueryRows")


def max_visible(batch_size, start_pos, query_start):
    """attention_wmma.hip: the block cannot see past its own last row."""
    return min(start_pos + batch_size, start_pos + query_start + QUERY_ROWS)


def sweep_start(key_begin, row_key_begin, batch_size, start_pos, query_start):
    """Replica of the sweep-start clamp in attention_wmma.hip."""
    start = key_begin
    if row_key_begin is not None and query_start < batch_size:
        window_floor = row_key_begin[query_start] & ~(KEYS - 1)
        if window_floor > start:
            start = window_floor
    return min(start, max_visible(batch_size, start_pos, query_start))


def tile_starts(start, stop):
    """The key-tile loop: `for (k = start; k < stop; k += kKeys)`."""
    return list(range(start, stop, KEYS))


def row_key_begin_all(window, rows):
    """A stand-in array whose every row opens at `window`."""
    return [window] * rows


def pack_row_key_begin(lengths):
    """`row_key_begin` as PlanRerankPacks builds it (src/pack_plan.cpp)."""
    begins = []
    for length in lengths:
        begins.extend([len(begins)] * length)
    return begins


def row_sees_tile(row_begin, absolute_query, context_end, tile_start):
    """The in-loop mask: any key of this tile visible to this row at all."""
    low = max(tile_start, row_begin)
    high = min(tile_start + KEYS - 1, absolute_query, context_end - 1)
    return low <= high


def blocks(batch_size):
    return range(0, batch_size, QUERY_ROWS)


class PolicyConstants(unittest.TestCase):
    def test_tile_constants_come_from_the_policy_header(self):
        # The kernel's own static_asserts pin the packed value layout to
        # sixteen keys per tile, so a change here means this replica -- and the
        # rounding below -- has to be reviewed, not just re-pinned.
        self.assertEqual(KEYS, 16)
        self.assertEqual(QUERY_ROWS, 32)


class SweepStartClamp(unittest.TestCase):
    def test_window_at_700_starts_at_688(self):
        # 700 is mid-tile; the tile that straddles the window opens at 688.
        self.assertEqual(sweep_start(0, row_key_begin_all(700, 4096),
                                     4096, 0, 704), 688)

    def test_window_on_a_tile_boundary_is_unchanged(self):
        for window in (688, 704, 0):
            with self.subTest(window=window):
                self.assertEqual(sweep_start(0, row_key_begin_all(window, 4096),
                                             4096, 0, 704), window)

    def test_never_starts_above_its_window(self):
        # Rounding down is the whole point: the straddling tile stays in.
        for window in range(0, 700):
            begin = sweep_start(0, row_key_begin_all(window, 4096),
                                4096, 0, 0)
            self.assertLessEqual(begin, window)

    def test_never_starts_below_key_begin(self):
        # A chunked forward owns keys from `key_begin`; a window that opens
        # earlier than that cannot pull the sweep backwards.
        # Block rows 640..671, so max_visible 672 keeps key_begin in range.
        self.assertEqual(sweep_start(640, row_key_begin_all(630, 4096),
                                     4096, 0, 640), 640)
        self.assertEqual(sweep_start(640, row_key_begin_all(650, 4096),
                                     4096, 0, 640), 640)

    def test_window_beyond_max_visible_clamps_to_max_visible(self):
        # A block whose rows are all behind their document's window sweeps
        # nothing at all: sweep_start == max_visible closes the loop.
        begin = sweep_start(0, row_key_begin_all(700, 1024), 1024, 0, 0)
        self.assertEqual(begin, max_visible(1024, 0, 0))
        self.assertEqual(tile_starts(begin, max_visible(1024, 0, 0)), [])

    def test_no_window_array_keeps_the_unpacked_start(self):
        # Unpacked forward: row_key_begin is null, so the sweep starts at
        # key_begin exactly as it did before -- here 0 for every block, and
        # key_begin itself for a chunked one.
        self.assertEqual(sweep_start(0, None, 1024, 0, 64), 0)
        self.assertEqual(sweep_start(256, None, 1024, 0, 256), 256)

    def test_padding_block_reads_no_window_entry(self):
        # query_start past the last real row: had the guard not held, this
        # window (900 -> 896) would have lifted the start and the clamp would
        # have returned max_visible (40) instead of key_begin (0).
        self.assertEqual(sweep_start(0, row_key_begin_all(900, 40),
                                     40, 0, 64), 0)


class PackedFourDocumentForward(unittest.TestCase):
    """One certified-shape pack: four documents, 6656 rows, start_pos 0."""

    LENGTHS = [2048, 2048, 1536, 1024]

    @classmethod
    def setUpClass(cls):
        cls.rows = sum(cls.LENGTHS)
        cls.row_key_begin = pack_row_key_begin(cls.LENGTHS)
        cls.context_end = cls.rows

    def swept(self, query_start):
        start = sweep_start(0, self.row_key_begin, self.rows, 0, query_start)
        return tile_starts(start, max_visible(self.rows, 0, query_start))

    def causal(self, query_start):
        start = min(0, max_visible(self.rows, 0, query_start))
        return tile_starts(start, max_visible(self.rows, 0, query_start))

    def live_rows(self, query_start):
        return range(query_start, min(self.rows, query_start + QUERY_ROWS))

    def test_pack_is_the_shape_it_claims(self):
        self.assertEqual(self.rows, 6656)
        self.assertEqual(self.row_key_begin[0], 0)
        self.assertEqual(self.row_key_begin[2048], 2048)
        self.assertEqual(self.row_key_begin[-1], sum(self.LENGTHS[:3]))
        self.assertTrue(all(b <= self.row_key_begin[i + 1]
                            for i, b in enumerate(self.row_key_begin[:-1])),
                        "a packed row_key_begin is non-decreasing by "
                        "construction; the sweep start depends on it")

    def test_first_document_block_sweeps_exactly_as_before(self):
        # Doc 0 opens at key 0, so nothing is left behind there: the change is
        # a no-op for the block that the causal path already covered.
        self.assertEqual(self.swept(0), self.causal(0))

    def test_total_tiles_are_strictly_below_full_causal(self):
        swept = sum(len(self.swept(q)) for q in blocks(self.rows))
        causal = sum(len(self.causal(q)) for q in blocks(self.rows))
        self.assertLess(swept, causal)

    def test_every_swept_tile_intersects_its_row_block_window(self):
        for query_start in blocks(self.rows):
            for tile in self.swept(query_start):
                with self.subTest(block=query_start, tile=tile):
                    self.assertTrue(
                        any(row_sees_tile(self.row_key_begin[local], local,
                                          self.context_end, tile)
                            for local in self.live_rows(query_start)),
                        "a swept tile must be visible to some row of the block")

    def test_every_skipped_tile_is_masked_for_every_row(self):
        # The numerics claim: what the clamp leaves behind contributes nothing,
        # because no row of that block sees a single key in it.
        for query_start in blocks(self.rows):
            for tile in tile_starts(0, sweep_start(0, self.row_key_begin,
                                                   self.rows, 0, query_start)):
                with self.subTest(block=query_start, tile=tile):
                    self.assertFalse(
                        any(row_sees_tile(self.row_key_begin[local], local,
                                          self.context_end, tile)
                            for local in self.live_rows(query_start)),
                        "a skipped tile must be all-masked for the block")


class KernelSourcePins(unittest.TestCase):
    """The replica above has to track the kernel it was copied from."""

    @classmethod
    def setUpClass(cls):
        with open(KERNEL) as cls.kernel:
            cls.source = cls.kernel.read()

    def test_sweep_loop_starts_at_the_clamped_value(self):
        # The two-phase sweep walks tile_start(t); tile 0 of the own phase is
        # the block's floor, and that floor is the clamped one - the loop
        # cannot begin before min(own_floor, max_visible).
        self.assertRegex(
            self.source,
            r"for \(std::uint32_t t = 0; t < sweep_tiles; \+\+t\) \{\s*"
            r"const std::uint32_t key_start = tile_start\(t\);")
        self.assertRegex(
            self.source,
            r"return t < own_tiles \? own_floor \+ t \* kKeys")

    def test_loads_are_staged_from_the_clamped_value(self):
        self.assertIn("load_k(tile_start(0u), k_cur);", self.source)
        self.assertIn("load_v(tile_start(0u), v_cur);", self.source)

    def test_window_floor_rounds_down_by_one_key_tile(self):
        self.assertRegex(
            self.source, r"row_key_begin\[query_start\]\s*&\s*~\(kKeys - 1u\)")

    def test_clamp_cannot_pass_max_visible(self):
        self.assertRegex(
            self.source,
            r"own_floor = min\(own_floor, max_visible\);")
        # The shared phase clips at the own floor too, so neither phase can
        # sweep past the window the block is allowed to see.
        self.assertRegex(
            self.source,
            r"min\(\(union_hi \+ \(kKeys - 1u\)\) & ~\(kKeys - 1u\), "
            r"own_floor\)")


if __name__ == "__main__":
    unittest.main()

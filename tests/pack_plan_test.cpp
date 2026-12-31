// Packing: the planner that turns per-document sequence lengths into the
// device forwards one scoring call issues. The decision this file guards: a
// pack concatenates its documents' rows so one weight read serves them all,
// while every row keeps a block-diagonal view of the keys (it sees its own
// document only) and its document's last row stays addressable as the answer
// row. The row budget is the client-facing bound: an N-document request costs
// ceil(rows / budget) forwards, never an unbounded device allocation.
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <new>
#include <stdexcept>
#include <string>
#include <vector>

#include "src/pack_plan.hpp"

namespace pack = gufo::qwen3_reranker;

namespace {

void Check(bool condition, const char* message) {
  if (!condition) {
    std::cerr << "FAIL rerank_pack_plan_test: " << message << '\n';
    std::exit(1);
  }
}

/// The happy path: four documents that fit one budget.
const std::vector<std::size_t> kLengths{100, 200, 150, 80};
constexpr std::size_t kBudget = 1024;

}  // namespace

int main() {
  // One pack, in request order, holding every row.
  {
    const std::vector<pack::RerankPack> packs = pack::PlanRerankPacks(kLengths, kBudget);
    Check(packs.size() == 1, "four documents under budget did not make one pack");
    Check(packs[0].rows() == 530, "pack rows are not the sum of the lengths");
    Check(packs[0].documents == std::vector<std::size_t>({0, 1, 2, 3}),
          "pack lost the request ordering");
    Check(packs[0].max_window == 200, "max_window is not the longest document");
    Check(packs[0].shared_prefix == 0,
          "a planned pack claims a shared prefix it did not hoist");
    Check(packs[0].row_prefix_end.empty(),
          "planning emitted prefix ends; all-zero means today's single window");
  }

  // Every row's first visible key is its own document's first row.
  {
    const std::vector<pack::RerankPack> packs = pack::PlanRerankPacks(kLengths, kBudget);
    const std::vector<std::uint32_t>& begin = packs[0].row_key_begin;
    Check(begin.size() == 530, "row_key_begin is not one entry per row");
    Check(begin[0] == 0, "first document does not start at row 0");
    Check(begin[99] == 0, "last row of the first document sees row 0");
    Check(begin[100] == 100, "second document does not start at its own row");
    Check(begin[299] == 100, "row at the end of the second document leaked keys");
    Check(begin[300] == 300, "third document window is wrong");
    Check(begin[529] == 450, "last row window is wrong");
  }

  // The answer row of each document is its last row.
  {
    const std::vector<pack::RerankPack> packs = pack::PlanRerankPacks(kLengths, kBudget);
    Check(packs[0].answer_row == std::vector<std::size_t>({99, 299, 449, 529}),
          "answer rows are not each document's last row");
  }

  // A pack fills to the budget exactly; the next document opens the next pack.
  {
    const std::vector<pack::RerankPack> packs = pack::PlanRerankPacks({100, 200}, 300);
    Check(packs.size() == 1, "a pack that fills the budget exactly was split");
    const std::vector<pack::RerankPack> split = pack::PlanRerankPacks({100, 201}, 300);
    Check(split.size() == 2, "one row past the budget did not open a second pack");
    Check(split[0].rows() == 100 && split[1].rows() == 201,
          "the split packs hold the wrong rows");
    Check(split[1].documents == std::vector<std::size_t>({1}),
          "the second pack lost its document index");
    Check(split[1].row_key_begin[0] == 0,
          "row_key_begin is not pack-local in the second pack");
  }

  // A request over the budget becomes several forwards, and every document of
  // the request still appears exactly once across the packs.
  {
    const std::vector<std::size_t> lengths(20, 900);
    const std::vector<pack::RerankPack> packs = pack::PlanRerankPacks(lengths, 8192);
    Check(packs.size() == 3, "20 x 900 rows did not split into three forwards");
    std::size_t seen = 0;
    for (const pack::RerankPack& one : packs) {
      Check(one.rows() <= 8192, "a pack exceeds the row budget");
      for (std::size_t index : one.documents) {
        Check(index < lengths.size(), "pack names a document outside the request");
        ++seen;
      }
    }
    Check(seen == lengths.size(), "a document was dropped or doubled by the planner");
  }

  // The default budget is the one the runner is wired with: 16 x 900 rows
  // (14400) fit one pack at the 16384 ceiling.
  {
    const std::vector<std::size_t> lengths(16, 900);
    const std::vector<pack::RerankPack> packs = pack::PlanRerankPacks(lengths);
    Check(packs.size() == 1, "16 x 900 rows did not plan into one pack");
    Check(packs[0].rows() == 16 * 900,
          "the default pack did not hold the whole request");
    Check(packs[0].max_window == 900, "max_window is wrong at the default budget");
    // Sixteen 1025-row documents (16400 rows) cross the ceiling and split,
    // with every document appearing exactly once across the packs.
    const std::vector<std::size_t> wide(16, 1025);
    const std::vector<pack::RerankPack> split = pack::PlanRerankPacks(wide);
    Check(split.size() == 2, "16 x 1025 rows did not split at the default budget");
    std::size_t seen = 0;
    for (const pack::RerankPack& one : split) {
      Check(one.rows() <= pack::kRerankPackMaxRows,
            "a pack exceeds the default budget");
      seen += one.documents.size();
    }
    Check(seen == wide.size(), "a document was dropped or doubled by the planner");
  }

  // The cert length sweep scores an 8192-token document whole: a body of
  // 8192 plus the 48-token frame (pinned by the runner tests) is 8240 rows
  // and must plan into one pack at the default budget, not throw.
  {
    const std::vector<std::size_t> sweep{8192 + 48};
    const std::vector<pack::RerankPack> packs = pack::PlanRerankPacks(sweep);
    Check(packs.size() == 1,
          "an 8240-row document did not plan into one pack");
    Check(packs[0].rows() == 8240,
          "the pack of a single 8240-row document has the wrong rows");
  }

  // The ceiling boundary stays a contract violation: one row above
  // `kRerankPackMaxRows` is refused, not silently packed.
  {
    bool refused = false;
    try {
      (void)pack::PlanRerankPacks({pack::kRerankPackMaxRows + 1});
    } catch (const std::invalid_argument&) {
      refused = true;
    }
    Check(refused, "a document one row above the pack ceiling was not refused");
  }

  // A document longer than the budget is a contract violation, not a silent
  // oversize pack: the service caps every sequence below the budget already.
  {
    bool threw = false;
    std::string what;
    try {
      const std::vector<pack::RerankPack> oversize = pack::PlanRerankPacks(
          {100, pack::kRerankPackMaxRows + 1}, pack::kRerankPackMaxRows);
      (void)oversize;
    } catch (const std::invalid_argument& failure) {
      threw = true;
      what = failure.what();
    }
    Check(threw, "a document longer than the budget was accepted");
    Check(what.find(std::to_string(pack::kRerankPackMaxRows + 1)) != std::string::npos,
          "the refusal does not name the document length");
    Check(what.find(std::to_string(pack::kRerankPackMaxRows)) != std::string::npos,
          "the refusal does not name the budget");
  }

  // A document that assembled to zero tokens is a broken prompt frame, not an
  // empty row range: it would answer from the previous document's last row.
  {
    bool threw = false;
    try {
      const std::vector<pack::RerankPack> broken = pack::PlanRerankPacks({48, 0});
      (void)broken;
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    Check(threw, "a zero-length document was accepted into a pack");
  }

  // An empty request scores nothing and issues no forward.
  {
    const std::vector<pack::RerankPack> packs = pack::PlanRerankPacks({}, kBudget);
    Check(packs.empty(), "an empty request issued a pack");
  }

  // The operator's `--max-batch-tokens` becomes the row budget through this
  // clamp, so it is the only place the knob's bounds live.
  {
    Check(pack::ClampBatchTokens(0, pack::kRerankPackMaxRows) ==
              pack::kRerankPackMaxRows,
          "an absent budget did not fall back to the device ceiling");
    Check(pack::ClampBatchTokens(512, kBudget) == 512,
          "a budget under the ceiling was not honored");
    Check(pack::ClampBatchTokens(static_cast<std::int64_t>(kBudget), kBudget) ==
              kBudget,
          "a budget equal to the ceiling was not honored");
  }
  {
    // Above the ceiling the scratch set cannot hold the pack, so the request
    // runs at the ceiling instead of overrunning it.
    const std::size_t clamped =
        pack::ClampBatchTokens(1u << 20, pack::kRerankPackMaxRows);
    Check(clamped == pack::kRerankPackMaxRows,
          "a budget above the device ceiling was not clamped");
  }
  {
    // A negative value is as unusable as an absent one, and a budget of zero
    // would make every document unpackable.
    Check(pack::ClampBatchTokens(-1, pack::kRerankPackMaxRows) ==
              pack::kRerankPackMaxRows,
          "a negative budget did not fall back to the device ceiling");
    Check(pack::ClampBatchTokens(1, 1) == 1, "a one-row budget was floored");
  }

  // ---- Fused pack shapes land on a ladder, so plan shapes repeat ----
  //
  // Every projection of a forward passes the pack's row count as hipBLASLt's
  // batch dimension, and the plan cache is keyed by (batch, M, K): an unquantized
  // fused pack resolves a fresh Tensile plan almost every batch and grows the
  // plan set without bound. The ladder bounds it and makes shapes hit.
  {
    Check(pack::QuantizedPackRows(0, 1024) == 0,
          "an empty pack was padded into a forward");
    Check(pack::QuantizedPackRows(1, pack::kRerankPackMaxRows) ==
              pack::kRerankPackShapeStep,
          "one row did not round up to the first step");
    Check(pack::QuantizedPackRows(pack::kRerankPackShapeStep,
                                  pack::kRerankPackMaxRows) ==
              pack::kRerankPackShapeStep,
          "a shape already on the ladder was moved off it");
    Check(pack::QuantizedPackRows(1611, pack::kRerankPackMaxRows) == 1664,
          "1611 rows did not land on the next step up");
    // kRerankPackMaxRows parity: the ceiling is on the ladder, so a full pack
    // neither splits nor overruns the device row-key buffer.
    Check(pack::QuantizedPackRows(pack::kRerankPackMaxRows,
                                  pack::kRerankPackMaxRows) ==
              pack::kRerankPackMaxRows,
          "a full pack escaped the device ceiling");
    Check(pack::QuantizedPackRows(8000, pack::kRerankPackMaxRows) == 8064,
          "8000 rows did not land on the next step up");
    // The ceiling sits one rung above 8192 so the length sweep's framed
    // 8192-token document still quantizes instead of running raw.
    Check(pack::QuantizedPackRows(8200, pack::kRerankPackMaxRows) == 8320,
          "8200 rows did not round to the 8320 ladder rung");
    // The certified ceiling is 16384 (128 x 128): a pack past the old 8320
    // ceiling still quantizes on the ladder instead of escaping it raw.
    Check(pack::kRerankPackMaxRows == 16384,
          "the pack ladder ceiling is not 16384");
    Check(pack::QuantizedPackRows(8500, pack::kRerankPackMaxRows) == 8576,
          "8500 rows escaped the ladder below the 16384 ceiling");
    Check(pack::QuantizedPackRows(16384, pack::kRerankPackMaxRows) == 16384,
          "a full 16384-row pack escaped the ceiling");
    Check(pack::QuantizedPackRows(8000, 8050) == 8000,
          "padding crossed the operator's forward budget");
    Check(pack::QuantizedPackRows(500, 400) == 500,
          "a pack already above its budget was rewritten");

    std::size_t distinct_shapes = 0;
    std::size_t previous = 0;
    for (std::size_t rows = 1; rows <= pack::kRerankPackMaxRows; ++rows) {
      const std::size_t shape = pack::QuantizedPackRows(rows, pack::kRerankPackMaxRows);
      Check(shape >= rows, "quantization shrank a pack");
      Check(shape <= pack::kRerankPackMaxRows,
            "quantization escaped the device ceiling");
      Check(pack::QuantizedPackRows(shape, pack::kRerankPackMaxRows) == shape,
            "quantization is not idempotent");
      Check(shape >= previous, "quantization is not monotonic");
      if (shape != previous) {
        ++distinct_shapes;
        previous = shape;
      }
    }
    // The bound the plan cache is sized against: one resolution per step, per
    // projection site, for the life of the server.
    Check(distinct_shapes == pack::kRerankPackMaxRows / pack::kRerankPackShapeStep,
          "the ladder offers more shapes than the plan cache was sized for");
  }

  // ---- A fused cross-request pack keeps every document inside its own window ----
  //
  // The funnel merges the rows of concurrent requests into one forward. What
  // makes that safe is structural and independent of who owns a row: a row's key
  // window starts at the row its own document begins on and never earlier, so
  // attention, RoPE and the answer row stay document-local no matter how many
  // requests contributed rows. These checks pin that property, because a planner
  // change that let one window reach backwards past its boundary would corrupt
  // ranks on device and nothing here would notice.
  {
    const std::vector<std::size_t> kOrders[]{
        {64, 300, 17, 512, 91},   // one request, five documents
        {300, 64, 512, 17, 91},   // the same documents, another arrival order
        {512, 17, 64, 91, 300},   // and another
    };
    for (const std::vector<std::size_t>& order : kOrders) {
      const std::vector<pack::RerankPack> packs =
          pack::PlanRerankPacks(order, 8192);
      Check(packs.size() == 1, "a fused batch that fits made more than one pack");
      const pack::RerankPack& fused = packs.front();
      std::size_t expected_document = 0;
      std::size_t row = 0;
      for (const std::size_t length : order) {
        Check(fused.documents[expected_document] == expected_document,
              "a fused pack reordered its documents");
        const std::size_t begin = row;
        for (std::size_t offset = 0; offset < length; ++offset, ++row) {
          Check(fused.row_key_begin[row] == begin,
                "a row's key window reached outside its own document");
        }
        Check(fused.answer_row[expected_document] == row - 1,
              "the answer row is not the document's last row");
        Check(fused.max_window >= length,
              "max_window under-sizes the longest document");
        ++expected_document;
      }
      Check(row == fused.rows(), "a fused pack lost or invented rows");
      // And the window each document gets inside a merged forward is exactly the
      // window it gets running alone - same length, its own rows only. That is
      // the property the kernels turn into attention isolation, and the one the
      // served rank order depends on when the funnel merges requests.
      for (std::size_t slot = 0; slot < order.size(); ++slot) {
        const std::vector<pack::RerankPack> alone =
            pack::PlanRerankPacks({order[slot]}, pack::kRerankPackMaxRows);
        const std::size_t begin = fused.row_key_begin[fused.answer_row[slot]];
        const std::size_t window = fused.answer_row[slot] - begin + 1;
        Check(window == alone.front().rows(),
              "a merged document's window is not the window it gets alone");
      }
    }
  }

  // The forward token image: the exact host buffer one hipMemcpy uploads to
  // scratch_.tokens. The invariant is `rows` entries, zero-padded - a short
  // image makes the upload read past the vector and the embedding lookup
  // faults on garbage token ids (the wave-4 aperture violation).
  {
    const std::vector<std::vector<std::uint32_t>> docs{{1, 2, 3}, {4, 5}};
    const std::vector<std::uint32_t> image =
        pack::BuildForwardTokenImage(docs, {0, 1}, 0, 7);
    Check(image == std::vector<std::uint32_t>({1, 2, 3, 4, 5, 0, 0}),
          "a padded image is not the documents concatenated then zero-padded to rows");
  }

  // An exact-fit pack pads nothing: the image is the plain concatenation.
  {
    const std::vector<std::vector<std::uint32_t>> docs{{1, 2, 3}, {4, 5}};
    const std::vector<std::uint32_t> image =
        pack::BuildForwardTokenImage(docs, {0, 1}, 0, 5);
    Check(image == std::vector<std::uint32_t>({1, 2, 3, 4, 5}),
          "an exact-fit image is not the plain concatenation");
  }

  // A deduped pack carries the shared head once, then every document's suffix.
  {
    const std::vector<std::vector<std::uint32_t>> docs{{9, 1, 2}, {9, 3}};
    const std::vector<std::uint32_t> image =
        pack::BuildForwardTokenImage(docs, {0, 1}, 1, 5);
    Check(image == std::vector<std::uint32_t>({9, 1, 2, 3, 0}),
          "a deduped image is not head-once plus suffixes padded to rows");
  }

  // Assembled rows past the forward budget is a caller bug: throw, naming both.
  {
    const std::vector<std::vector<std::uint32_t>> docs{{1, 2, 3}};
    bool threw = false;
    try {
      const std::vector<std::uint32_t> image =
          pack::BuildForwardTokenImage(docs, {0}, 0, 2);
      (void)image;
    } catch (const std::invalid_argument& error) {
      const std::string what = error.what();
      threw = what.find("3") != std::string::npos &&
              what.find("2") != std::string::npos;
    }
    Check(threw, "an over-budget token image did not throw naming both numbers");
  }

  std::cout << "ok rerank_pack_plan_test\n";
  return 0;
}

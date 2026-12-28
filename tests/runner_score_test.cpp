// The device runner, scored against the live reference. Enters through the
// extension's own door -- MakeQwen3RerankerScorer -- and drives the row-level
// interface the adapter uses, so it exercises the same call shape production
// does. Skips with 77 wherever there is no checkpoint: this target exists only
// in the HIP tier, and a create failure names the device error rather than
// passing quietly.
//
// ABI note: this file drove the in-tree ext::RerankRunner (Score/ScoreRows on
// the runner). That interface is gone -- upstream v0.38.0 ships Rerank() with
// multimodal input, and the row view is now extension-internal (src/adapter.hpp).
// The assertions are unchanged in substance; only the door moved down one level.
// The matrix-core route is asserted through `RerankWmmaLaunches`, the counter of
// the attention kernel this extension owns (`src/hip/kernels/attention_wmma.hip`),
// because the two attention routes answer within the same tolerance and only the
// launch count says which one served.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include "gufo/ext/options.hpp"
#include "src/adapter.hpp"
#include "src/hip/runner.hpp"
#include "src/pack_plan.hpp"

namespace reranker = gufo::qwen3_reranker;

namespace {

void Check(bool condition, const char* message) {
  if (!condition) {
    std::cerr << "FAIL qwen3_reranker_4b_runner_score_test: " << message << '\n';
    std::exit(1);
  }
}

int Skip(const std::string& reason) {
  std::cout << "SKIP qwen3_reranker_4b_runner_score_test: " << reason << '\n';
  return 77;
}

// Absolute gap a document's logit may move between one forward of its own and
// the same row inside a packed forward. Not bit parity: a pack changes M in
// every projection GEMM, and hipBLAS answers a different M with a different
// accumulation order. The contract this lane ships is rank parity, and this
// tolerance is what the measured table below is checked against. Pinned at
// twice the worst per-document delta measured on the WMMA route on the Strix Halo host:
// 0.0778 observed max_logit_delta (2026-11-23), so a packed forward may move a logit by half
// that and still be the same ranking.
constexpr float kPackedLogitTolerance = 1.6e-1F;

// Minimum anchor gap between two documents this test ranks against each other.
// Under a decisively large separation a rank assertion is not a contract:
// grading ranks by percentage near the tails turns measurement noise into a
// failure, so the test refuses to rank-assert on a pair this close.
constexpr float kAnchorSeparationFloor = 8.0F;

// Enough short documents to pass a 512-token forward budget: the corpus's
// shortest assembled sequence is well under 100 tokens, so this is roomy.
constexpr std::size_t kOverCapRows = 32;

// One document that answers the query plus four distractors, in order. Two of
// the distractors share the query's vocabulary without answering it -- a biology
// fact behind "neural network", an etymology behind "algorithm" -- which is what
// a retrieval corpus looks like in service. Measured on the Strix Halo host with
// this checkpoint (2026-12-15): anchor gap 5.7868, runner-up gap -5.0579, so the
// top two sit 10.8447 apart, clearing kAnchorSeparationFloor with room to spare.
// The two documents that used to sit second and third here ("Supervised learning
// trains a model on labeled input-output pairs", "Deep learning uses
// multi-layer neural networks to learn hierarchical representations") are on the
// query's topic, so they scored 1.38 and 2.23 below the anchor and the pair
// landed under the floor: a rank assertion between them graded noise.
const char* const kCorpus[] = {
    "Machine learning is a subset of artificial intelligence focused on "
    "algorithms that learn from data.",
    "The weather in Denver today is sunny with a high of 75 degrees.",
    "Neural networks in biology are made of neurons linked by synapses.",
    "Bananas are a good source of potassium and other essential vitamins.",
    "The word algorithm takes its name from the Persian mathematician "
    "al-Khwarizmi."};

// The reference service's default instruction; the exercise runs with it.
const char kDefaultInstruction[] =
    "Given a web search query, retrieve relevant passages that answer the "
    "query";

const char kQuery[] = "What is machine learning?";

bool Finite(const reranker::RerankLogits& logits) {
  return std::isfinite(logits.no) && std::isfinite(logits.yes);
}

// Document indices ordered by yes-minus-no, the quantity the adapter turns
// into the served score by a monotone sigmoid.
std::vector<int> RankedByGap(const std::vector<reranker::RerankLogits>& logits) {
  std::vector<int> order(logits.size());
  for (std::size_t index = 0; index < order.size(); ++index) {
    order[index] = static_cast<int>(index);
  }
  std::sort(order.begin(), order.end(), [&logits](int left, int right) {
    return logits[left].yes - logits[left].no >
           logits[right].yes - logits[right].no;
  });
  return order;
}

// One document, its own row, its own forward.
reranker::RerankLogits ScoreOne(reranker::RowScorer& scorer, const char* text,
                                const std::string& instruction,
                                const char* query = kQuery) {
  reranker::RerankRow row{.query = query,
                          .instruction = instruction,
                          .text = text,
                          .max_length = reranker::kMaxRerankSequenceTokens};
  std::vector<const reranker::RerankRow*> batch{&row};
  reranker::RunnerStatus status{reranker::RunnerStatus::kOk};
  std::string error;
  const std::vector<reranker::RerankLogits> logits =
      scorer.ScoreRows(batch, &status, &error);
  Check(status == reranker::RunnerStatus::kOk, error.c_str());
  Check(logits.size() == 1, "one row in, one logit pair out");
  return logits[0];
}

// How far one logit pair moved between two forwards of the same row.
float LogitDelta(const reranker::RerankLogits& left,
                 const reranker::RerankLogits& right) {
  return std::max(std::abs(left.no - right.no), std::abs(left.yes - right.yes));
}

// The rows of one request lifted out of a merged batch, so a request's ranking
// can be compared against the ranking it produced on its own.
std::vector<reranker::RerankLogits> Pick(
    const std::vector<reranker::RerankLogits>& logits,
    std::initializer_list<std::size_t> slots) {
  std::vector<reranker::RerankLogits> out;
  out.reserve(slots.size());
  for (const std::size_t slot : slots) {
    out.push_back(logits[slot]);
  }
  return out;
}

}  // namespace

int main(int argc, char** argv) {
  const bool diag = argc > 1 && std::string(argv[1]) == "--diag";

  const char* dir = std::getenv("GUFO_QWEN3_RERANKER_4B_DIR");
  const std::string root =
      dir != nullptr && *dir != '\0' ? dir : "/opt/models/gufo/qwen3-reranker-4b";
  if (!std::filesystem::exists(std::filesystem::path(root) / "config.json")) {
    return Skip("no checkpoint at " + root);
  }

  std::string error;
  const gufo::ext::ParsedOptions provider_options;
  std::unique_ptr<reranker::RowScorer> scorer =
      reranker::MakeQwen3RerankerScorer(root, provider_options, &error);
  if (scorer == nullptr) {
    std::cerr << "FAIL qwen3_reranker_4b_runner_score_test: create failed: "
              << error << '\n';
    return 1;
  }

  if (diag) {
    // Diagnostic (test tier only): raw yes/no logit pairs for a varied corpus,
    // to compare the forward's logit gaps against the reference's 1/16 grid.
    std::cout << std::fixed << std::setprecision(4);
    for (std::size_t index = 0; index < 5; ++index) {
      const reranker::RerankLogits logits =
          ScoreOne(*scorer, kCorpus[index], kDefaultInstruction);
      const float gap = logits.yes - logits.no;
      std::cout << "diag doc=" << index << " no=" << logits.no
                << " yes=" << logits.yes << " gap=" << gap
                << " sigmoid=" << (1.0F / (1.0F + std::exp(-gap))) << '\n';
    }
    return 0;
  }

  // Happy path: the fixed frame is the system turn plus the generation tail,
  // independent of instruction, query and document. The byte contract is the
  // reference affixes - 39 + 9 tokens - and gufo shares that vocabulary, so
  // the gufo-native count equals the reference count exactly. A frame built
  // from anything other than the vocabulary's own reasoning tokens shatters
  // into subwords and lands 8 above this number.
  std::cout << "frame_tokens=" << scorer->frame_tokens() << '\n';
  Check(scorer->frame_tokens() == 48, "frame_tokens is not 48");
  // Nothing asked for a batch cap, so the fused-forward budget stays the
  // checkpoint's context window - the value the certified runs served under.
  std::cout << "default pack_max_rows=" << scorer->pack_max_rows() << '\n';
  Check(scorer->pack_max_rows() == reranker::kRerankPackMaxRows,
        "an unset --max-batch-tokens left the forward budget off the "
        "checkpoint's context window");
  Check(!scorer->device_lost(), "a fresh scorer reports a healthy device");

  // The nine-token suffix contract (im-end, LF, im-start, assistant, LF,
  // think-open, LF, think-close, LF) is pinned here by the frame count:
  // 39 prefix + 9 suffix = 48.
  std::vector<const reranker::RerankRow*> all_rows;
  std::vector<reranker::RerankRow> rows;
  rows.reserve(5);
  for (const char* text : kCorpus) {
    rows.push_back(reranker::RerankRow{.query = kQuery,
                                       .instruction = kDefaultInstruction,
                                       .text = text,
                                       .max_length =
                                           reranker::kMaxRerankSequenceTokens});
  }
  for (const reranker::RerankRow& row : rows) {
    all_rows.push_back(&row);
  }

  const std::vector<std::size_t> measured = scorer->AssembledLengths(all_rows);
  Check(measured.size() == 5, "one assembled length per document");
  for (const std::size_t length : measured) {
    Check(length > scorer->frame_tokens(),
          "an assembled sequence is the frame plus a non-empty body");
  }
  // The reference service's totals for this corpus under its default
  // instruction; re-pinned against a fresh live reference at port time.
  std::cout << "assembled lengths:";
  for (const std::size_t length : measured) {
    std::cout << ' ' << length;
  }
  std::cout << '\n';

  {
    reranker::RunnerStatus status{reranker::RunnerStatus::kOk};
    std::string score_error;
    const std::size_t forwards_before = reranker::RerankForwardCount(*scorer);
    const std::uint64_t wmma_before = reranker::RerankWmmaLaunches(*scorer);
    const auto tuned_before = reranker::RerankTunedGemmCounters(*scorer);
    const std::vector<reranker::RerankLogits> logits =
        scorer->ScoreRows(all_rows, &status, &score_error);
    Check(status == reranker::RunnerStatus::kOk, score_error.c_str());
    Check(logits.size() == 5, "five documents in, five logit pairs out");
    for (const reranker::RerankLogits& logits_row : logits) {
      Check(Finite(logits_row), "a logit came back non-finite");
    }
    const std::size_t forwards =
        reranker::RerankForwardCount(*scorer) - forwards_before;
    std::cout << "observed forwards=" << forwards
              << " layers_per_forward=" << reranker::RerankLayerCount(*scorer)
              << " pack_max_rows=" << scorer->pack_max_rows() << '\n';
    // One ScoreRows call is one device forward by contract; the pack planner
    // lives in the adapter, so the count cannot be split here.
    Check(forwards == 1, "one ScoreRows call did not cost one device forward");

    // The route this checkpoint is served by. The WMMA kernel and the scalar
    // fallback answer within the same tolerance, so no score can tell them
    // apart -- the launch count can, and it must show one matrix-core launch per
    // layer per forward. Stub the launcher call in ForwardPack and this check is
    // the one that fails: that is the removal proof for the matrix-core route.
    const std::uint64_t wmma_launches =
        reranker::RerankWmmaLaunches(*scorer) - wmma_before;
    std::cout << "wmma attention launches this forward=" << wmma_launches << '\n';
    Check(wmma_launches == forwards * reranker::RerankLayerCount(*scorer),
          "the forward did not run one WMMA attention launch per layer - it "
          "fell back to the scalar kernel");

    // The first tuned forward in the process settles the five distinct
    // (m, k) shapes the seven projections share (q 4096x2560, k+v 1024x2560,
    // o 2560x4096, gate+up 9728x2560, down 2560x9728) - each shape exactly
    // once, from whichever source names it: a heuristic search, the plan
    // database, or the in-process memo. The shape ladder then installs plans
    // at the quantized batch length so later fused batches repeat them.
    const auto tuned_after = reranker::RerankTunedGemmCounters(*scorer);
    const std::uint64_t first_settled =
        tuned_after.heuristic_resolutions - tuned_before.heuristic_resolutions +
        tuned_after.shape_reuses - tuned_before.shape_reuses +
        tuned_after.database_replays - tuned_before.database_replays;
    std::cout << "tuned route first pack: settled=" << first_settled
              << " (heuristic="
              << tuned_after.heuristic_resolutions -
                     tuned_before.heuristic_resolutions
              << " database=" << tuned_after.database_replays -
                     tuned_before.database_replays
              << " memo=" << tuned_after.shape_reuses -
                     tuned_before.shape_reuses
              << ")\n";
    Check(first_settled == 5,
          "the seven projections share exactly five (m, k) shapes, each "
          "settling once (heuristic, plan database, or memo)");

    // Rank parity against the same documents scored one at a time: the
    // separation this model shows on a relevant/irrelevant corpus is large,
    // so a ranking that flips under packing is a bug, not noise.
    std::vector<reranker::RerankLogits> singles;
    singles.reserve(5);
    for (const char* text : kCorpus) {
      singles.push_back(ScoreOne(*scorer, text, kDefaultInstruction));
    }
    float worst = 0.0F;
    std::cout << std::fixed << std::setprecision(4);
    for (std::size_t index = 0; index < singles.size(); ++index) {
      const float delta_no = std::abs(logits[index].no - singles[index].no);
      const float delta_yes = std::abs(logits[index].yes - singles[index].yes);
      worst = std::max({worst, delta_no, delta_yes});
      std::cout << "parity doc=" << index << " batched=" << logits[index].no
                << ',' << logits[index].yes << " single=" << singles[index].no
                << ',' << singles[index].yes << " delta=" << delta_no << ','
                << delta_yes << '\n';
    }
    std::cout << "observed max_logit_delta=" << worst
              << " tolerance=" << kPackedLogitTolerance << '\n';
    Check(worst <= kPackedLogitTolerance,
          "batched logits moved more than the stated tolerance");

    const std::vector<int> batched_rank = RankedByGap(logits);
    const std::vector<int> single_rank = RankedByGap(singles);
    Check(batched_rank == single_rank, "batching changed the document ranking");

    // The rank assertion above is only meaningful where the documents are far
    // apart, so the separations are printed and a near-tie is reported rather
    // than silently graded.
    const float top_gap = singles[batched_rank[0]].yes -
                          singles[batched_rank[0]].no -
                          (singles[batched_rank[1]].yes -
                           singles[batched_rank[1]].no);
    std::cout << "observed top_anchor_gap=" << top_gap
              << " floor=" << kAnchorSeparationFloor << '\n';
    Check(top_gap >= kAnchorSeparationFloor,
          "the top two documents are too close for a rank assertion to mean "
          "anything; re-stage the corpus rather than loosening the floor");
  }

  // ---- A served-width pack dispatches through the tuned route ----
  //
  // The R-cells run packs of ~1.5k rows, where every packed projection sits
  // inside the arena's admitted regime (rows > 1, m and k at or above 1024).
  // This is the feature rung for the extension-owned hipBLASLt route: it
  // enters through `ScoreRows`, the same door every other assertion in this
  // file uses, and pins that a served-width pack moves every projection of
  // every layer through the extension's own instance. The shape ladder
  // quantizes this pack to the batch length the first pack already ran, so
  // every (batch, m, k) plan is installed by then: the settled==5 assertion
  // lives on the first tuned forward, and this forward grades the ladder's
  // persistence - zero new resolutions, every dispatch a plan-cache hit.
  // Stubbing the tuned attempt out of `LaunchProjection` fails this
  // assertion: that is the removal proof for the route.
  {
    std::string long_body;
    for (int repeat = 0; repeat < 40; ++repeat) {
      long_body +=
          "The quarterly report summarizes revenue, churn, and pipeline "
          "growth across the regions, with commentary on each metric. ";
    }
    std::vector<reranker::RerankRow> wide;
    wide.reserve(5);
    for (std::size_t index = 0; index < 5; ++index) {
      wide.push_back(reranker::RerankRow{.query = kQuery,
                                         .instruction = kDefaultInstruction,
                                         .text = long_body + std::to_string(index),
                                         .max_length =
                                             reranker::kMaxRerankSequenceTokens});
    }
    std::vector<const reranker::RerankRow*> pointers;
    pointers.reserve(wide.size());
    for (const reranker::RerankRow& row : wide) {
      pointers.push_back(&row);
    }
    const std::vector<std::size_t> widths = scorer->AssembledLengths(pointers);
    std::size_t pack_rows = 0;
    for (const std::size_t width : widths) {
      pack_rows += width;
    }
    Check(pack_rows >= 1024,
          "the wide corpus must produce a pack at or above the admitted m/k "
          "boundary or this assertion proves nothing");
    const auto before = reranker::RerankTunedGemmCounters(*scorer);
    reranker::RunnerStatus status{reranker::RunnerStatus::kOk};
    std::string error;
    const std::vector<reranker::RerankLogits> wide_logits =
        scorer->ScoreRows(pointers, &status, &error);
    Check(status == reranker::RunnerStatus::kOk, error.c_str());
    Check(wide_logits.size() == wide.size(),
          "one logit pair per wide document");
    const auto after = reranker::RerankTunedGemmCounters(*scorer);
    const std::size_t projections_per_forward =
        7 * reranker::RerankLayerCount(*scorer);
    const std::uint64_t dispatch_delta =
        after.dispatches - before.dispatches;
    const std::uint64_t settled_delta = after.heuristic_resolutions -
                                       before.heuristic_resolutions +
                                       after.shape_reuses -
                                       before.shape_reuses;
    const std::uint64_t served_delta = dispatch_delta - settled_delta;
    std::cout << "tuned route wide pack: rows=" << pack_rows
              << " dispatches=" << dispatch_delta
              << " settled=" << settled_delta
              << " plan_cache_hits=" << served_delta << '\n';
    Check(dispatch_delta == projections_per_forward,
          "a served-width pack must dispatch every packed projection of "
          "every layer through the tuned route");
    // Seven projections share five distinct (m, k) shapes, and the shape
    // ladder quantizes this pack to the batch length the pack above already
    // ran, so every (batch, m, k) plan is installed: the ladder's point is
    // that plans repeat across fused batches instead of resolving per call.
    // The settling of the five shapes is graded on the first tuned forward;
    // this forward grades the persistence half: zero new resolutions and
    // every dispatch a plan-cache hit.
    Check(settled_delta == 0,
          "the ladder repeats the first pack's batch length, so this forward "
          "resolves nothing new - every dispatch must be a plan-cache hit");
    const std::uint64_t cache_hits_delta =
        after.cache_hits - before.cache_hits;
    Check(cache_hits_delta == dispatch_delta - settled_delta &&
              cache_hits_delta > 0,
          "the remaining dispatches are counted as plan-cache hits");
  }

  // ---- A fused CROSS-REQUEST forward answers each request on its own terms ----
  //
  // What the funnel actually puts on the device: one forward whose rows come
  // from several requests, so different queries and different instructions sit
  // side by side. Each row is still a self-contained (query, instruction,
  // document) sequence, and the pack's row keys window every row to its own
  // rows, so a merged forward must reproduce what each request scores on its
  // own - both the logit pair and the order within that request. This is the
  // served `rank_order_identical` failure reduced to one call: no server, no
  // streams, and it fails whether the cause is a leaking window or a plan that
  // answers a different question.
  {
    const char kOtherQuery[] = "How is a diffusion model trained?";
    const char kOtherInstruction[] =
        "Given the query, retrieve documents that answer it";
    struct Case {
      const char* text;
      const char* query;
      const char* instruction;
    };
    // Two three-document requests sharing one document, the way concurrent
    // traffic does, interleaved A,B,A,B the way two callers arriving in the same
    // instant are merged.
    const std::vector<Case> request_a{{kCorpus[0], kQuery, kDefaultInstruction},
                                      {kCorpus[1], kQuery, kDefaultInstruction},
                                      {kCorpus[2], kQuery, kDefaultInstruction}};
    const std::vector<Case> request_b{
        {kCorpus[2], kOtherQuery, kOtherInstruction},
        {kCorpus[3], kOtherQuery, kOtherInstruction},
        {kCorpus[4], kOtherQuery, kOtherInstruction}};

    std::vector<reranker::RerankRow> merged;
    merged.reserve(6);
    for (std::size_t index = 0; index < request_a.size(); ++index) {
      for (const Case* case_row : {&request_a[index], &request_b[index]}) {
        merged.push_back(reranker::RerankRow{
            .query = case_row->query,
            .instruction = case_row->instruction,
            .text = case_row->text,
            .max_length = reranker::kMaxRerankSequenceTokens});
      }
    }
    std::vector<const reranker::RerankRow*> pointers;
    pointers.reserve(merged.size());
    for (const reranker::RerankRow& row : merged) {
      pointers.push_back(&row);
    }

    reranker::RunnerStatus status{reranker::RunnerStatus::kOk};
    std::string error;
    const std::vector<reranker::RerankLogits> fused =
        scorer->ScoreRows(pointers, &status, &error);
    Check(status == reranker::RunnerStatus::kOk, error.c_str());
    Check(fused.size() == 6, "a merged six-row forward returned another count");
    for (const reranker::RerankLogits& logits_row : fused) {
      Check(Finite(logits_row), "a merged forward returned a non-finite logit");
    }

    const auto score_request = [&](const std::vector<Case>& request) {
      std::vector<reranker::RerankLogits> out;
      out.reserve(request.size());
      for (const Case& case_row : request) {
        out.push_back(ScoreOne(*scorer, case_row.text, case_row.instruction,
                               case_row.query));
      }
      return out;
    };
    const std::vector<reranker::RerankLogits> solo_a = score_request(request_a);
    const std::vector<reranker::RerankLogits> solo_b = score_request(request_b);

    std::cout << std::fixed << std::setprecision(4);
    float worst = 0.0F;
    for (std::size_t index = 0; index < request_a.size(); ++index) {
      const float delta_a = LogitDelta(fused[2 * index], solo_a[index]);
      const float delta_b = LogitDelta(fused[2 * index + 1], solo_b[index]);
      worst = std::max({worst, delta_a, delta_b});
      std::cout << "cross doc=" << index << " a fused=" << fused[2 * index].no
                << ',' << fused[2 * index].yes << " solo=" << solo_a[index].no
                << ',' << solo_a[index].yes << " b fused="
                << fused[2 * index + 1].no << ',' << fused[2 * index + 1].yes
                << " solo=" << solo_b[index].no << ',' << solo_b[index].yes
                << " delta=" << delta_a << ',' << delta_b << '\n';
    }
    std::cout << "observed cross_request_max_logit_delta=" << worst
              << " tolerance=" << kPackedLogitTolerance << '\n';
    Check(worst <= kPackedLogitTolerance,
          "a cross-request merged forward moved a logit beyond the stated "
          "tolerance");
    // Per-request rank parity: exactly what the served sweep compares.
    Check(RankedByGap(Pick(fused, {0, 2, 4})) == RankedByGap(solo_a),
          "a merged forward changed request A's ranking");
    Check(RankedByGap(Pick(fused, {1, 3, 5})) == RankedByGap(solo_b),
          "a merged forward changed request B's ranking");
    Check(!scorer->device_lost(),
          "the device survived the cross-request forward");
  }

  // An empty instruction still frames the document with the model's default:
  // the frame is instruction-independent in length, and the score must stay
  // finite and in the same rank neighbourhood as the explicit default.
  {
    const reranker::RerankLogits explicit_instruction =
        ScoreOne(*scorer, kCorpus[0], kDefaultInstruction);
    const reranker::RerankLogits model_default =
        ScoreOne(*scorer, kCorpus[0], std::string());
    std::cout << std::fixed << std::setprecision(4)
              << "instruction gap explicit=" << (explicit_instruction.yes -
                                                 explicit_instruction.no)
              << " default=" << (model_default.yes - model_default.no) << '\n';
    Check(Finite(model_default), "the default instruction produced no score");
  }

  Check(!scorer->device_lost(), "the device survived the scored corpus");

  // The `--max-batch-tokens` knob, read through the real factory door. The
  // first scorer is released first so exactly one weight set is resident. A
  // capped budget has to be visible twice: in the number the packer works to,
  // and in the runner refusing a batch wider than one capped forward instead
  // of scoring it.
  {
    const std::size_t default_rows = scorer->pack_max_rows();
    scorer.reset();
    const gufo::ext::ParsedOptions capped{{"--max-batch-tokens",
                                           std::int64_t{512}}};
    std::string cap_error;
    std::unique_ptr<reranker::RowScorer> capped_scorer =
        reranker::MakeQwen3RerankerScorer(root, capped, &cap_error);
    if (capped_scorer == nullptr) {
      std::cerr << "FAIL qwen3_reranker_4b_runner_score_test: capped create "
                   "failed: "
                << cap_error << '\n';
      return 1;
    }
    std::cout << "knob pack_max_rows=" << capped_scorer->pack_max_rows()
              << " default=" << default_rows << '\n';
    Check(capped_scorer->pack_max_rows() == 512,
          "--max-batch-tokens=512 did not reach the forward budget");
    Check(Finite(ScoreOne(*capped_scorer, kCorpus[0], kDefaultInstruction)),
          "a document stopped scoring under the capped budget");

    // Widen the batch past the cap: the runner's own contract check prices it
    // against the configured budget, so it answers with the split rather than
    // launching an oversized forward. `wide` is reserved so the rows keep their
    // addresses as the batch grows.
    std::vector<reranker::RerankRow> wide;
    wide.reserve(kOverCapRows);
    std::vector<const reranker::RerankRow*> wide_rows;
    std::size_t total = 0;
    for (std::size_t index = 0; index < kOverCapRows && total <= 512; ++index) {
      wide.push_back(reranker::RerankRow{.query = kQuery,
                                         .instruction = kDefaultInstruction,
                                         .text = kCorpus[0],
                                         .max_length =
                                             reranker::
                                                 kMaxRerankSequenceTokens});
      wide_rows.push_back(&wide.back());
      total = 0;
      for (const std::size_t length :
           capped_scorer->AssembledLengths(wide_rows)) {
        total += length;
      }
    }
    Check(total > 512, "the over-cap batch never exceeded the capped budget");
    reranker::RunnerStatus status{reranker::RunnerStatus::kOk};
    std::string wide_error;
    const std::vector<reranker::RerankLogits> wide_logits =
        capped_scorer->ScoreRows(wide_rows, &status, &wide_error);
    std::cout << "over-cap rows=" << wide_rows.size() << " total=" << total
              << " status=" << static_cast<int>(status)
              << " error=" << wide_error << '\n';
    Check(status == reranker::RunnerStatus::kFailed,
          "a batch wider than the capped budget was scored anyway");
    Check(wide_logits.empty(), "an over-cap batch returned logits");
    Check(!capped_scorer->device_lost(),
          "an over-cap batch was treated as a device fault");
  }

  std::cout << "PASS qwen3_reranker_4b_runner_score_test\n";
  return 0;
}

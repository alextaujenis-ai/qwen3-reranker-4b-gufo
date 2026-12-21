# Qwen3-Reranker-4B cross-encoder extension for `gufo serve rerank`.
#
# Two libraries, split by whether a translation unit needs the device:
#   gufo_qwen3_reranker_4b      GPU-free tier: directory probe, model config,
#                               tokenizer, frame text, safetensors loader, pack
#                               plan, the concurrent-row funnel, and the
#                               extension registration entry. The funnel takes
#                               only std and `RerankRow`/`RerankLogits`, so it
#                               compiles here and the device tier reaches it
#                               through the link below.
#   gufo_qwen3_reranker_4b_hip  device tier: the scoring runner and the provider
#                               registration that builds it.
# The registration entry sits in the GPU-free tier because the manifest's
# registration target must be an unconditional library; a provider entry has no
# such rule, so the provider factory lives with the runner and degrades to
# metadata-only when HIP is off.
#
# Link libraries are limited to Gufo's audited extension contracts. `src/`
# paths of the Gufo tree are outside the external-extension include allowlist, so
# the device launch declarations this extension calls are vendored under
# src/hip/portable/ and attributed in THIRD_PARTY.md.

gufo_extension_target(
  NAME gufo_qwen3_reranker_4b
  SOURCES
    src/batch.cpp
    src/config.cpp
    src/extension.cpp
    src/loader.cpp
    src/pack_plan.cpp
    src/probe.cpp
    # The STRIXLT plan-database reader is pure std: it lives in the GPU-free
    # tier so the CPU suite can parse the shipped artifact with no device,
    # and the device tier reaches it through the link below.
    src/hip/plan_database.cpp
    src/tokenizer.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_ext_core
    gufo::qwen_family
)

gufo_extension_target(
  NAME gufo_qwen3_reranker_4b_hip
  SOURCES
    src/adapter.cpp
    src/provider.cpp
    src/hip/runner.cpp
    src/hip/tuned_gemm.cpp
  LINK_LIBRARIES
    gufo_qwen3_reranker_4b
    gufo_ext_runtime
    gufo_ext_core
    gufo_ext_hip
    gufo::qwen_family
    # The extension owns its hipBLASLt instance (src/hip/tuned_gemm.cpp), so
    # it names the library itself: gufo_ext_hip carries hip and hipBLAS only.
    roc::hipblaslt
)

# Tests. Each is a self-contained executable with its own main and no framework
# dependency; the manifest's `tests` entries name the ctest entries registered
# here, so a flavor added below needs a matching manifest entry and the reverse.
# The GPU-free flavors run in every build; the device flavors exist only when
# the HIP tier is enabled.
set(skip_77_flavors loader)
# tokenizer is NOT in this list: only its --checkpoint half needs the
# checkpoint, and that half gets its own entry below carrying the skip. The
# entry that proves the request-text door and the control-token guard runs in
# every job, because those assertions are security behavior and a skip would let
# a box report green without having encoded a single one.
# loader needs the operator-supplied checkpoint, so it skips with
# 77 rather than fail on an unprovisioned box. frame is NOT in this list: its
# fixture is operator-supplied too, but the frame test fails when the fixture
# is absent, so a box that never provisioned it cannot report a green run over
# bytes it never compared. provider_registry exercises the shipped registry
# with a fake provider and runs everywhere.
foreach(flavor IN ITEMS config length_policy pack_plan dedup probe provider_registry
                        batch frame tokenizer loader plan_database)
  gufo_extension_target(
    NAME qwen3_reranker_4b_${flavor}_test
    SOURCES
      tests/${flavor}_test.cpp
    LINK_LIBRARIES
      gufo_qwen3_reranker_4b
      gufo_ext_runtime
      # The funnel test drives real concurrent callers; -pthread is inert for
      # the single-threaded flavors.
      Threads::Threads
  )
  if(TARGET qwen3_reranker_4b_${flavor}_test)
    if(flavor STREQUAL "frame")
      # The captured frame contract travels with the test; GUFO_RERANK_FRAME_
      # FIXTURE and the operator's /opt/gufo/share install still take precedence.
      target_compile_definitions(qwen3_reranker_4b_${flavor}_test PRIVATE
        GUFO_RERANK_FRAME_FIXTURE_DIR="${CMAKE_CURRENT_LIST_DIR}/tests/fixtures")
    elseif(flavor STREQUAL "plan_database")
      # The happy path parses the real shipped plan database, not a
      # hand-written stand-in.
      target_compile_definitions(qwen3_reranker_4b_plan_database_test PRIVATE
        GUFO_RERANK_PLAN_DB_DIR="${CMAKE_CURRENT_LIST_DIR}/plans")
    endif()
    add_test(NAME qwen3_reranker_4b_${flavor}_test
      COMMAND qwen3_reranker_4b_${flavor}_test)
    set_tests_properties(qwen3_reranker_4b_${flavor}_test PROPERTIES
      LABELS "cpu;models;qwen3-reranker-4b;${flavor};quality")
    if(flavor STREQUAL "tokenizer")
      # The checkpoint half of the same binary, as its own entry: this one may
      # skip with 77, and it is the only half that needs the weights.
      add_test(NAME qwen3_reranker_4b_tokenizer_checkpoint_test
        COMMAND qwen3_reranker_4b_tokenizer_test --checkpoint)
      set_tests_properties(qwen3_reranker_4b_tokenizer_checkpoint_test PROPERTIES
        LABELS "cpu;models;qwen3-reranker-4b;tokenizer;quality"
        SKIP_RETURN_CODE 77)
    endif()
    if(flavor IN_LIST skip_77_flavors)
      set_tests_properties(qwen3_reranker_4b_${flavor}_test PROPERTIES
        SKIP_RETURN_CODE 77)
    endif()
  endif()
endforeach()

foreach(flavor IN ITEMS failure_class adapter runner_score tuned_gemm attention_refusal
                    attention_wmma_shape wmma_multishape)
  gufo_extension_target(
    NAME qwen3_reranker_4b_${flavor}_test
    SOURCES
      tests/${flavor}_test.cpp
    LINK_LIBRARIES
      gufo_qwen3_reranker_4b
      gufo_qwen3_reranker_4b_hip
      gufo_ext_runtime
      gufo_ext_hip
  )
  if(TARGET qwen3_reranker_4b_${flavor}_test)
    add_test(NAME qwen3_reranker_4b_${flavor}_test
      COMMAND qwen3_reranker_4b_${flavor}_test)
    set_tests_properties(qwen3_reranker_4b_${flavor}_test PROPERTIES
      LABELS "hip;models;qwen3-reranker-4b;${flavor};quality")
    if(flavor STREQUAL "runner_score")
      # No checkpoint and no device off the Strix Halo host.
      set_tests_properties(qwen3_reranker_4b_runner_score_test PROPERTIES
        SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
    endif()
    if(flavor STREQUAL "attention_wmma_shape")
      # Needs a device but no checkpoint; serial beside the other GPU flavors.
      set_tests_properties(qwen3_reranker_4b_attention_wmma_shape_test PROPERTIES
        SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
    endif()
    if(flavor STREQUAL "wmma_multishape")
      # Per-geometry FP64 oracle parity and packed-window behavior. Needs a
      # device, no checkpoint; serial beside the other GPU flavors.
      set_tests_properties(qwen3_reranker_4b_wmma_multishape_test PROPERTIES
        SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
    endif()
    if(flavor STREQUAL "tuned_gemm")
      # Needs a device but no checkpoint; serial beside the other GPU flavors.
      set_tests_properties(qwen3_reranker_4b_tuned_gemm_test PROPERTIES
        SKIP_RETURN_CODE 77 RUN_SERIAL TRUE)
      # The plan-database ladder replays against the real shipped artifact.
      target_compile_definitions(qwen3_reranker_4b_tuned_gemm_test PRIVATE
        GUFO_RERANK_PLAN_DB_DIR="${CMAKE_CURRENT_LIST_DIR}/plans")
    endif()
  endif()
endforeach()

# The eight device translation units of this extension. The attention trio and
# the five ported launches are the extension's own kernel code: each maps to
# one gufo kernel file, keeping a future re-sync against a newer release a
# three-way diff (MIT, see THIRD_PARTY.md). Compiling them here means the
# extension defines these entry points instead of binding the host's. The
# basenames mirror the upstream files. Everything else in this extension stays
# plain C++ that calls launch wrappers.
gufo_extension_hip_sources(gufo_qwen3_reranker_4b_hip
  SOURCES
    src/hip/kernels/fused_rope_kv.hip
    src/hip/kernels/attention_wmma.hip
    src/hip/kernels/attention_batched.hip
    src/hip/kernels/norm.hip
    src/hip/kernels/prefill_norm.hip
    src/hip/kernels/prefill_residual.hip
    src/hip/kernels/prefill_swiglu.hip
    src/hip/kernels/prefill_gemm.hip
    # The public qwen kernel headers carry device code, so the launchers that
    # come from them are compiled here rather than in src/hip/runner.cpp.
    src/hip/portable/launch_thunks.hip)

# Source extensions own installation of their data and notices.
install(FILES
  "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
  "${GUFO_EXTENSION_BUILD_ROOT}/THIRD_PARTY.md"
  DESTINATION share/licenses/gufo/extensions/qwen3_reranker_4b)
# The tuned plan database installs beside the licenses so a deploy can point
# GUFO_HIPBLASLT_PLAN_CACHE at a known location instead of re-tuning.
install(FILES
  "${GUFO_EXTENSION_BUILD_ROOT}/plans/gfx1151-quantized-ladder.bin"
  "${GUFO_EXTENSION_BUILD_ROOT}/plans/SHA256SUMS"
  DESTINATION share/gufo/extensions/qwen3_reranker_4b/plans)

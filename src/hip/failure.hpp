#ifndef GUFO_QWEN3_RERANKER_HIP_FAILURE_HPP_
#define GUFO_QWEN3_RERANKER_HIP_FAILURE_HPP_

#include <exception>

// `gufo::hip::DeviceError` arrives through the host's extension API surface:
// <gufo/ext/experimental/hip_utils.hpp> pulls in the host's own device-error
// header, so this file names no path inside gufo's `src/` tree.
#include <gufo/ext/experimental/hip_utils.hpp>

namespace gufo::qwen3_reranker {

/// What a failed scoring call is allowed to do to the rest of the service.
enum class RerankFailureClass {
  /// A checked device call failed, so the context is gone: the runner latches
  /// and later requests answer 503 `device_lost` until a restart.
  kDeviceLost,
  /// The request or its data failed (tokenizer, shape, capacity, allocation
  /// policy): that one request answers 5xx and the next is served normally.
  kRequest,
};

/// The single home of the latch policy: only the error a checked HIP or
/// hipBLAS call throws may end the device. Everything else is a bad request,
/// and a bad request is not a reason to make an operator restart a server.
///
/// The throw side lives in gufo's HIP_CHECK/HIPBLAS_CHECK macros, which raise
/// `gufo::hip::DeviceError` from inside kernel launches this extension only
/// links against. The catch below runs in this extension's translation unit and
/// sees the type as the host defines it, so an error raised in gufo's DSO
/// classifies here.
[[nodiscard]] inline RerankFailureClass ClassifyRerankFailure(
    const std::exception& failure) noexcept {
  return dynamic_cast<const gufo::hip::DeviceError*>(&failure) != nullptr
             ? RerankFailureClass::kDeviceLost
             : RerankFailureClass::kRequest;
}

}  // namespace gufo::qwen3_reranker

#endif  // GUFO_QWEN3_RERANKER_HIP_FAILURE_HPP_

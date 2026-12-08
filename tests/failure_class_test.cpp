// The latch policy: which failures are allowed to end the device. The
// production catch site in src/hip/runner.cpp reads this one function, so a
// regression here is a regression in the served path.
#include <cstdlib>
#include <iostream>
#include <stdexcept>
#include <string>

#include "src/hip/failure.hpp"

namespace {

using gufo::hip::DeviceError;
using gufo::qwen3_reranker::ClassifyRerankFailure;
using gufo::qwen3_reranker::RerankFailureClass;

[[noreturn]] void Fail(const std::string& message) {
  std::cerr << "FAIL rerank_failure_class_test: " << message << '\n';
  std::exit(1);
}

void Check(bool condition, const std::string& message) {
  if (!condition) {
    Fail(message);
  }
}

void CheckClass(const std::exception& failure, RerankFailureClass expected,
                const std::string& label) {
  const RerankFailureClass actual = ClassifyRerankFailure(failure);
  Check(actual == expected, label + ": got class " +
                                std::to_string(static_cast<int>(actual)) +
                                ", want " +
                                std::to_string(static_cast<int>(expected)));
}

void TestDeviceErrorsLatch() {
  CheckClass(DeviceError("HIP error in runner.cpp (hipMalloc): out of memory", true),
             RerankFailureClass::kDeviceLost, "a checked HIP failure is device loss");
  // A DeviceError caught through the base type still classifies: that is how
  // the runner's catch site sees it.
  try {
    throw DeviceError("hipblas error", true);
  } catch (const std::exception& failure) {
    CheckClass(failure, RerankFailureClass::kDeviceLost,
               "a device error reaches the catch as a device error");
  }
}

void TestRequestErrorsDoNotLatch() {
  CheckClass(std::runtime_error("tokenizer regex did not consume the plain run"),
             RerankFailureClass::kRequest,
             "a tokenizer failure is the request's, not the device's");
  CheckClass(std::invalid_argument("max_length is below the prompt frame"),
             RerankFailureClass::kRequest, "a rejected parameter is a bad request");
  CheckClass(std::length_error("document exceeds the assembled window"),
             RerankFailureClass::kRequest, "an overlong document is a bad request");
  try {
    throw std::runtime_error("shape mismatch");
  } catch (const std::exception& failure) {
    CheckClass(failure, RerankFailureClass::kRequest,
               "an unclassified failure stays request-level");
  }
}

}  // namespace

int main() {
  TestDeviceErrorsLatch();
  TestRequestErrorsDoNotLatch();
  std::cout << "PASS rerank_failure_class_test\n";
  return 0;
}

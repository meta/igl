/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <chrono>
#include <cstring>
#include <future>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <igl/Core.h>

namespace igl::tests {

namespace {
int testHandlerCallCount = 0;
IGLLogLevel testHandlerLastLevel = IGLLogInfo;

int testLogHandler(IGLLogLevel logLevel, const char* IGL_RESTRICT /*format*/, va_list /*ap*/) {
  ++testHandlerCallCount;
  testHandlerLastLevel = logLevel;
  return 0;
}

int sentinelReturnValue = 0;

int returningLogHandler(IGLLogLevel /*logLevel*/,
                        const char* IGL_RESTRICT /*format*/,
                        va_list /*ap*/) {
  return sentinelReturnValue;
}

// Trampoline that packages variadic arguments into a va_list so IGLLogV() can be
// exercised directly (it is otherwise only reachable through IGLLog()).
int callLogV(IGLLogLevel logLevel, const char* IGL_RESTRICT format, ...) {
  // NOLINTNEXTLINE(cppcoreguidelines-init-variables)
  va_list ap;
  va_start(ap, format);
  const int result = IGLLogV(logLevel, format, ap);
  va_end(ap);
  return result;
}

constexpr const char* kOuterLogOnceFormat = "igl-log-once-handler-marker-outer %u";
constexpr const char* kInnerLogOnceFormat = "igl-log-once-handler-marker-inner %u";
// IGLLogOnce() logs a message once per process, so each run of the test logs its own messages.
unsigned int logOnceTestRun = 0;
std::thread* innerLogOnceThread = nullptr;
bool innerLogOnceReturnedInTime = false;

// For the outer message, logs the inner message once from another thread and waits for that call
// to return, as a handler that hands its messages to a logging thread does. The thread goes into
// innerLogOnceThread.
int logOnceFromAnotherThreadHandler(IGLLogLevel /*logLevel*/,
                                    const char* IGL_RESTRICT format,
                                    va_list /*ap*/) {
  if (innerLogOnceThread == nullptr || std::strcmp(format, kOuterLogOnceFormat) != 0) {
    return 0;
  }
  std::packaged_task<void()> logInner(
      [run = logOnceTestRun]() { IGLLogOnce(IGLLogInfo, kInnerLogOnceFormat, run); });
  std::future<void> innerReturned = logInner.get_future();
  *innerLogOnceThread = std::thread(std::move(logInner));
  innerLogOnceReturnedInTime =
      innerReturned.wait_for(std::chrono::seconds(10)) == std::future_status::ready;
  return 0;
}
} // namespace

TEST(LogTest, GetDefaultHandlerReturnsNonNull) {
  EXPECT_NE(IGLLogGetHandler(), nullptr);
}

TEST(LogTest, SetAndGetCustomHandler) {
  const auto originalHandler = IGLLogGetHandler();
  IGLLogSetHandler(testLogHandler);
  EXPECT_EQ(IGLLogGetHandler(), testLogHandler);
  IGLLogSetHandler(originalHandler);
  EXPECT_EQ(IGLLogGetHandler(), originalHandler);
}

TEST(LogTest, CustomHandlerReceivesMessages) {
  const auto originalHandler = IGLLogGetHandler();
  testHandlerCallCount = 0;
  IGLLogSetHandler(testLogHandler);

  IGLLog(IGLLogWarning, "test message %d", 42);

  EXPECT_EQ(testHandlerCallCount, 1);
  EXPECT_EQ(testHandlerLastLevel, IGLLogWarning);

  IGLLogSetHandler(originalHandler);
}

TEST(LogTest, LogReturnsHandlerReturnValue) {
  const auto originalHandler = IGLLogGetHandler();
  sentinelReturnValue = 123;
  IGLLogSetHandler(returningLogHandler);

  // IGLLog() forwards to IGLLogV(), which returns whatever the handler returns.
  EXPECT_EQ(IGLLog(IGLLogInfo, "ignored"), 123);

  IGLLogSetHandler(originalHandler);
}

TEST(LogTest, LogVForwardsToHandler) {
  const auto originalHandler = IGLLogGetHandler();
  testHandlerCallCount = 0;
  IGLLogSetHandler(testLogHandler);

  callLogV(IGLLogError, "value %d", 7);

  EXPECT_EQ(testHandlerCallCount, 1);
  EXPECT_EQ(testHandlerLastLevel, IGLLogError);

  IGLLogSetHandler(originalHandler);
}

TEST(LogTest, LogOnceSuppressesDuplicateMessages) {
  const auto originalHandler = IGLLogGetHandler();
  testHandlerCallCount = 0;
  IGLLogSetHandler(testLogHandler);

  // The first occurrence of a unique message reaches the handler; an identical
  // message logged again is suppressed and must not invoke the handler.
  IGLLogOnce(IGLLogInfo, "igl-log-once-unique-marker-A");
  IGLLogOnce(IGLLogInfo, "igl-log-once-unique-marker-A");
  EXPECT_EQ(testHandlerCallCount, 1);

  // A distinct message is logged independently.
  IGLLogOnce(IGLLogInfo, "igl-log-once-unique-marker-B");
  EXPECT_EQ(testHandlerCallCount, 2);

  IGLLogSetHandler(originalHandler);
}

TEST(LogTest, LogOnceRaceCondition) {
  auto logSomethingUniqueManyTimes = []() {
    std::default_random_engine generator;
    std::uniform_int_distribution<short> distribution('a', 'z');
    size_t repetitions = 1000;
    while (repetitions-- > 0) {
      const size_t len = 16;
      std::string msg(16, 'a');
      for (int i = 0; i < len; ++i) {
        msg[i] = static_cast<char>(distribution(generator));
      }
      IGLLogOnce(IGLLogInfo, "%s", msg.c_str());
    }
  };

  std::thread t1(logSomethingUniqueManyTimes);
  std::thread t2(logSomethingUniqueManyTimes);
  std::thread t3(logSomethingUniqueManyTimes);
  std::thread t4(logSomethingUniqueManyTimes);
  t1.join();
  t2.join();
  t3.join();
  t4.join();
}

TEST(LogTest, LogOnceHandlerCanWaitForALogOnceOnAnotherThread) {
  ++logOnceTestRun;
  innerLogOnceReturnedInTime = false;
  const auto originalHandler = IGLLogGetHandler();
  std::thread innerThread;
  innerLogOnceThread = &innerThread;
  IGLLogSetHandler(logOnceFromAnotherThreadHandler);

  IGLLogOnce(IGLLogInfo, kOuterLogOnceFormat, logOnceTestRun);
  const bool handlerRan = innerThread.joinable();
  if (handlerRan) {
    innerThread.join();
  }

  IGLLogSetHandler(originalHandler);
  innerLogOnceThread = nullptr;
  EXPECT_TRUE(handlerRan);
  EXPECT_TRUE(innerLogOnceReturnedInTime);
}

} // namespace igl::tests

#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "mini_torch/factory.h"
#include "mini_torch/loss.h"
#include "mini_torch/tensor.h"
#include "test_utils.h"

// ============================================================
// Forward tests
// ============================================================

TEST(CrossEntropyForwardTest, ComputesCorrectLoss) {
    mt::Tensor logits({2, 3});
    mt::Tensor targets({2});

    set_values(logits, {1.0f, 2.0f, 3.0f, 1.0f, 0.0f, -1.0f});

    set_values(targets, {2.0f, 0.0f});

    mt::Tensor loss = mt::cross_entropy(logits, targets);

    // Sample 1:
    // log(sum(exp([1, 2, 3]))) - 3
    //
    // Sample 2:
    // log(sum(exp([1, 0, -1]))) - 1
    //
    // Mean over batch.

    const float loss1 = std::log(std::exp(-2.0f) + std::exp(-1.0f) + 1.0f);

    const float loss2 = std::log(1.0f + std::exp(-1.0f) + std::exp(-2.0f));

    const float expected = (loss1 + loss2) / 2.0f;

    expect_shape(loss, {1});
    expect_values(loss, {expected});
}

TEST(CrossEntropyForwardTest, SupportsBatchSizeOne) {
    mt::Tensor logits({1, 3});
    mt::Tensor targets({1});

    set_values(logits, {1.0f, 2.0f, 3.0f});

    set_values(targets, {2.0f});

    mt::Tensor loss = mt::cross_entropy(logits, targets);

    const float expected = std::log(1.0f + std::exp(-1.0f) + std::exp(-2.0f));

    expect_shape(loss, {1});
    expect_values(loss, {expected});
}

TEST(CrossEntropyForwardTest, HandlesLargeLogitsStably) {
    mt::Tensor logits({1, 3});
    mt::Tensor targets({1});

    set_values(logits, {1000.0f, 1001.0f, 1002.0f});

    set_values(targets, {2.0f});

    mt::Tensor loss = mt::cross_entropy(logits, targets);

    // Stable log-sum-exp:
    // log(exp(0) + exp(-1) + exp(-2))

    const float expected = std::log(1.0f + std::exp(-1.0f) + std::exp(-2.0f));

    expect_shape(loss, {1});
    EXPECT_NEAR(loss.item(), expected, 1e-5);

    EXPECT_TRUE(std::isfinite(loss.item()));
}

// ============================================================
// Input validation tests
// ============================================================

TEST(CrossEntropyForwardTest, RejectsInvalidLogitsShape) {
    mt::Tensor logits({3});
    mt::Tensor targets({1});

    set_values(logits, {1.0f, 2.0f, 3.0f});
    set_values(targets, {0.0f});

    EXPECT_THROW(mt::cross_entropy(logits, targets), std::invalid_argument);
}

TEST(CrossEntropyForwardTest, RejectsInvalidTargetShape) {
    mt::Tensor logits({2, 3});
    mt::Tensor targets({1});

    set_values(logits, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});

    set_values(targets, {0.0f});

    EXPECT_THROW(mt::cross_entropy(logits, targets), std::invalid_argument);
}

TEST(CrossEntropyForwardTest, RejectsOutOfRangeTarget) {
    mt::Tensor logits({1, 3});
    mt::Tensor targets({1});

    set_values(logits, {1.0f, 2.0f, 3.0f});

    set_values(targets, {3.0f});

    EXPECT_THROW(mt::cross_entropy(logits, targets), std::invalid_argument);
}
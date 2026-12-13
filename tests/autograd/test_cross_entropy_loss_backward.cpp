#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <vector>

#include "mini_torch/autograd_nodes.h"
#include "mini_torch/factory.h"
#include "mini_torch/loss.h"
#include "mini_torch/tensor.h"
#include "test_utils.h"

// ============================================================
// Backward tests
// ============================================================

TEST(CrossEntropyBackwardTest, ComputesCorrectGradient) {
    mt::Tensor logits({2, 3}, true);
    mt::Tensor targets({2});

    set_values(logits, {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});

    set_values(targets, {0.0f, 2.0f});

    mt::Tensor loss = mt::cross_entropy(logits, targets);
    loss.backward();

    // softmax([0, 0, 0]) = [1/3, 1/3, 1/3]
    //
    // Batch mean => divide gradient by 2.
    //
    // Sample 1, target = 0:
    // [-2/3, 1/3, 1/3] / 2
    //
    // Sample 2, target = 2:
    // [1/3, 1/3, -2/3] / 2

    expect_shape(logits.grad(), {2, 3});

    expect_values(logits.grad(), {-1.0f / 3.0f, 1.0f / 6.0f, 1.0f / 6.0f,

                                  1.0f / 6.0f, 1.0f / 6.0f, -1.0f / 3.0f});
}

TEST(CrossEntropyBackwardTest, SupportsBatchSizeOne) {
    mt::Tensor logits({1, 3}, true);
    mt::Tensor targets({1});

    set_values(logits, {0.0f, 0.0f, 0.0f});
    set_values(targets, {1.0f});

    mt::Tensor loss = mt::cross_entropy(logits, targets);
    loss.backward();

    expect_values(logits.grad(), {1.0f / 3.0f, -2.0f / 3.0f, 1.0f / 3.0f});
}

TEST(CrossEntropyBackwardTest, PropagatesThroughIntermediateTensor) {
    mt::Tensor x({2, 3}, true);
    mt::Tensor targets({2});

    set_values(x, {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f});
    set_values(targets, {0.0f, 2.0f});

    // logits = 2 * x
    mt::Tensor logits = x + x;

    mt::Tensor loss = mt::cross_entropy(logits, targets);
    loss.backward();

    // dL/dx = dL/dlogits * 2

    expect_values(x.grad(), {-2.0f / 3.0f, 1.0f / 3.0f, 1.0f / 3.0f,

                             1.0f / 3.0f, 1.0f / 3.0f, -2.0f / 3.0f});
}

TEST(CrossEntropyBackwardTest, AccumulatesGradient) {
    mt::Tensor x({1, 3}, true);
    mt::Tensor targets({1});

    set_values(x, {0.0f, 0.0f, 0.0f});
    set_values(targets, {0.0f});

    // Two separate branches share the same input.
    mt::Tensor logits1 = x;
    mt::Tensor logits2 = x + x;

    mt::Tensor loss1 = mt::cross_entropy(logits1, targets);
    mt::Tensor loss2 = mt::cross_entropy(logits2, targets);

    mt::Tensor total_loss = loss1 + loss2;

    total_loss.backward();

    // At zero logits, both softmax distributions are uniform.
    //
    // Branch 1:
    // [-2/3, 1/3, 1/3]
    //
    // Branch 2:
    // [-2/3, 1/3, 1/3] * 2
    //
    // Accumulated gradient:

    expect_values(x.grad(), {-2.0f, 1.0f, 1.0f});
}

TEST(CrossEntropyBackwardTest, DoesNotBuildGraphForGradientDuringBackward) {
    mt::Tensor logits({1, 3}, true);
    mt::Tensor targets({1});

    set_values(logits, {0.0f, 0.0f, 0.0f});
    set_values(targets, {0.0f});

    mt::Tensor loss = mt::cross_entropy(logits, targets);

    loss.backward();
    EXPECT_EQ(logits.grad().grad_fn(), nullptr);
}
#include <gtest/gtest.h>

#include <cmath>
#include <stdexcept>
#include <string>
#include <vector>

#include "mini_torch/autograd.h"
#include "mini_torch/autograd_nodes.h"
#include "mini_torch/factory.h"
#include "mini_torch/tensor.h"
#include "test_utils.h"

// -----------------------------------------------------------------------------
// ReluBackwardNode
// -----------------------------------------------------------------------------

TEST(ReluBackwardTest, PropagatesGradientAccordingToInputSign) {
    mt::Tensor x({4}, true);
    set_values(x, {-2.0f, 0.0f, 3.0f, 5.0f});

    mt::Tensor out = x.relu();
    out.backward_propagate(mt::ones({4}));

    expect_values(x.grad(), {0.0f, 0.0f, 1.0f, 1.0f});
}

TEST(ReluBackwardTest, PropagatesThroughIntermediateUsedTwice) {
    mt::Tensor x({3}, true);
    set_values(x, {-1.0f, 2.0f, 4.0f});

    mt::Tensor z = x.relu();
    mt::Tensor out = z + z;
    out.backward_propagate(mt::ones({3}));

    expect_values(x.grad(), {0.0f, 2.0f, 2.0f});
}

TEST(ReluBackwardTest, DoesNotBuildGraphWhenInputDoesNotRequireGrad) {
    mt::Tensor x = mt::ones({3}, false);
    mt::Tensor out = x.relu();

    EXPECT_FALSE(out.requires_grad());
    EXPECT_TRUE(out.is_leaf());
    EXPECT_EQ(out.grad_fn(), nullptr);
}

// -----------------------------------------------------------------------------
// ExpBackwardNode
// -----------------------------------------------------------------------------

TEST(ExpBackwardTest, ComputesCorrectGradient) {
    mt::Tensor x = mt::arange(0.0f, 3.0f, 1.0f, true);

    mt::Tensor y = x.exp();

    y.backward_propagate(mt::ones({3}));

    expect_values(x.grad(), {1.0f, std::exp(1.0f), std::exp(2.0f)});
}

TEST(ExpBackwardTest, PropagatesThroughIntermediateTensor) {
    mt::Tensor x = mt::Tensor({1}, true);
    x.storage_at(0) = 2.0f;
    mt::Tensor y = x.exp();
    mt::Tensor z = y * y;

    z.backward();

    expect_values(x.grad(), {2.0f * std::exp(4.0f)});
}

TEST(ExpBackwardTest, DoesNotRequireGradWhenInputDoesNot) {
    mt::Tensor x = mt::arange(1.0f, 3.0f, 1.0f, false);

    mt::Tensor y = x.exp();

    EXPECT_FALSE(y.requires_grad());
    EXPECT_EQ(y.grad_fn(), nullptr);
}

TEST(ExpBackwardTest, DoesNotBuildGraphDuringBackward) {
    mt::Tensor x = mt::arange(1.0f, 3.0f, 1.0f, true);

    mt::Tensor y = x.exp();
    mt::Tensor grad_output = mt::ones({2});

    y.backward_propagate(grad_output);

    EXPECT_FALSE(x.grad().requires_grad());
}

// -----------------------------------------------------------------------------
// LogBackwardNode
// -----------------------------------------------------------------------------
TEST(LogBackwardTest, ComputesCorrectGradient) {
    mt::Tensor x = mt::Tensor({3}, true);
    x.storage_at(0) = 1.0f;
    x.storage_at(1) = 2.0f;
    x.storage_at(2) = 4.0f;

    mt::Tensor y = x.log();

    y.backward_propagate(mt::ones({3}));

    expect_values(x.grad(), {1.0f, 0.5f, 0.25f});
}

TEST(LogBackwardTest, PropagatesThroughIntermediateTensor) {
    mt::Tensor x = mt::Tensor({1}, true);
    x.storage_at(0) = 2.0f;

    mt::Tensor y = x.log();
    mt::Tensor z = y * y;

    z.backward();

    expect_values(x.grad(), {2.0f * std::log(2.0f) / 2.0f});
}

TEST(LogBackwardTest, DoesNotRequireGradWhenInputDoesNot) {
    mt::Tensor x = mt::arange(1.0f, 3.0f, 1.0f, false);
    mt::Tensor y = x.log();

    EXPECT_FALSE(y.requires_grad());
    EXPECT_EQ(y.grad_fn(), nullptr);
}

TEST(LogBackwardTest, DoesNotBuildGraphDuringBackward) {
    mt::Tensor x = mt::arange(1.0f, 3.0f, 1.0f, true);
    mt::Tensor y = x.log();
    mt::Tensor grad_output = mt::ones({2});

    y.backward_propagate(grad_output);

    EXPECT_FALSE(x.grad().requires_grad());
}
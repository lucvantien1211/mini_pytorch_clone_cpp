#include <gtest/gtest.h>

#include <stdexcept>
#include <string>
#include <vector>

#include "mini_torch/autograd.h"
#include "mini_torch/autograd_nodes.h"
#include "mini_torch/factory.h"
#include "mini_torch/tensor.h"
#include "test_utils.h"

// -----------------------------------------------------------------------------
// SumBackwardNode
// -----------------------------------------------------------------------------

TEST(SumBackwardTest, SumsAllElements) {
    mt::Tensor x({2, 3}, true);

    set_values(x, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});

    mt::Tensor out = x.sum();

    EXPECT_EQ(out.shape(), (std::vector<size_t>{1}));

    mt::Tensor grad = mt::Tensor({1}, false);
    set_values(grad, {2.0f});

    out.backward_propagate(grad);

    expect_shape(x.grad(), {2, 3});
    expect_values(x.grad(), {2.0f, 2.0f, 2.0f, 2.0f, 2.0f, 2.0f});
}

TEST(SumBackwardTest, SumsAlongDimension0) {
    mt::Tensor x({2, 3}, true);

    set_values(x, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});

    mt::Tensor out = x.sum(0);

    expect_shape(out, {3});

    mt::Tensor grad = mt::Tensor({3}, false);
    set_values(grad, {1.0f, 2.0f, 3.0f});

    out.backward_propagate(grad);

    expect_shape(x.grad(), {2, 3});
    expect_values(x.grad(), {1.0f, 2.0f, 3.0f, 1.0f, 2.0f, 3.0f});
}

TEST(SumBackwardTest, SumsAlongDimension1) {
    mt::Tensor x({2, 3}, true);

    set_values(x, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});

    mt::Tensor out = x.sum(1);

    expect_shape(out, {2});

    mt::Tensor grad = mt::Tensor({2}, false);
    set_values(grad, {2.0f, 3.0f});

    out.backward_propagate(grad);

    expect_shape(x.grad(), {2, 3});
    expect_values(x.grad(), {2.0f, 2.0f, 2.0f, 3.0f, 3.0f, 3.0f});
}

TEST(SumBackwardTest, HandlesNonContiguousInput) {
    mt::Tensor base({3, 2}, true);

    set_values(base, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});

    mt::Tensor x = base.transpose(0, 1);

    EXPECT_FALSE(x.is_contiguous());

    expect_shape(x, {2, 3});

    mt::Tensor out = x.sum(1);

    mt::Tensor grad = mt::Tensor({2}, false);
    set_values(grad, {2.0f, 3.0f});

    out.backward_propagate(grad);

    expect_shape(base.grad(), {3, 2});
    expect_values(base.grad(), {2.0f, 3.0f, 2.0f, 3.0f, 2.0f, 3.0f});
}

TEST(SumBackwardTest, DoesNotPropagateToInputWithoutGrad) {
    mt::Tensor x({2, 3}, false);

    set_values(x, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});

    mt::Tensor out = x.sum();

    mt::Tensor grad = mt::ones({1});
    out.backward_propagate(grad);

    EXPECT_FALSE(x.has_grad());
}

TEST(SumBackwardTest, GradientComputationDoesNotBuildGraph) {
    mt::Tensor x({2, 3}, true);

    set_values(x, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});

    mt::Tensor out = x.sum(1);

    mt::Tensor grad = mt::ones({2});
    out.backward_propagate(grad);

    mt::Tensor grad_x = x.grad();

    EXPECT_FALSE(grad_x.requires_grad());
    EXPECT_EQ(grad_x.grad_fn(), nullptr);
    EXPECT_TRUE(mt::is_grad_enabled());
}

// -----------------------------------------------------------------------------
// MeanBackwardNode
// -----------------------------------------------------------------------------

TEST(MeanBackwardTest, ComputesGradientForAllElements) {
    mt::Tensor x = mt::ones({2, 3}, true);

    mt::Tensor y = x.mean();
    float g = 1.0f / 6.0f;
    y.backward();

    expect_values(x.grad(), {g, g, g, g, g, g});
}

TEST(MeanBackwardTest, ComputesGradientAlongDimension0) {
    mt::Tensor x = mt::ones({2, 3}, true);

    mt::Tensor y = x.mean(0);
    mt::Tensor grad = mt::Tensor({3});

    grad.at({0}) = 2.0f;
    grad.at({1}) = 4.0f;
    grad.at({2}) = 6.0f;

    y.backward_propagate(grad);

    expect_values(x.grad(), {1.0f, 2.0f, 3.0f, 1.0f, 2.0f, 3.0f});
}

TEST(MeanBackwardTest, ComputesGradientAlongDimension1) {
    mt::Tensor x = mt::ones({2, 3}, true);

    mt::Tensor y = x.mean(1);
    mt::Tensor grad({2});

    grad.at({0}) = 6.0f;
    grad.at({1}) = 9.0f;

    y.backward_propagate(grad);

    expect_values(x.grad(), {2.0f, 2.0f, 2.0f, 3.0f, 3.0f, 3.0f});
}

TEST(MeanBackwardTest, HandlesNonContiguousInput) {
    mt::Tensor base = mt::ones({3, 2}, true);
    mt::Tensor x = base.transpose(0, 1);

    mt::Tensor y = x.mean(1);

    mt::Tensor grad({2});
    grad.at({0}) = 3.0f;
    grad.at({1}) = 6.0f;

    y.backward_propagate(grad);

    expect_shape(base.grad(), {3, 2});
    expect_values(base.grad(), {1.0f, 2.0f, 1.0f, 2.0f, 1.0f, 2.0f});
}

TEST(MeanBackwardTest, DoesNotBuildGraphDuringBackward) {
    mt::Tensor x = mt::ones({2, 3}, true);
    mt::Tensor y = x.mean(1);

    mt::Tensor grad = mt::ones({2}, true);

    y.backward_propagate(grad);

    EXPECT_FALSE(x.grad().requires_grad());
}
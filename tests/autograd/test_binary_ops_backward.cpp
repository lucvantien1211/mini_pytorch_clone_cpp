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
// AddBackwardNode
// -----------------------------------------------------------------------------

TEST(AddBackwardTest, PropagatesGradientToBothInputs) {
    mt::Tensor x({1}, true);
    mt::Tensor y({1}, true);
    x.storage_at(0) = 2.0f;
    y.storage_at(0) = 3.0f;

    mt::Tensor out = x + y;
    out.backward();

    EXPECT_FLOAT_EQ(x.grad().item(), 1.0f);
    EXPECT_FLOAT_EQ(y.grad().item(), 1.0f);
}

TEST(AddBackwardTest, PropagatesOnlyToInputsRequiringGrad) {
    mt::Tensor x({1}, true);
    mt::Tensor y({1}, false);

    mt::Tensor out = x + y;
    out.backward();

    EXPECT_FLOAT_EQ(x.grad().item(), 1.0f);
    EXPECT_FALSE(y.has_grad());
}

TEST(AddBackwardTest, ReducesGradientForBroadcastInputs) {
    mt::Tensor a = mt::ones({2, 1}, true);
    mt::Tensor b = mt::ones({1, 3}, true);
    mt::Tensor out = a + b;
    mt::Tensor grad = mt::arange(1.0f, 7.0f).reshape({2, 3});

    out.backward_propagate(grad);

    expect_shape(a.grad(), {2, 1});
    expect_values(a.grad(), {6.0f, 15.0f});
    expect_shape(b.grad(), {1, 3});
    expect_values(b.grad(), {5.0f, 7.0f, 9.0f});
}

TEST(AddBackwardTest, PropagatesCustomGradientForSameShapeInputs) {
    mt::Tensor a = mt::ones({2, 2}, true);
    mt::Tensor b = mt::ones({2, 2}, true);
    mt::Tensor grad = mt::arange(1.0f, 5.0f).reshape({2, 2});

    mt::Tensor out = a + b;
    out.backward_propagate(grad);

    expect_values(a.grad(), {1.0f, 2.0f, 3.0f, 4.0f});
    expect_values(b.grad(), {1.0f, 2.0f, 3.0f, 4.0f});
}

TEST(AddBackwardTest, DoesNotPropagateToBroadcastInputWithoutGrad) {
    mt::Tensor a = mt::ones({2, 1}, true);
    mt::Tensor b = mt::ones({1, 3}, false);
    mt::Tensor out = a + b;
    mt::Tensor grad = mt::arange(1.0f, 7.0f).reshape({2, 3});

    out.backward_propagate(grad);

    expect_values(a.grad(), {6.0f, 15.0f});
    EXPECT_FALSE(b.has_grad());
}

TEST(AddBackwardTest, AccumulatesGradientFromSeparatePaths) {
    mt::Tensor x({1}, true);
    mt::Tensor y({1}, true);

    mt::Tensor left = x + y;
    mt::Tensor right = x + y;
    mt::Tensor loss = left + right;
    loss.backward();

    EXPECT_FLOAT_EQ(x.grad().item(), 2.0f);
    EXPECT_FLOAT_EQ(y.grad().item(), 2.0f);
}

TEST(AddBackwardTest, PropagatesThroughIntermediateTensorWithBroadcast) {
    mt::Tensor x = mt::ones({2, 1}, true);
    mt::Tensor y = mt::ones({1, 3}, true);

    mt::Tensor z = x + y;
    mt::Tensor out = z + y;
    out.backward_propagate(mt::ones({2, 3}));

    expect_values(x.grad(), {3.0f, 3.0f});
    expect_values(y.grad(), {4.0f, 4.0f, 4.0f});
}

TEST(AddBackwardTest, AccumulatesWhenIntermediateIsUsedTwice) {
    mt::Tensor x = mt::ones({2, 1}, true);
    mt::Tensor y = mt::ones({1, 3}, true);

    mt::Tensor z = x + y;
    mt::Tensor out = z + z;
    out.backward_propagate(mt::ones({2, 3}));

    expect_values(x.grad(), {6.0f, 6.0f});
    expect_values(y.grad(), {4.0f, 4.0f, 4.0f});
}

// -----------------------------------------------------------------------------
// SubBackwardNode
// -----------------------------------------------------------------------------

TEST(SubBackwardTest, PropagatesGradientWithCorrectSigns) {
    mt::Tensor a({3}, true);
    mt::Tensor b({3}, true);
    mt::Tensor grad({3});
    set_values(grad, {2.0f, -3.0f, 4.0f});

    mt::Tensor out = a - b;
    out.backward_propagate(grad);

    expect_values(a.grad(), {2.0f, -3.0f, 4.0f});
    expect_values(b.grad(), {-2.0f, 3.0f, -4.0f});
}

TEST(SubBackwardTest, ReducesGradientForBroadcastInputs) {
    mt::Tensor a = mt::ones({2, 1}, true);
    mt::Tensor b = mt::ones({1, 3}, true);
    mt::Tensor out = a - b;
    mt::Tensor grad = mt::arange(1.0f, 7.0f).reshape({2, 3});

    out.backward_propagate(grad);

    expect_values(a.grad(), {6.0f, 15.0f});
    expect_values(b.grad(), {-5.0f, -7.0f, -9.0f});
}

// -----------------------------------------------------------------------------
// MulBackwardNode
// -----------------------------------------------------------------------------

TEST(MulBackwardTest, PropagatesGradientToBothInputs) {
    mt::Tensor a({3}, true);
    mt::Tensor b({3}, true);
    set_values(a, {2.0f, 3.0f, 4.0f});
    set_values(b, {5.0f, 6.0f, 7.0f});
    mt::Tensor grad({3});
    set_values(grad, {1.0f, 2.0f, 3.0f});

    mt::Tensor out = a * b;
    out.backward_propagate(grad);

    expect_values(a.grad(), {5.0f, 12.0f, 21.0f});
    expect_values(b.grad(), {2.0f, 6.0f, 12.0f});
}

TEST(MulBackwardTest, ReducesGradientAfterElementwiseMultiplication) {
    mt::Tensor a({2, 1}, true);
    mt::Tensor b({1, 3}, true);
    set_values(a, {2.0f, 3.0f});
    set_values(b, {4.0f, 5.0f, 6.0f});
    mt::Tensor grad = mt::arange(1.0f, 7.0f).reshape({2, 3});

    mt::Tensor out = a * b;
    out.backward_propagate(grad);

    expect_shape(a.grad(), {2, 1});
    expect_values(a.grad(), {32.0f, 77.0f});
    expect_shape(b.grad(), {1, 3});
    expect_values(b.grad(), {14.0f, 19.0f, 24.0f});
}

TEST(MulBackwardTest, DoesNotPropagateToInputWithoutGrad) {
    mt::Tensor a({2}, true);
    mt::Tensor b({2}, false);
    set_values(a, {2.0f, 3.0f});
    set_values(b, {4.0f, 5.0f});

    mt::Tensor out = a * b;
    mt::Tensor grad = mt::arange(1.0f, 3.0f).reshape({2});
    out.backward_propagate(grad);

    expect_values(a.grad(), {4.0f, 10.0f});
    EXPECT_FALSE(b.has_grad());
}

TEST(MulBackwardTest, GradientComputationDoesNotBuildGraph) {
    mt::Tensor a({2}, true);
    mt::Tensor b({2}, true);
    set_values(a, {2.0f, 3.0f});
    set_values(b, {4.0f, 5.0f});

    mt::Tensor out = a * b;
    mt::Tensor grad = mt::arange(1.0f, 3.0f).reshape({2});
    out.backward_propagate(grad);

    mt::Tensor grad_a = a.grad();
    mt::Tensor grad_b = b.grad();
    EXPECT_FALSE(grad_a.requires_grad());
    EXPECT_FALSE(grad_b.requires_grad());
    EXPECT_EQ(grad_a.grad_fn(), nullptr);
    EXPECT_EQ(grad_b.grad_fn(), nullptr);
    EXPECT_TRUE(mt::is_grad_enabled());
}

// -----------------------------------------------------------------------------
// DivBackwardNode
// -----------------------------------------------------------------------------

TEST(DivBackwardTest, PropagatesGradientToBothInputs) {
    mt::Tensor a({3}, true);
    mt::Tensor b({3}, true);
    set_values(a, {8.0f, 12.0f, 20.0f});
    set_values(b, {2.0f, 3.0f, 4.0f});
    mt::Tensor grad({3});
    set_values(grad, {1.0f, 2.0f, 3.0f});

    mt::Tensor out = a / b;
    out.backward_propagate(grad);

    expect_values(a.grad(), {0.5f, 2.0f / 3.0f, 0.75f});
    expect_values(b.grad(), {-2.0f, -8.0f / 3.0f, -3.75f});
}

TEST(DivBackwardTest, ReducesGradientAfterElementwiseDivision) {
    mt::Tensor a({2, 1}, true);
    mt::Tensor b({1, 3}, true);
    set_values(a, {8.0f, 12.0f});
    set_values(b, {2.0f, 3.0f, 4.0f});
    mt::Tensor grad = mt::arange(1.0f, 7.0f).reshape({2, 3});

    mt::Tensor out = a / b;
    out.backward_propagate(grad);

    expect_values(a.grad(), {0.5f + 2.0f / 3.0f + 0.75f, 2.0f + 5.0f / 3.0f + 1.5f});
    expect_values(b.grad(), {-14.0f, -76.0f / 9.0f, -6.0f});
}
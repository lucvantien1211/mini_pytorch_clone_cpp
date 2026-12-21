#include <gtest/gtest.h>

#include <stdexcept>
#include <vector>

#include "mini_torch/autograd.h"
#include "mini_torch/autograd_nodes.h"
#include "mini_torch/factory.h"
#include "mini_torch/tensor.h"
#include "mini_torch/tensor_iterator.h"
#include "test_utils.h"

TEST(ReshapeBackwardTest, RestoresOriginalShapeAndValues) {
    mt::Tensor x({2, 3}, true);
    set_values(x, {1, 2, 3, 4, 5, 6});

    mt::Tensor y = x.reshape({3, 2});

    mt::Tensor grad_output({3, 2});
    set_values(grad_output, {1, 2, 3, 4, 5, 6});

    y.backward_propagate(grad_output);

    expect_shape(x.grad(), {2, 3});
    expect_values(x.grad(), {1, 2, 3, 4, 5, 6});
}

TEST(ReshapeBackwardTest, PropagatesThroughIntermediateTensor) {
    mt::Tensor x({2, 3}, true);

    mt::Tensor y = x.reshape({3, 2});
    mt::Tensor z = y + y;
    mt::Tensor loss = z.sum();

    loss.backward();

    expect_shape(x.grad(), {2, 3});
    expect_values(x.grad(), {2, 2, 2, 2, 2, 2});
}

TEST(ReshapeBackwardTest, DoesNotBuildGraphDuringBackward) {
    mt::Tensor x({2, 3}, true);

    mt::Tensor y = x.reshape({3, 2});

    mt::Tensor grad_output({3, 2});
    set_values(grad_output, {1, 2, 3, 4, 5, 6});

    y.backward_propagate(grad_output);

    EXPECT_FALSE(x.grad().requires_grad());
    EXPECT_EQ(x.grad().grad_fn(), nullptr);
}

TEST(FlattenBackwardTest, RestoresOriginalShapeAndValues) {
    mt::Tensor x({2, 3}, true);

    mt::Tensor y = x.flatten();
    expect_shape(y, {6});

    mt::Tensor grad_output({6});
    set_values(grad_output, {1, 2, 3, 4, 5, 6});

    y.backward_propagate(grad_output);

    expect_shape(x.grad(), {2, 3});
    expect_values(x.grad(), {1, 2, 3, 4, 5, 6});
}

TEST(PermuteBackwardTest, AppliesInversePermutation) {
    mt::Tensor x({2, 3, 4}, true);

    mt::Tensor y = x.permute({2, 0, 1});

    expect_shape(y, {4, 2, 3});

    mt::Tensor grad_output({4, 2, 3});

    for (size_t i = 0; i < grad_output.numel(); ++i) {
        grad_output.storage_at(i) = static_cast<float>(i + 1);
    }

    y.backward_propagate(grad_output);

    expect_shape(x.grad(), {2, 3, 4});

    mt::Tensor expected = grad_output.permute({1, 2, 0});

    mt::IndexIterator iter(x.grad().shape());

    while (!iter.done()) {
        auto index = iter.index();
        EXPECT_FLOAT_EQ(x.grad().at(index), expected.at(index));
        iter.next();
    }
}

TEST(TransposeBackwardTest, AppliesTransposeAgain) {
    mt::Tensor x({2, 3}, true);

    mt::Tensor y = x.transpose(0, 1);
    expect_shape(y, {3, 2});

    mt::Tensor grad_output({3, 2});
    set_values(grad_output, {1, 2, 3, 4, 5, 6});

    y.backward_propagate(grad_output);

    expect_shape(x.grad(), {2, 3});
    expect_values(x.grad(), {1, 3, 5, 2, 4, 6});
}

TEST(ExpandBackwardTest, ReducesGradientAlongExpandedDimension) {
    mt::Tensor x({1, 3}, true);
    set_values(x, {1.0f, 2.0f, 3.0f});

    mt::Tensor y = x.expand({2, 3});

    expect_shape(y, {2, 3});
    EXPECT_FALSE(y.is_contiguous());

    mt::Tensor loss = y.sum();

    loss.backward();

    expect_shape(x.grad(), {1, 3});
    expect_values(x.grad(), {2.0f, 2.0f, 2.0f});
}

TEST(ExpandBackwardTest, ReducesGradientAlongMultipleExpandedDimensions) {
    mt::Tensor x({1, 1, 2}, true);
    set_values(x, {1.0f, 2.0f});

    mt::Tensor y = x.expand({2, 3, 2});

    mt::Tensor loss = y.sum();

    loss.backward();

    expect_shape(x.grad(), {1, 1, 2});
    expect_values(x.grad(), {6.0f, 6.0f});
}

TEST(ExpandBackwardTest, PreservesNonExpandedDimensions) {
    mt::Tensor x({2, 1, 3}, true);
    set_values(x, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});

    mt::Tensor y = x.expand({2, 4, 3});

    mt::Tensor loss = y.sum();

    loss.backward();

    expect_shape(x.grad(), {2, 1, 3});
    expect_values(x.grad(), {4.0f, 4.0f, 4.0f, 4.0f, 4.0f, 4.0f});
}

TEST(ExpandBackwardTest, PropagatesThroughIntermediateTensor) {
    mt::Tensor x({1, 2}, true);
    set_values(x, {1.0f, 2.0f});

    mt::Tensor y = x.expand({3, 2});
    mt::Tensor z = y + y;

    mt::Tensor loss = z.sum();

    loss.backward();
    expect_values(x.grad(), {6.0f, 6.0f});
}

TEST(ExpandBackwardTest, GradientComputationDoesNotBuildGraph) {
    mt::Tensor x({1, 2}, true);
    set_values(x, {1.0f, 2.0f});

    mt::Tensor y = x.expand({3, 2});
    mt::Tensor loss = y.sum();

    loss.backward();

    EXPECT_FALSE(x.grad().requires_grad());
}

TEST(SqueezeBackwardTest, RestoresDimensionAfterBackward) {
    mt::Tensor x({2, 1, 3}, true);
    set_values(x, {1, 2, 3, 4, 5, 6});

    mt::Tensor y = x.squeeze(1);
    expect_shape(y, {2, 3});

    mt::Tensor loss = y.sum();
    loss.backward();

    expect_shape(x.grad(), {2, 1, 3});
    expect_values(x.grad(), {1, 1, 1, 1, 1, 1});
}

TEST(SqueezeBackwardTest, RestoresAllSingletonDimensions) {
    mt::Tensor x({1, 2, 1, 3, 1}, true);
    set_values(x, {1, 2, 3, 4, 5, 6});

    mt::Tensor y = x.squeeze();
    expect_shape(y, {2, 3});

    mt::Tensor loss = y.sum();
    loss.backward();

    expect_shape(x.grad(), {1, 2, 1, 3, 1});
    expect_values(x.grad(), {1, 1, 1, 1, 1, 1});
}

TEST(SqueezeBackwardTest, HandlesNonSingletonDimension) {
    mt::Tensor x({2, 3}, true);
    set_values(x, {1, 2, 3, 4, 5, 6});

    mt::Tensor y = x.squeeze(1);
    expect_shape(y, {2, 3});

    mt::Tensor loss = y.sum();
    loss.backward();

    expect_shape(x.grad(), {2, 3});
    expect_values(x.grad(), {1, 1, 1, 1, 1, 1});
}

TEST(UnsqueezeBackwardTest, RemovesInsertedDimensionAfterBackward) {
    mt::Tensor x({2, 3}, true);
    set_values(x, {1, 2, 3, 4, 5, 6});

    mt::Tensor y = x.unsqueeze(1);
    expect_shape(y, {2, 1, 3});

    mt::Tensor loss = y.sum();
    loss.backward();

    expect_shape(x.grad(), {2, 3});
    expect_values(x.grad(), {1, 1, 1, 1, 1, 1});
}

TEST(UnsqueezeBackwardTest, HandlesInsertionAtBeginning) {
    mt::Tensor x({2, 3}, true);
    set_values(x, {1, 2, 3, 4, 5, 6});

    mt::Tensor y = x.unsqueeze(0);
    expect_shape(y, {1, 2, 3});

    mt::Tensor loss = y.sum();
    loss.backward();

    expect_shape(x.grad(), {2, 3});
    expect_values(x.grad(), {1, 1, 1, 1, 1, 1});
}

TEST(UnsqueezeBackwardTest, HandlesInsertionAtEnd) {
    mt::Tensor x({2, 3}, true);
    set_values(x, {1, 2, 3, 4, 5, 6});

    mt::Tensor y = x.unsqueeze(2);
    expect_shape(y, {2, 3, 1});

    mt::Tensor loss = y.sum();
    loss.backward();

    expect_shape(x.grad(), {2, 3});
    expect_values(x.grad(), {1, 1, 1, 1, 1, 1});
}

TEST(UnsqueezeBackwardTest, PropagatesThroughIntermediateOperations) {
    mt::Tensor x({2, 3}, true);
    set_values(x, {1, 2, 3, 4, 5, 6});

    mt::Tensor y = x.unsqueeze(1);
    mt::Tensor z = y + y;

    mt::Tensor loss = z.sum();
    loss.backward();

    expect_values(x.grad(), {2, 2, 2, 2, 2, 2});
}
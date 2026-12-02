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
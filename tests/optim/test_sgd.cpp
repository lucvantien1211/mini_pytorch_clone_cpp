#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

#include "mini_torch/autograd.h"
#include "mini_torch/nn.h"
#include "mini_torch/optim.h"
#include "mini_torch/tensor.h"
#include "test_utils.h"

// ============================================================
// mt::SGD Update Tests
// ============================================================

TEST(SGDTest, UpdatesParameter) {
    mt::Tensor data({2}, true);
    set_values(data, {1.0f, 2.0f});

    mt::nn::Parameter param(data);

    mt::Tensor input({2});
    set_values(input, {3.0f, 4.0f});

    mt::SGD optimizer({&param}, 0.1f);

    mt::Tensor loss = (param.data() * input).sum();
    loss.backward();

    optimizer.step();

    EXPECT_FLOAT_EQ(param.data().storage_at(0), 0.7f);
    EXPECT_FLOAT_EQ(param.data().storage_at(1), 1.6f);
}

TEST(SGDTest, UpdatesMultipleParameters) {
    mt::Tensor data1({2}, true);
    mt::Tensor data2({2}, true);

    set_values(data1, {1.0f, 2.0f});
    set_values(data2, {3.0f, 4.0f});

    mt::nn::Parameter param1(data1);
    mt::nn::Parameter param2(data2);

    mt::Tensor input1({2});
    mt::Tensor input2({2});

    set_values(input1, {1.0f, 2.0f});
    set_values(input2, {3.0f, 4.0f});

    mt::SGD optimizer({&param1, &param2}, 0.1f);

    mt::Tensor loss = (param1.data() * input1).sum() + (param2.data() * input2).sum();

    loss.backward();

    optimizer.step();

    EXPECT_FLOAT_EQ(param1.data().storage_at(0), 0.9f);
    EXPECT_FLOAT_EQ(param1.data().storage_at(1), 1.8f);

    EXPECT_FLOAT_EQ(param2.data().storage_at(0), 2.7f);
    EXPECT_FLOAT_EQ(param2.data().storage_at(1), 3.6f);
}

TEST(SGDTest, SkipsParameterWithoutGradient) {
    mt::Tensor data1({2}, true);
    mt::Tensor data2({2}, false);

    set_values(data1, {1.0f, 2.0f});
    set_values(data2, {3.0f, 4.0f});

    mt::nn::Parameter param1(data1);
    mt::nn::Parameter param2(data2);

    mt::Tensor input({2});
    set_values(input, {1.0f, 1.0f});

    mt::SGD optimizer({&param1, &param2}, 0.1f);

    mt::Tensor loss = (param1.data() * input).sum();
    loss.backward();

    EXPECT_TRUE(param1.data().has_grad());
    EXPECT_FALSE(param2.data().has_grad());

    optimizer.step();

    EXPECT_FLOAT_EQ(param1.data().storage_at(0), 0.9f);
    EXPECT_FLOAT_EQ(param1.data().storage_at(1), 1.9f);

    EXPECT_FLOAT_EQ(param2.data().storage_at(0), 3.0f);
    EXPECT_FLOAT_EQ(param2.data().storage_at(1), 4.0f);
}

TEST(SGDTest, ZeroLearningRate) {
    mt::Tensor data({2}, true);
    set_values(data, {1.0f, 2.0f});

    mt::nn::Parameter param(data);

    mt::Tensor input({2});
    set_values(input, {3.0f, 4.0f});

    mt::SGD optimizer({&param}, 0.0f);

    mt::Tensor loss = (param.data() * input).sum();
    loss.backward();

    optimizer.step();

    EXPECT_FLOAT_EQ(param.data().storage_at(0), 1.0f);
    EXPECT_FLOAT_EQ(param.data().storage_at(1), 2.0f);
}

TEST(SGDTest, UpdatesParameterAcrossSteps) {
    mt::Tensor data({2}, true);
    set_values(data, {1.0f, 2.0f});

    mt::nn::Parameter param(data);

    mt::Tensor input({2});
    set_values(input, {1.0f, 2.0f});

    mt::SGD optimizer({&param}, 0.1f);

    for (int i = 0; i < 2; ++i) {
        optimizer.zero_grad();

        mt::Tensor loss = (param.data() * input).sum();
        loss.backward();

        optimizer.step();
    }

    EXPECT_FLOAT_EQ(param.data().storage_at(0), 0.8f);
    EXPECT_FLOAT_EQ(param.data().storage_at(1), 1.6f);
}

// ============================================================
// mt::SGD Autograd Tests
// ============================================================

TEST(SGDTest, DoesNotBuildGraph) {
    mt::Tensor data({2}, true);
    set_values(data, {1.0f, 2.0f});

    mt::nn::Parameter param(data);

    mt::Tensor input({2});
    set_values(input, {3.0f, 4.0f});

    mt::SGD optimizer({&param}, 0.1f);

    mt::Tensor loss = (param.data() * input).sum();
    loss.backward();

    ASSERT_TRUE(param.data().is_leaf());
    ASSERT_EQ(param.data().grad_fn(), nullptr);

    EXPECT_TRUE(mt::is_grad_enabled());

    optimizer.step();

    EXPECT_TRUE(mt::is_grad_enabled());
    EXPECT_TRUE(param.data().is_leaf());
    EXPECT_EQ(param.data().grad_fn(), nullptr);
}

TEST(SGDTest, PreservesParameterShape) {
    mt::Tensor data({2, 3}, true);
    set_values(data, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});

    mt::nn::Parameter param(data);

    mt::Tensor input({2, 3});
    set_values(input, {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f});

    mt::SGD optimizer({&param}, 0.1f);

    mt::Tensor loss = (param.data() * input).sum();
    loss.backward();

    optimizer.step();

    EXPECT_EQ(param.data().shape(), (std::vector<size_t>{2, 3}));
}

TEST(SGDTest, UpdatesNonContiguousParameter) {
    mt::Tensor base({2, 3}, true);
    set_values(base, {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f});

    mt::Tensor transposed = base.transpose(0, 1);
    mt::nn::Parameter param(transposed);

    mt::Tensor input({3, 2});
    set_values(input, {1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f});

    mt::SGD optimizer({&param}, 0.1f);

    param.data().accumulate_grad(input);

    optimizer.step();

    EXPECT_FALSE(param.data().is_contiguous());

    // mt::nn::Parameter is a view of base, so updates must be
    // reflected in the original mt::Tensor's storage.
    for (size_t i = 0; i < base.numel(); ++i) {
        EXPECT_FLOAT_EQ(base.storage_at(i), static_cast<float>(i + 1) - 0.1f);
    }
}

// ============================================================
// Optimizer Tests
// ============================================================

TEST(OptimizerTest, ClearsExistingGradient) {
    mt::Tensor data({2}, true);
    set_values(data, {1.0f, 2.0f});

    mt::nn::Parameter param(data);

    mt::Tensor input({2});
    set_values(input, {3.0f, 4.0f});

    mt::SGD optimizer({&param}, 0.1f);

    mt::Tensor loss = (param.data() * input).sum();
    loss.backward();

    ASSERT_TRUE(param.data().has_grad());

    optimizer.zero_grad();

    EXPECT_FALSE(param.data().has_grad());
}

TEST(OptimizerTest, HandlesParameterWithoutGradient) {
    mt::Tensor data({2}, true);
    set_values(data, {1.0f, 2.0f});

    mt::nn::Parameter param(data);

    mt::SGD optimizer({&param}, 0.1f);

    EXPECT_NO_THROW(optimizer.zero_grad());
    EXPECT_FALSE(param.data().has_grad());
}

TEST(OptimizerTest, ClearsMultipleParameterGradients) {
    mt::Tensor data1({2}, true);
    mt::Tensor data2({2}, true);

    set_values(data1, {1.0f, 2.0f});
    set_values(data2, {3.0f, 4.0f});

    mt::nn::Parameter param1(data1);
    mt::nn::Parameter param2(data2);

    mt::Tensor input1({2});
    mt::Tensor input2({2});

    set_values(input1, {1.0f, 1.0f});
    set_values(input2, {2.0f, 2.0f});

    mt::SGD optimizer({&param1, &param2}, 0.1f);

    mt::Tensor loss = (param1.data() * input1).sum() + (param2.data() * input2).sum();

    loss.backward();

    ASSERT_TRUE(param1.data().has_grad());
    ASSERT_TRUE(param2.data().has_grad());

    optimizer.zero_grad();

    EXPECT_FALSE(param1.data().has_grad());
    EXPECT_FALSE(param2.data().has_grad());
}

TEST(OptimizerTest, AllowsGradientAccumulationAfterZeroGrad) {
    mt::Tensor data({2}, true);
    set_values(data, {1.0f, 2.0f});

    mt::nn::Parameter param(data);

    mt::Tensor input({2});
    set_values(input, {3.0f, 4.0f});

    mt::SGD optimizer({&param}, 0.1f);

    mt::Tensor loss = (param.data() * input).sum();

    loss.backward();

    ASSERT_TRUE(param.data().has_grad());

    optimizer.zero_grad();

    EXPECT_FALSE(param.data().has_grad());

    loss = (param.data() * input).sum();
    loss.backward();

    mt::Tensor grad = param.data().grad();

    EXPECT_FLOAT_EQ(grad.storage_at(0), 3.0f);
    EXPECT_FLOAT_EQ(grad.storage_at(1), 4.0f);
}

// ============================================================
// Validation Tests
// ============================================================

TEST(SGDTest, RejectsNegativeLearningRate) {
    EXPECT_THROW(mt::SGD optimizer({}, -0.1f), std::invalid_argument);
}

TEST(SGDTest, RejectsNaNLearningRate) {
    const float lr = std::numeric_limits<float>::quiet_NaN();

    EXPECT_THROW(mt::SGD optimizer({}, lr), std::invalid_argument);
}

TEST(SGDTest, RejectsInfiniteLearningRate) {
    const float lr = std::numeric_limits<float>::infinity();

    EXPECT_THROW(mt::SGD optimizer({}, lr), std::invalid_argument);
}

TEST(OptimizerTest, RejectsNullParameter) {
    EXPECT_THROW(mt::SGD optimizer({nullptr}, 0.1f), std::invalid_argument);
}

TEST(SGDTest, ReturnsLearningRate) {
    mt::SGD optimizer({}, 0.01f);

    EXPECT_FLOAT_EQ(optimizer.lr(), 0.01f);
}
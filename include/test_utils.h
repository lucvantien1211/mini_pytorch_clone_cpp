#pragma once

#include <gtest/gtest.h>

#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>

#include "mini_torch/tensor.h"

namespace {

void set_values(mt::Tensor& tensor, std::initializer_list<float> values) {
    ASSERT_EQ(tensor.numel(), values.size());
    size_t i = 0;
    for (float value : values) {
        tensor.storage_at(i++) = value;
    }
}

void expect_values(mt::Tensor tensor, std::initializer_list<float> expected) {
    ASSERT_EQ(tensor.numel(), expected.size());
    size_t i = 0;
    for (float value : expected) {
        EXPECT_FLOAT_EQ(tensor.storage_at(i++), value);
    }
}

void expect_shape(const mt::Tensor& tensor, const std::vector<size_t>& expected_shape) {
    EXPECT_EQ(tensor.shape(), expected_shape);
}

}  // namespace
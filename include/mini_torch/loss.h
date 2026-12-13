#pragma once

#include "mini_torch/tensor.h"

namespace mt {

Tensor cross_entropy(const Tensor& logits, const Tensor& targets);

}
#include "mini_torch/optim.h"

#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

#include "mini_torch/nn.h"
#include "mini_torch/tensor_iterator.h"

namespace mt {
Optimizer::Optimizer(std::vector<nn::Parameter*> params) : params_(std::move(params)) {
    for (nn::Parameter* param : params_) {
        if (param == nullptr) {
            throw std::invalid_argument("Optimizer received a null parameter");
        }
    }
}

void Optimizer::zero_grad() {
    for (nn::Parameter* param : params_) {
        param->data().zero_grad();
    }
}

SGD::SGD(std::vector<nn::Parameter*> params, float lr) : Optimizer(std::move(params)), lr_(lr) {
    if (!std::isfinite(lr_) || lr_ < 0.0f) {
        throw std::invalid_argument("Learning rate must be finite and non-negative");
    }
}

void SGD::step() {
    for (nn::Parameter* param : params_) {
        Tensor& data = param->data();

        // Skip parameters that do not require gradients.
        if (!data.requires_grad() || !data.has_grad()) {
            continue;
        }

        Tensor grad = data.grad();

        if (data.shape() != grad.shape()) {
            throw std::runtime_error("Parameter and gradient must have the same shape");
        }

        IndexIterator iter(data.shape());

        while (!iter.done()) {
            const std::vector<size_t>& idx = iter.index();
            data.at(idx) -= lr_ * grad.at(idx);
            iter.next();
        }
    }
}

float SGD::lr() const { return lr_; }
}  // namespace mt
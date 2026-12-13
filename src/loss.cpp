#include "mini_torch/loss.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "mini_torch/autograd_nodes.h"

namespace mt {

Tensor cross_entropy(const Tensor& logits, const Tensor& targets) {
    const auto& shape = logits.shape();

    if (shape.size() != 2) {
        throw std::invalid_argument("cross_entropy expects logits with shape {N, C}");
    }

    const size_t batch_size = shape[0];
    const size_t num_classes = shape[1];

    if (targets.shape() != std::vector<size_t>{batch_size}) {
        throw std::invalid_argument("cross_entropy expects targets with shape {N}");
    }

    if (batch_size == 0 || num_classes == 0) {
        throw std::invalid_argument("cross_entropy expects non-empty logits");
    }

    bool requires_grad = is_grad_enabled() && logits.requires_grad();
    Tensor out({1}, requires_grad);

    float total_loss = 0.0f;

    for (size_t i = 0; i < batch_size; ++i) {
        float max_logit = logits.at({i, 0});

        for (size_t j = 1; j < num_classes; ++j) {
            max_logit = std::max(max_logit, logits.at({i, j}));
        }

        float exp_sum = 0.0f;

        for (size_t j = 0; j < num_classes; ++j) {
            exp_sum += std::exp(logits.at({i, j}) - max_logit);
        }

        const size_t target = static_cast<size_t>(targets.at({i}));

        if (target >= num_classes) {
            throw std::invalid_argument("cross_entropy target out of range");
        }

        total_loss += std::log(exp_sum) - (logits.at({i, target}) - max_logit);
    }

    out.at({0}) = total_loss / batch_size;

    if (requires_grad) {
        out.impl_->set_grad_fn(std::make_shared<CrossEntropyBackwardNode>(logits, targets));
    }

    return out;
}

}  // namespace mt
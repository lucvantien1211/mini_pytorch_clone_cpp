#include "mini_torch/autograd_nodes.h"

#include <cmath>
#include <optional>
#include <stdexcept>
#include <vector>

#include "mini_torch/autograd.h"
#include "mini_torch/factory.h"
#include "mini_torch/tensor.h"
#include "mini_torch/tensor_iterator.h"

namespace mt {
Tensor reduce_to_shape(const Tensor& grad, const std::vector<size_t>& target_shape) {
    std::vector<size_t> grad_shape = grad.shape();
    size_t grad_ndim = grad_shape.size();
    size_t target_ndim = target_shape.size();

    if (grad_ndim < target_ndim) {
        throw std::runtime_error(
            "Gradient tensor must have at least as many dimensions "
            "as the target shape");
    }

    size_t d = grad_ndim - target_ndim;

    // Validate broadcasting compatibility.
    for (size_t dim = 0; dim < target_ndim; ++dim) {
        const size_t grad_dim = grad_shape[d + dim];
        const size_t target_dim = target_shape[dim];

        if (target_dim != 1 && target_dim != grad_dim) {
            throw std::runtime_error("Gradient shape is incompatible with target shape");
        }
    }

    Tensor out(target_shape, false);

    IndexIterator iter(grad_shape);
    while (!iter.done()) {
        std::vector<size_t> grad_index = iter.index();
        std::vector<size_t> out_index(target_ndim);

        for (size_t dim = 0; dim < target_ndim; ++dim) {
            out_index[dim] = target_shape[dim] > 1 ? grad_index[d + dim] : 0;
        }

        out.at(out_index) += grad.at(grad_index);

        iter.next();
    }

    return out;
}

// AddBackwardNode
AddBackwardNode::AddBackwardNode(const mt::Tensor& lhs, const mt::Tensor& rhs)
    : lhs_(lhs), rhs_(rhs) {};

std::string AddBackwardNode::name() const { return "AddBackward"; }

void AddBackwardNode::backward(const Tensor& grad_output) {
    if (lhs_.requires_grad()) {
        Tensor grad_lhs = reduce_to_shape(grad_output, lhs_.shape());
        lhs_.backward_propagate(grad_lhs);
    }

    if (rhs_.requires_grad()) {
        Tensor grad_rhs = reduce_to_shape(grad_output, rhs_.shape());
        rhs_.backward_propagate(grad_rhs);
    }
}

// SubBackwardNode
SubBackwardNode::SubBackwardNode(const mt::Tensor& lhs, const mt::Tensor& rhs)
    : lhs_(lhs), rhs_(rhs) {};

std::string SubBackwardNode::name() const { return "SubBackward"; }

void SubBackwardNode::backward(const Tensor& grad_output) {
    if (lhs_.requires_grad()) {
        Tensor grad_lhs = reduce_to_shape(grad_output, lhs_.shape());
        lhs_.backward_propagate(grad_lhs);
    }

    if (rhs_.requires_grad()) {
        Tensor grad_rhs = -1.0f * reduce_to_shape(grad_output, rhs_.shape());
        rhs_.backward_propagate(grad_rhs);
    }
}

// MulBackwardNode
MulBackwardNode::MulBackwardNode(const mt::Tensor& lhs, const mt::Tensor& rhs)
    : lhs_(lhs), rhs_(rhs) {};

std::string MulBackwardNode::name() const { return "MulBackward"; }

void MulBackwardNode::backward(const Tensor& grad_output) {
    if (lhs_.requires_grad()) {
        Tensor grad_lhs = reduce_to_shape(grad_output * rhs_, lhs_.shape());
        lhs_.backward_propagate(grad_lhs);
    }

    if (rhs_.requires_grad()) {
        Tensor grad_rhs = reduce_to_shape(grad_output * lhs_, rhs_.shape());
        rhs_.backward_propagate(grad_rhs);
    }
}

// DivBackwardNode
DivBackwardNode::DivBackwardNode(const mt::Tensor& lhs, const mt::Tensor& rhs)
    : lhs_(lhs), rhs_(rhs) {};

std::string DivBackwardNode::name() const { return "DivBackward"; }

void DivBackwardNode::backward(const Tensor& grad_output) {
    if (lhs_.requires_grad()) {
        Tensor grad_lhs = reduce_to_shape(grad_output / rhs_, lhs_.shape());
        lhs_.backward_propagate(grad_lhs);
    }

    if (rhs_.requires_grad()) {
        Tensor grad_rhs =
            -1.0f * reduce_to_shape(grad_output * (lhs_ / (rhs_ * rhs_)), rhs_.shape());
        rhs_.backward_propagate(grad_rhs);
    }
}

// MatmulBackwardNode
MatmulBackwardNode::MatmulBackwardNode(const mt::Tensor& lhs, const mt::Tensor& rhs)
    : lhs_(lhs), rhs_(rhs) {};

std::string MatmulBackwardNode::name() const { return "MatmulBackward"; }

void MatmulBackwardNode::backward(const Tensor& grad_output) {
    if (lhs_.requires_grad()) {
        Tensor grad_lhs = grad_output.matmul(rhs_.transpose(0, 1));
        lhs_.backward_propagate(grad_lhs);
    }

    if (rhs_.requires_grad()) {
        Tensor grad_rhs = lhs_.transpose(0, 1).matmul(grad_output);
        rhs_.backward_propagate(grad_rhs);
    }
}

// SumBackwardNode
SumBackwardNode::SumBackwardNode(const mt::Tensor& input, std::optional<size_t> dim)
    : input_(input) {
    if (dim.has_value()) {
        dim_ = *dim;
        is_all_dim_reduction_ = false;
    } else {
        is_all_dim_reduction_ = true;
    }
}

std::string SumBackwardNode::name() const { return "SumBackward"; }

void SumBackwardNode::backward(const Tensor& grad_output) {
    if (input_.requires_grad()) {
        Tensor grad_input(input_.shape(), false);

        if (is_all_dim_reduction_) {
            float g = grad_output.item();
            IndexIterator iter(input_.shape());

            while (!iter.done()) {
                std::vector<size_t> index = iter.index();
                grad_input.at(index) = g;
                iter.next();
            }
        } else {
            grad_input = grad_output.unsqueeze(dim_).expand(input_.shape());
        }

        input_.backward_propagate(grad_input);
    }
}

// MeanBackwardNode
MeanBackwardNode::MeanBackwardNode(const mt::Tensor& input, std::optional<size_t> dim)
    : input_(input) {
    if (dim.has_value()) {
        dim_ = *dim;
        is_all_dim_reduction_ = false;
    } else {
        is_all_dim_reduction_ = true;
    }
}

std::string MeanBackwardNode::name() const { return "MeanBackward"; }

void MeanBackwardNode::backward(const Tensor& grad_output) {
    if (input_.requires_grad()) {
        Tensor grad_input(input_.shape(), false);

        if (is_all_dim_reduction_) {
            const float scale = 1.0f / static_cast<float>(input_.numel());

            const float grad_value = grad_output.item() * scale;

            IndexIterator iter(input_.shape());

            while (!iter.done()) {
                grad_input.at(iter.index()) = grad_value;
                iter.next();
            }
        } else {
            const float scale = 1.0f / static_cast<float>(input_.shape()[dim_]);

            Tensor expanded_grad = grad_output.unsqueeze(dim_).expand(input_.shape());

            IndexIterator iter(input_.shape());

            while (!iter.done()) {
                const auto idx = iter.index();
                grad_input.at(idx) = expanded_grad.at(idx) * scale;
                iter.next();
            }
        }

        input_.backward_propagate(grad_input);
    }
}

// ReLuBackwardNode
ReluBackwardNode::ReluBackwardNode(const Tensor& input) : input_(input) {};

std::string ReluBackwardNode::name() const { return "ReLUBackward"; }

void ReluBackwardNode::backward(const Tensor& grad_output) {
    if (input_.requires_grad()) {
        Tensor grad_input(input_.shape(), false);

        IndexIterator iter(input_.shape());
        while (!iter.done()) {
            std::vector<size_t> index = iter.index();
            grad_input.at(index) = input_.at(index) > 0.0f ? grad_output.at(index) : 0.0f;

            iter.next();
        }

        input_.backward_propagate(grad_input);
    }
}

// ExpBackwardNode
ExpBackwardNode::ExpBackwardNode(const Tensor& input) : input_(input) {}

std::string ExpBackwardNode::name() const { return "ExpBackward"; }

void ExpBackwardNode::backward(const Tensor& grad_output) {
    if (input_.requires_grad()) {
        Tensor grad_input = grad_output * input_.exp();
        input_.backward_propagate(grad_input);
    }
}

// LogBackwardNode
LogBackwardNode::LogBackwardNode(const Tensor& input) : input_(input) {}

std::string LogBackwardNode::name() const { return "LogBackward"; }

void LogBackwardNode::backward(const Tensor& grad_output) {
    if (input_.requires_grad()) {
        Tensor grad_input = grad_output / input_;
        input_.backward_propagate(grad_input);
    }
}

// CrossEntropyBackwardNode
CrossEntropyBackwardNode::CrossEntropyBackwardNode(const Tensor& logits, const Tensor& targets)
    : logits_(logits), targets_(targets) {}

std::string CrossEntropyBackwardNode::name() const { return "CrossEntropyBackward"; }

void CrossEntropyBackwardNode::backward(const Tensor& grad_output) {
    if (logits_.requires_grad()) {
        const auto& shape = logits_.shape();
        const size_t batch_size = shape[0];
        const size_t num_classes = shape[1];

        Tensor grad_logits(shape);

        for (size_t i = 0; i < batch_size; ++i) {
            float max_logit = logits_.at({i, 0});

            for (size_t j = 1; j < num_classes; ++j) {
                max_logit = std::max(max_logit, logits_.at({i, j}));
            }

            float exp_sum = 0.0f;

            for (size_t j = 0; j < num_classes; ++j) {
                exp_sum += std::exp(logits_.at({i, j}) - max_logit);
            }

            const size_t target = static_cast<size_t>(targets_.at({i}));

            for (size_t j = 0; j < num_classes; ++j) {
                float prob = std::exp(logits_.at({i, j}) - max_logit) / exp_sum;

                if (j == target) {
                    prob -= 1.0f;
                }

                grad_logits.at({i, j}) = prob * grad_output.item() / batch_size;
            }
        }
        logits_.backward_propagate(grad_logits);
    }
}

// ReshapeBackwardNode
ReshapeBackwardNode::ReshapeBackwardNode(const Tensor& input)
    : input_(input), input_shape_(input.shape()) {}

std::string ReshapeBackwardNode::name() const { return "ReshapeBackward"; }

void ReshapeBackwardNode::backward(const Tensor& grad_output) {
    if (input_.requires_grad()) {
        Tensor grad_input = grad_output.reshape(input_shape_);
        input_.backward_propagate(grad_input);
    }
}

// PermuteBackwardNode
PermuteBackwardNode::PermuteBackwardNode(const Tensor& input, const std::vector<size_t>& dims)
    : input_(input), inverse_dims_(dims.size()) {
    for (size_t i = 0; i < dims.size(); ++i) {
        inverse_dims_[dims[i]] = i;
    }
}

std::string PermuteBackwardNode::name() const { return "PermuteBackward"; }

void PermuteBackwardNode::backward(const Tensor& grad_output) {
    if (input_.requires_grad()) {
        Tensor grad_input = grad_output.permute(inverse_dims_);
        input_.backward_propagate(grad_input);
    }
}

// ExpandBackwardNode
ExpandBackwardNode::ExpandBackwardNode(const Tensor& input) : input_(input) {}

std::string ExpandBackwardNode::name() const { return "ExpandBackward"; }

void ExpandBackwardNode::backward(const Tensor& grad_output) {
    if (input_.requires_grad()) {
        Tensor grad_input = reduce_to_shape(grad_output, input_.shape());
        input_.backward_propagate(grad_input);
    }
}

// SqueezeBackwardNode
SqueezeBackwardNode::SqueezeBackwardNode(const Tensor& input) : input_(input) {}

std::string SqueezeBackwardNode::name() const { return "SqueezeBackward"; }

void SqueezeBackwardNode::backward(const Tensor& grad_output) {
    if (input_.requires_grad()) {
        Tensor grad_input = grad_output.reshape(input_.shape());
        input_.backward_propagate(grad_input);
    }
}

// UnsqueezeBackwardNode
UnsqueezeBackwardNode::UnsqueezeBackwardNode(const Tensor& input, size_t dim)
    : input_(input), dim_(dim) {}

std::string UnsqueezeBackwardNode::name() const { return "UnsqueezeBackward"; }

void UnsqueezeBackwardNode::backward(const Tensor& grad_output) {
    if (input_.requires_grad()) {
        Tensor grad_input = grad_output.squeeze(dim_);
        input_.backward_propagate(grad_input);
    }
}
}  // namespace mt
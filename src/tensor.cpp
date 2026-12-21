#include "mini_torch/tensor.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>

#include "mini_torch/autograd.h"
#include "mini_torch/autograd_nodes.h"
#include "mini_torch/tensor_iterator.h"
#include "mini_torch/utils.h"

namespace mt {
// Private Methods
Tensor Tensor::reduce_sum_forward(const Tensor& input, std::optional<size_t> dim,
                                  bool requires_grad) const {
    if (dim.has_value() && *dim >= input.ndim()) {
        throw std::out_of_range("Dimension index out of range");
    }

    std::vector<size_t> out_shape =
        dim.has_value() ? remove_dims(input.shape(), {*dim}) : std::vector<size_t>{1};

    Tensor out(out_shape, requires_grad);

    if (!dim.has_value()) {
        IndexIterator iter(input.shape());

        while (!iter.done()) {
            out.storage_at(0) += input.at(iter.index());
            iter.next();
        }

        return out;
    }

    const size_t reduce_dim = *dim;
    IndexIterator iter(out_shape);

    while (!iter.done()) {
        const auto out_idx = iter.index();
        float sum = 0.0f;

        for (size_t i = 0; i < input.shape()[reduce_dim]; ++i) {
            auto input_idx = insert_dim(out_idx, reduce_dim, i);
            sum += input.at(input_idx);
        }

        out.at(out_idx) = sum;
        iter.next();
    }

    return out;
}

// Constructor
Tensor::Tensor() : impl_(std::make_shared<TensorImpl>()) {}

Tensor::Tensor(const std::vector<size_t>& shape, bool requires_grad)
    : impl_(std::make_shared<TensorImpl>(shape, requires_grad)) {
    if (shape.empty()) {
        throw std::invalid_argument("Tensor's shape can not be empty");
    }
}

Tensor::Tensor(std::shared_ptr<TensorImpl> impl) : impl_(std::move(impl)) {}

// Metadata
size_t Tensor::numel() const { return impl_->numel(); }

size_t Tensor::ndim() const { return impl_->ndim(); }

const std::vector<size_t>& Tensor::stride() const { return impl_->stride(); }

const std::vector<size_t>& Tensor::shape() const { return impl_->shape(); }

size_t Tensor::storage_offset() const { return impl_->storage_offset(); }

float Tensor::item() const {
    if (numel() != 1) {
        throw std::runtime_error("item() only works on tensors with one element");
    }

    return this->storage_at(0);
}

// Gradient and Autograd
bool Tensor::requires_grad() const { return impl_->requires_grad(); }

bool Tensor::is_leaf() const { return impl_->is_leaf(); }

std::shared_ptr<mt::Node> Tensor::grad_fn() const { return impl_->grad_fn(); }

bool Tensor::has_grad() const { return impl_->has_grad(); }

Tensor Tensor::grad() const {
    if (!impl_->has_grad()) {
        throw std::runtime_error("Tensor has no gradient");
    }

    return Tensor(impl_->grad());
}

void Tensor::accumulate_grad(const Tensor& incoming) {
    if (shape() != incoming.shape()) {
        throw std::runtime_error("Gradient must have same shape as tensor");
    }

    if (!has_grad()) {
        auto grad = std::make_shared<TensorImpl>(incoming.shape(), false);
        impl_->set_grad(grad);
    }

    IndexIterator iter(shape());

    while (!iter.done()) {
        std::vector<size_t> idx = iter.index();

        grad().at(idx) += incoming.at(idx);

        iter.next();
    }
}

void Tensor::backward() {
    if (numel() != 1) {
        throw std::runtime_error("backward() requires a tensor with one element");
    }

    if (!requires_grad()) {
        throw std::runtime_error("backward() called on a tensor that does not require gradients");
    }

    Tensor grad_output({1});
    grad_output.storage_at(0) = 1.0f;

    backward_propagate(grad_output);
}

void Tensor::backward_propagate(const Tensor& grad_output) {
    NoGradGuard guard;

    if (!requires_grad()) {
        return;
    }

    if (shape() != grad_output.shape()) {
        throw std::runtime_error("Gradient shape must match tensor shape");
    }

    auto node = grad_fn();

    if (node != nullptr) {
        node->backward(grad_output);
    } else {
        accumulate_grad(grad_output);
    }
}

void Tensor::zero_grad() { impl_->set_grad(nullptr); }

// Indexing
const float& Tensor::storage_at(size_t idx) const {
    if (idx >= impl_->numel()) {
        throw std::out_of_range("Tensor index out of range");
    }
    return impl_->storage()->data_[idx];
}

const float& Tensor::at(const std::vector<size_t>& indices) const {
    validate_indices(indices, shape());
    size_t index = get_storage_index(indices, stride(), storage_offset());
    return impl_->storage()->data_[index];
}

float& Tensor::storage_at(size_t idx) {
    if (idx >= numel()) {
        throw std::out_of_range("Tensor index out of range");
    }
    return impl_->storage()->data_[idx];
}

float& Tensor::at(const std::vector<size_t>& indices) {
    validate_indices(indices, shape());
    size_t index = get_storage_index(indices, stride(), storage_offset());
    return impl_->storage()->data_[index];
}

// Print
void Tensor::print() const {
    std::cout << "Tensor(\n";
    std::cout << "    shape=[";
    print_vector(shape());
    std::cout << "],\n";
    std::cout << "    data=[";
    print_vector(impl_->storage()->data_);
    std::cout << "]\n";
    std::cout << ")";
}

// View
bool Tensor::is_contiguous() const { return impl_->is_contiguous(); }

Tensor Tensor::reshape(const std::vector<size_t>& new_shape) const {
    if (!is_contiguous()) {
        throw std::runtime_error("Tensor is not contiguous");
    }

    if (TensorImpl::numel(new_shape) != numel()) {
        throw std::invalid_argument("Cannot reshape tensor: number of elements mismatch");
    }

    bool requires_grad = is_grad_enabled() && this->requires_grad();
    std::vector<size_t> new_stride = TensorImpl::compute_stride(new_shape);

    auto new_impl = std::make_shared<TensorImpl>(impl_->storage(), new_shape, new_stride,
                                                 impl_->storage_offset(), requires_grad);

    Tensor out(new_impl);

    if (requires_grad) {
        out.impl_->set_grad_fn(std::make_shared<ReshapeBackwardNode>(*this));
    }

    return out;
}

Tensor Tensor::flatten() const { return reshape({numel()}); }

Tensor Tensor::permute(const std::vector<size_t>& dims) const {
    if (dims.size() != ndim()) {
        throw std::invalid_argument("Number of dimensions is mismatch");
    }

    if (has_duplicates(dims)) {
        throw std::invalid_argument("Duplicate dimension index");
    }

    bool all_dim_valid =
        std::all_of(dims.begin(), dims.end(), [this](size_t dim) { return dim < ndim(); });

    if (!all_dim_valid) {
        throw std::out_of_range("Dimension index out of range");
    }

    bool requires_grad = is_grad_enabled() && this->requires_grad();
    std::vector<size_t> new_shape(ndim());
    std::vector<size_t> new_stride(ndim());
    for (size_t i = 0; i < ndim(); ++i) {
        new_shape[i] = shape()[dims[i]];
        new_stride[i] = stride()[dims[i]];
    }
    auto new_impl = std::make_shared<TensorImpl>(impl_->storage(), new_shape, new_stride,
                                                 impl_->storage_offset(), requires_grad);

    Tensor out(new_impl);

    if (requires_grad) {
        out.impl_->set_grad_fn(std::make_shared<PermuteBackwardNode>(*this, dims));
    }

    return out;
}

Tensor Tensor::transpose(size_t dim0, size_t dim1) const {
    if (dim0 >= ndim() || dim1 >= ndim()) {
        throw std::out_of_range("Dimension index out of range");
    }
    std::vector<size_t> dims = generate_dims(ndim());
    std::swap(dims[dim0], dims[dim1]);
    return permute(dims);
}

Tensor Tensor::squeeze() const {
    bool requires_grad = is_grad_enabled() && this->requires_grad();
    std::vector<size_t> singleton_dims = find_singleton_dims(shape());
    std::vector<size_t> new_shape = remove_dims(shape(), singleton_dims);
    std::vector<size_t> new_stride = remove_dims(stride(), singleton_dims);

    auto new_impl = std::make_shared<TensorImpl>(impl_->storage(), new_shape, new_stride,
                                                 impl_->storage_offset(), requires_grad);

    Tensor out(new_impl);

    if (requires_grad) {
        out.impl_->set_grad_fn(std::make_shared<SqueezeBackwardNode>(*this));
    }

    return out;
}

Tensor Tensor::squeeze(size_t dim) const {
    if (dim >= ndim()) {
        throw std::out_of_range("Dimension index out of range");
    }
    if (shape()[dim] != 1) {
        return *this;
    }

    bool requires_grad = is_grad_enabled() && this->requires_grad();
    std::vector<size_t> new_shape = remove_dims(shape(), {dim});
    std::vector<size_t> new_stride = remove_dims(stride(), {dim});
    auto new_impl = std::make_shared<TensorImpl>(impl_->storage(), new_shape, new_stride,
                                                 impl_->storage_offset(), requires_grad);

    Tensor out(new_impl);

    if (requires_grad) {
        out.impl_->set_grad_fn(std::make_shared<SqueezeBackwardNode>(*this));
    }

    return out;
}

Tensor Tensor::unsqueeze(size_t dim) const {
    if (dim > ndim()) {
        throw std::out_of_range("Dimension index out of range");
    }

    bool requires_grad = is_grad_enabled() && this->requires_grad();

    std::vector<size_t> new_shape = insert_dim(shape(), dim, 1);

    size_t stride_to_add = (dim == ndim()) ? 1 : shape()[dim] * stride()[dim];

    std::vector<size_t> new_stride = insert_dim(stride(), dim, stride_to_add);

    auto new_impl = std::make_shared<TensorImpl>(impl_->storage(), new_shape, new_stride,
                                                 impl_->storage_offset(), requires_grad);

    Tensor out(new_impl);

    if (requires_grad) {
        out.impl_->set_grad_fn(std::make_shared<UnsqueezeBackwardNode>(*this, dim));
    }

    return out;
}

Tensor Tensor::expand(const std::vector<size_t>& target_shape) const {
    size_t out_ndim = target_shape.size();
    if (out_ndim != ndim()) {
        throw std::invalid_argument("Number of output dimension must equal to the original");
    }

    std::vector<size_t> target_stride(out_ndim);

    for (size_t i = 0; i < out_ndim; ++i) {
        if (shape()[i] == target_shape[i]) {
            // keep original stride
            target_stride[i] = stride()[i];
        } else if (shape()[i] == 1) {
            // singleton dim that need expansion -> stride = 0
            target_stride[i] = 0;
        } else {
            throw std::invalid_argument("Cannot expand original tensor to target shape");
        }
    }

    bool requires_grad = is_grad_enabled() && this->requires_grad();
    auto new_impl = std::make_shared<TensorImpl>(impl_->storage(), target_shape, target_stride,
                                                 impl_->storage_offset(), requires_grad);

    Tensor out(new_impl);

    if (requires_grad) {
        out.impl_->set_grad_fn(std::make_shared<ExpandBackwardNode>(*this));
    }

    return out;
}

// Operators
Tensor Tensor::operator+(const Tensor& tensor) const {
    std::vector<size_t> out_shape = broadcast_shape(this->shape(), tensor.shape());
    bool requires_grad = is_grad_enabled() && (this->requires_grad() || tensor.requires_grad());

    Tensor out(out_shape, requires_grad);

    TensorIterator iter(out, std::vector<const Tensor*>({this, &tensor}));

    while (!iter.done()) {
        std::vector<size_t> offsets = iter.current_offsets();

        out.storage_at(offsets[0]) = this->storage_at(offsets[1]) + tensor.storage_at(offsets[2]);

        iter.next();
    }

    if (requires_grad) {
        out.impl_->set_grad_fn(std::make_shared<AddBackwardNode>(*this, tensor));
    }

    return out;
}

Tensor Tensor::operator-(const Tensor& tensor) const {
    std::vector<size_t> out_shape = broadcast_shape(this->shape(), tensor.shape());
    bool requires_grad = is_grad_enabled() && (this->requires_grad() || tensor.requires_grad());

    Tensor out(out_shape, requires_grad);

    TensorIterator iter(out, std::vector<const Tensor*>({this, &tensor}));

    while (!iter.done()) {
        std::vector<size_t> offsets = iter.current_offsets();

        out.storage_at(offsets[0]) = this->storage_at(offsets[1]) - tensor.storage_at(offsets[2]);

        iter.next();
    }

    if (requires_grad) {
        out.impl_->set_grad_fn(std::make_shared<SubBackwardNode>(*this, tensor));
    }

    return out;
}

Tensor Tensor::operator*(const Tensor& tensor) const {
    std::vector<size_t> out_shape = broadcast_shape(this->shape(), tensor.shape());
    bool requires_grad = is_grad_enabled() && (this->requires_grad() || tensor.requires_grad());

    Tensor out(out_shape, requires_grad);

    TensorIterator iter(out, std::vector<const Tensor*>({this, &tensor}));

    while (!iter.done()) {
        std::vector<size_t> offsets = iter.current_offsets();

        out.storage_at(offsets[0]) = this->storage_at(offsets[1]) * tensor.storage_at(offsets[2]);

        iter.next();
    }

    if (requires_grad) {
        out.impl_->set_grad_fn(std::make_shared<MulBackwardNode>(*this, tensor));
    }

    return out;
}

Tensor Tensor::operator/(const Tensor& tensor) const {
    std::vector<size_t> out_shape = broadcast_shape(this->shape(), tensor.shape());
    bool requires_grad = is_grad_enabled() && (this->requires_grad() || tensor.requires_grad());

    Tensor out(out_shape, requires_grad);

    TensorIterator iter(out, std::vector<const Tensor*>({this, &tensor}));

    while (!iter.done()) {
        std::vector<size_t> offsets = iter.current_offsets();

        if (tensor.storage_at(offsets[2]) == 0.0f) {
            throw std::runtime_error("Cannot divide by 0");
        }

        out.storage_at(offsets[0]) = this->storage_at(offsets[1]) / tensor.storage_at(offsets[2]);

        iter.next();
    }

    if (requires_grad) {
        out.impl_->set_grad_fn(std::make_shared<DivBackwardNode>(*this, tensor));
    }

    return out;
}

Tensor Tensor::sum() const {
    const bool requires_grad = is_grad_enabled() && this->requires_grad();

    Tensor out = reduce_sum_forward(*this, std::nullopt, requires_grad);

    if (requires_grad) {
        out.impl_->set_grad_fn(std::make_shared<SumBackwardNode>(*this, std::nullopt));
    }

    return out;
}

Tensor Tensor::sum(size_t dim) const {
    const bool requires_grad = is_grad_enabled() && this->requires_grad();

    Tensor out = reduce_sum_forward(*this, dim, requires_grad);

    if (requires_grad) {
        out.impl_->set_grad_fn(std::make_shared<SumBackwardNode>(*this, dim));
    }

    return out;
}

Tensor Tensor::mean() const {
    const bool requires_grad = is_grad_enabled() && this->requires_grad();

    Tensor out = reduce_sum_forward(*this, std::nullopt, requires_grad);

    out.storage_at(0) /= static_cast<float>(numel());

    if (requires_grad) {
        out.impl_->set_grad_fn(std::make_shared<MeanBackwardNode>(*this, std::nullopt));
    }

    return out;
}

Tensor Tensor::mean(size_t dim) const {
    const bool requires_grad = is_grad_enabled() && this->requires_grad();

    Tensor out = reduce_sum_forward(*this, dim, requires_grad);

    const float scale = 1.0f / static_cast<float>(shape()[dim]);

    IndexIterator iter(out.shape());

    while (!iter.done()) {
        out.at(iter.index()) *= scale;
        iter.next();
    }

    if (requires_grad) {
        out.impl_->set_grad_fn(std::make_shared<MeanBackwardNode>(*this, dim));
    }

    return out;
}

Tensor Tensor::argmax(size_t dim) const {
    if (dim >= ndim()) {
        throw std::out_of_range("Dimension index out of range");
    }

    std::vector<size_t> out_shape = remove_dims(shape(), {dim});
    Tensor out(out_shape);

    IndexIterator iter(out_shape);

    while (!iter.done()) {
        std::vector<size_t> out_idx = iter.index();
        size_t max_dim_idx = 0;
        float max_dim_value = this->at(insert_dim(out_idx, dim, 0));

        for (size_t i = 1; i < shape()[dim]; i++) {
            std::vector<size_t> input_idx = insert_dim(out_idx, dim, i);
            float curr_dim_value = this->at(input_idx);
            if (curr_dim_value > max_dim_value) {
                max_dim_idx = i;
                max_dim_value = curr_dim_value;
            };
        }

        out.at(out_idx) = max_dim_idx;

        iter.next();
    }

    return out;
}

Tensor Tensor::max(size_t dim) const {
    if (dim >= ndim()) {
        throw std::out_of_range("Dimension index out of range");
    }

    std::vector<size_t> out_shape = remove_dims(shape(), {dim});
    Tensor out(out_shape);

    IndexIterator iter(out_shape);

    while (!iter.done()) {
        std::vector<size_t> out_idx = iter.index();
        float max_dim_value = this->at(insert_dim(out_idx, dim, 0));

        for (size_t i = 1; i < shape()[dim]; i++) {
            std::vector<size_t> input_idx = insert_dim(out_idx, dim, i);
            float curr_dim_value = this->at(input_idx);
            if (curr_dim_value > max_dim_value) {
                max_dim_value = curr_dim_value;
            };
        }

        out.at(out_idx) = max_dim_value;

        iter.next();
    }

    return out;
}

Tensor Tensor::matmul(const Tensor& tensor) const {
    // Naive matmul for 2D-tensor
    if (this->ndim() != 2 || tensor.ndim() != 2) {
        throw std::invalid_argument(
            "Input tensor's shape is invalid, expect both tensors to have ndim = 2");
    }

    if (this->shape()[1] != tensor.shape()[0]) {
        throw std::invalid_argument("Input tensor's shape is invalid, expect: (M, P) and (P, N)");
    }

    std::vector<size_t> out_shape = {this->shape()[0], tensor.shape()[1]};
    bool requires_grad = is_grad_enabled() && (this->requires_grad() || tensor.requires_grad());
    Tensor out(out_shape, requires_grad);

    IndexIterator iter(out_shape);

    while (!iter.done()) {
        std::vector<size_t> out_idx = iter.index();
        size_t m = out_idx[0];
        size_t n = out_idx[1];
        float sum_prod = 0;

        for (size_t i = 0; i < this->shape()[1]; ++i) {
            sum_prod += this->at({m, i}) * tensor.at({i, n});
        }

        out.at(out_idx) = sum_prod;

        iter.next();
    }

    if (requires_grad) {
        out.impl_->set_grad_fn(std::make_shared<MatmulBackwardNode>(*this, tensor));
    }

    return out;
}

Tensor Tensor::relu() const {
    std::vector<size_t> out_shape = shape();
    const bool requires_grad = is_grad_enabled() && this->requires_grad();
    Tensor out(out_shape, requires_grad);

    IndexIterator iter(out_shape);

    while (!iter.done()) {
        std::vector<size_t> idx = iter.index();

        out.at(idx) = std::max(this->at(idx), 0.0f);

        iter.next();
    }

    if (requires_grad) {
        out.impl_->set_grad_fn(std::make_shared<ReluBackwardNode>(*this));
    }

    return out;
}

Tensor Tensor::exp() const {
    std::vector<size_t> out_shape = shape();
    const bool requires_grad = is_grad_enabled() && this->requires_grad();
    Tensor out(out_shape, requires_grad);

    IndexIterator iter(out_shape);

    while (!iter.done()) {
        std::vector<size_t> idx = iter.index();

        out.at(idx) = std::exp(this->at(idx));

        iter.next();
    }

    if (requires_grad) {
        out.impl_->set_grad_fn(std::make_shared<ExpBackwardNode>(*this));
    }

    return out;
}

Tensor Tensor::log() const {
    std::vector<size_t> out_shape = shape();
    const bool requires_grad = is_grad_enabled() && this->requires_grad();
    Tensor out(out_shape, requires_grad);

    IndexIterator iter(out_shape);

    while (!iter.done()) {
        std::vector<size_t> idx = iter.index();

        out.at(idx) = std::log(this->at(idx));

        iter.next();
    }

    if (requires_grad) {
        out.impl_->set_grad_fn(std::make_shared<LogBackwardNode>(*this));
    }

    return out;
}

Tensor Tensor::operator+(float scalar) const {
    std::vector<size_t> out_shape = shape();
    Tensor out(out_shape);

    IndexIterator iter(out_shape);

    while (!iter.done()) {
        std::vector<size_t> idx = iter.index();

        out.at(idx) = this->at(idx) + scalar;

        iter.next();
    }

    return out;
}

Tensor Tensor::operator-(float scalar) const {
    std::vector<size_t> out_shape = shape();
    Tensor out(out_shape);

    IndexIterator iter(out_shape);

    while (!iter.done()) {
        std::vector<size_t> idx = iter.index();

        out.at(idx) = this->at(idx) - scalar;

        iter.next();
    }

    return out;
}

Tensor Tensor::operator*(float scalar) const {
    std::vector<size_t> out_shape = shape();
    Tensor out(out_shape);

    IndexIterator iter(out_shape);

    while (!iter.done()) {
        std::vector<size_t> idx = iter.index();

        out.at(idx) = this->at(idx) * scalar;

        iter.next();
    }

    return out;
}

Tensor Tensor::operator/(float scalar) const {
    if (scalar == 0.0f) {
        throw std::runtime_error("Cannot divide by 0");
    }

    std::vector<size_t> out_shape = shape();
    Tensor out(out_shape);

    IndexIterator iter(out_shape);

    while (!iter.done()) {
        std::vector<size_t> idx = iter.index();

        out.at(idx) = this->at(idx) / scalar;

        iter.next();
    }

    return out;
}

Tensor operator+(float scalar, const Tensor& tensor) {
    std::vector<size_t> out_shape = tensor.shape();
    Tensor out(out_shape);

    IndexIterator iter(out_shape);

    while (!iter.done()) {
        std::vector<size_t> idx = iter.index();

        out.at(idx) = scalar + tensor.at(idx);

        iter.next();
    }

    return out;
}

Tensor operator-(float scalar, const Tensor& tensor) {
    std::vector<size_t> out_shape = tensor.shape();
    Tensor out(out_shape);

    IndexIterator iter(out_shape);

    while (!iter.done()) {
        std::vector<size_t> idx = iter.index();

        out.at(idx) = scalar - tensor.at(idx);

        iter.next();
    }

    return out;
}

Tensor operator*(float scalar, const Tensor& tensor) {
    std::vector<size_t> out_shape = tensor.shape();
    Tensor out(out_shape);

    IndexIterator iter(out_shape);

    while (!iter.done()) {
        std::vector<size_t> idx = iter.index();

        out.at(idx) = scalar * tensor.at(idx);

        iter.next();
    }

    return out;
}

Tensor operator/(float scalar, const Tensor& tensor) {
    std::vector<size_t> out_shape = tensor.shape();
    Tensor out(out_shape);

    IndexIterator iter(out_shape);

    while (!iter.done()) {
        std::vector<size_t> idx = iter.index();

        if (tensor.at(idx) == 0.0f) {
            throw std::runtime_error("Cannot divide by 0");
        }

        out.at(idx) = scalar / tensor.at(idx);

        iter.next();
    }

    return out;
}

}  // namespace mt
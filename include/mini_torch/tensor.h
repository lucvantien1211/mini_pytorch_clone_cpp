#pragma once

#include <memory>
#include <optional>
#include <vector>

#include "mini_torch/tensor_impl.h"

namespace mt {
class Tensor {
   private:
    std::shared_ptr<TensorImpl> impl_;
    Tensor reduce_sum_forward(const Tensor& input, std::optional<size_t> dim,
                              bool requires_grad) const;

   public:
    // Constructors
    Tensor();
    Tensor(const std::vector<size_t>& shape, bool requires_grad = false);
    explicit Tensor(std::shared_ptr<TensorImpl> impl);

    // Methods
    // Metadata
    size_t numel() const;
    size_t ndim() const;
    const std::vector<size_t>& stride() const;
    const std::vector<size_t>& shape() const;
    size_t storage_offset() const;
    float item() const;

    // Gradient and Autograd
    bool requires_grad() const;
    bool is_leaf() const;
    std::shared_ptr<mt::Node> grad_fn() const;
    bool has_grad() const;
    Tensor grad() const;
    void accumulate_grad(const Tensor& incoming);
    void zero_grad();
    void backward();
    void backward_propagate(const Tensor& grad_output);

    // Indexing
    const float& storage_at(size_t idx) const;
    const float& at(const std::vector<size_t>& indices) const;
    float& storage_at(size_t idx);
    float& at(const std::vector<size_t>& indices);

    // Printing
    void print() const;

    // View
    bool is_contiguous() const;
    Tensor contiguous() const;
    Tensor reshape(const std::vector<size_t>& shape) const;
    Tensor flatten() const;
    Tensor permute(const std::vector<size_t>& dims) const;
    Tensor transpose(size_t dim0, size_t dim1) const;
    Tensor squeeze() const;
    Tensor squeeze(size_t dim) const;
    Tensor unsqueeze(size_t dim) const;
    Tensor expand(const std::vector<size_t>& target_shape) const;

    // Binary Operators
    // Element-wise tensor operators
    Tensor operator+(const Tensor& tensor) const;
    Tensor operator-(const Tensor& tensor) const;
    Tensor operator*(const Tensor& tensor) const;
    Tensor operator/(const Tensor& tensor) const;

    // Tensor - scalar operators for: tensor + - * / scalar
    Tensor operator+(float scalar) const;
    Tensor operator-(float scalar) const;
    Tensor operator*(float scalar) const;
    Tensor operator/(float scalar) const;

    // Reduction
    Tensor sum() const;
    Tensor sum(size_t dim) const;
    Tensor mean() const;
    Tensor mean(size_t dim) const;
    Tensor argmax(size_t dim) const;
    Tensor max(size_t dim) const;

    // Matmul
    Tensor matmul(const Tensor& tensor) const;

    // Unary Operators
    Tensor relu() const;
    Tensor exp() const;
    Tensor log() const;

    // Friend functions
    friend Tensor cross_entropy(const Tensor& logits, const Tensor& targets);
};

// Tensor - scalar operators for: scalar + - * / tensor
Tensor operator+(float scalar, const Tensor& tensor);
Tensor operator-(float scalar, const Tensor& tensor);
Tensor operator*(float scalar, const Tensor& tensor);
Tensor operator/(float scalar, const Tensor& tensor);

}  // namespace mt
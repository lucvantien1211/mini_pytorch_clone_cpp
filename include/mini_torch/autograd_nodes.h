#pragma once
#include <optional>
#include <vector>

#include "mini_torch/autograd.h"
#include "mini_torch/tensor.h"

namespace mt {
Tensor reduce_to_shape(const Tensor& grad, const std::vector<size_t>& target_shape);

class AddBackwardNode : public mt::Node {
   private:
    mt::Tensor lhs_;
    mt::Tensor rhs_;

   public:
    AddBackwardNode(const mt::Tensor& lhs, const mt::Tensor& rhs);

    std::string name() const override;

    void backward(const Tensor& grad_output) override;
};

class SubBackwardNode : public mt::Node {
   private:
    mt::Tensor lhs_;
    mt::Tensor rhs_;

   public:
    SubBackwardNode(const mt::Tensor& lhs, const mt::Tensor& rhs);

    std::string name() const override;

    void backward(const Tensor& grad_output) override;
};

class MulBackwardNode : public mt::Node {
   private:
    mt::Tensor lhs_;
    mt::Tensor rhs_;

   public:
    MulBackwardNode(const mt::Tensor& lhs, const mt::Tensor& rhs);

    std::string name() const override;

    void backward(const Tensor& grad_output) override;
};

class DivBackwardNode : public mt::Node {
   private:
    mt::Tensor lhs_;
    mt::Tensor rhs_;

   public:
    DivBackwardNode(const mt::Tensor& lhs, const mt::Tensor& rhs);

    std::string name() const override;

    void backward(const Tensor& grad_output) override;
};

class MatmulBackwardNode : public mt::Node {
   private:
    mt::Tensor lhs_;
    mt::Tensor rhs_;

   public:
    MatmulBackwardNode(const mt::Tensor& lhs, const mt::Tensor& rhs);

    std::string name() const override;

    void backward(const Tensor& grad_output) override;
};

class SumBackwardNode : public mt::Node {
   private:
    mt::Tensor input_;
    size_t dim_;
    bool is_all_dim_reduction_;

   public:
    SumBackwardNode(const mt::Tensor& input, std::optional<size_t> dim);

    std::string name() const override;

    void backward(const Tensor& grad_output) override;
};

class MeanBackwardNode : public mt::Node {
   private:
    mt::Tensor input_;
    size_t dim_;
    bool is_all_dim_reduction_;

   public:
    MeanBackwardNode(const mt::Tensor& input, std::optional<size_t> dim);

    std::string name() const override;

    void backward(const Tensor& grad_output) override;
};

class ReluBackwardNode : public Node {
   private:
    Tensor input_;

   public:
    explicit ReluBackwardNode(const Tensor& input);

    std::string name() const override;

    void backward(const Tensor& grad_output) override;
};

class ExpBackwardNode : public Node {
   private:
    Tensor input_;

   public:
    explicit ExpBackwardNode(const Tensor& input);

    std::string name() const override;

    void backward(const Tensor& grad_output) override;
};

class LogBackwardNode : public Node {
   private:
    Tensor input_;

   public:
    explicit LogBackwardNode(const Tensor& input);

    std::string name() const override;

    void backward(const Tensor& grad_output) override;
};

class CrossEntropyBackwardNode : public Node {
   private:
    Tensor logits_;
    Tensor targets_;

   public:
    CrossEntropyBackwardNode(const Tensor& logits, const Tensor& targets);

    std::string name() const override;

    void backward(const Tensor& grad_output) override;
};

class ReshapeBackwardNode : public Node {
   private:
    Tensor input_;
    std::vector<size_t> input_shape_;

   public:
    explicit ReshapeBackwardNode(const Tensor& input);

    std::string name() const override;

    void backward(const Tensor& grad_output) override;
};

class PermuteBackwardNode : public Node {
   private:
    Tensor input_;
    std::vector<size_t> inverse_dims_;

   public:
    PermuteBackwardNode(const Tensor& input, const std::vector<size_t>& dims);

    std::string name() const override;

    void backward(const Tensor& grad_output) override;
};

class ExpandBackwardNode : public Node {
   private:
    Tensor input_;

   public:
    ExpandBackwardNode(const Tensor& input);

    std::string name() const override;

    void backward(const Tensor& grad_output) override;
};

class SqueezeBackwardNode : public Node {
   private:
    Tensor input_;

   public:
    SqueezeBackwardNode(const Tensor& input);

    std::string name() const override;

    void backward(const Tensor& grad_output) override;
};

class UnsqueezeBackwardNode : public Node {
   private:
    Tensor input_;
    size_t dim_;

   public:
    UnsqueezeBackwardNode(const Tensor& input, size_t dim);

    std::string name() const override;

    void backward(const Tensor& grad_output) override;
};

}  // namespace mt
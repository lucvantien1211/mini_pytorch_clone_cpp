#pragma once

#include <vector>

#include "mini_torch/nn.h"
#include "mini_torch/tensor.h"

namespace mt {
class Optimizer {
   protected:
    std::vector<nn::Parameter*> params_;

   public:
    explicit Optimizer(std::vector<nn::Parameter*> params);

    virtual ~Optimizer() = default;

    virtual void zero_grad();
    virtual void step() = 0;
};

class SGD : public Optimizer {
   private:
    float lr_;

   public:
    SGD(std::vector<nn::Parameter*> params, float lr);

    void step() override;

    float lr() const;
};
}  // namespace mt

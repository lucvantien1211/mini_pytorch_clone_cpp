cmake_minimum_required(VERSION 3.16)

project(mini_torch LANGUAGES CXX)

# =========================================
# C++ Standard
# =========================================
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# =========================================
# Include directories
# =========================================
include_directories(include)

# =========================================
# Library
# =========================================
add_library(mini_torch STATIC
    src/tensor.cpp
    src/tensor_impl.cpp
    src/factory.cpp
    src/tensor_iterator.cpp
    src/nn.cpp
    src/autograd_nodes.cpp
    src/loss.cpp
    src/optim.cpp
)

# =========================================
# Example executable
# =========================================
add_executable(tensor_example
    examples/tensor_example.cpp
)

target_link_libraries(tensor_example
    mini_torch
)

# =========================================
# GoogleTest
# =========================================
enable_testing()

find_package(GTest REQUIRED)

add_executable(test_tensor
    tests/tensor/test_constructor.cpp
    tests/tensor/test_factory.cpp
    tests/tensor/test_indexing.cpp
    tests/tensor/test_view.cpp

    tests/math/test_binary_ops.cpp
    tests/math/test_scalar_ops.cpp
    tests/math/test_reduction.cpp
    tests/math/test_matmul.cpp
    tests/math/test_unary_ops.cpp
    tests/math/test_cross_entropy_loss.cpp

    tests/autograd/test_autograd_core.cpp
    tests/autograd/test_binary_ops_backward.cpp
    tests/autograd/test_matmul_backward.cpp
    tests/autograd/test_reduction_backward.cpp
    tests/autograd/test_unary_ops_backward.cpp
    tests/autograd/test_cross_entropy_loss_backward.cpp
    tests/autograd/test_view_backward.cpp

    tests/nn/test_nn.cpp

    tests/optim/test_sgd.cpp
)

target_link_libraries(test_tensor
    PRIVATE
        mini_torch
        GTest::gtest_main
)

include(GoogleTest)

gtest_discover_tests(test_tensor)
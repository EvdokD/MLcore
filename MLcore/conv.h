#ifndef MLCORE_CONV_H
#define MLCORE_CONV_H
#pragma once
#include <array>
#include <vector>
#include <cstddef>

float filter(std::array<float, 9> window33,
             std::array<float, 9> filterWeights);

std::vector<float> conv3x3(const std::vector<float>& pixels,
                            std::size_t rows, std::size_t cols,
                            const std::array<float, 9>&weights);


std::vector<float> relu(const std::vector<float>& values);

std::vector<float> maxPool2x2(const std::vector<float>& values,
                                std::size_t rows, std::size_t cols);

std::vector<float> extractFeatures(
    const std::vector<float>& pixels,
    std::size_t rows,
    std::size_t cols,
    const std::vector<std::array<float, 9>>& filters);

#endif //MLCORE_CONV_H
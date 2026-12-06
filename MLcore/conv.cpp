#include <array>
#include <vector>
#include"conv.h"
#include <algorithm>

float filter(const std::array<float, 9> window33,
             const std::array<float, 9> filterWeights) {
    float sum = 0;
    for (int i = 0; i < 9; i++) {
        sum += window33[i] * filterWeights[i];
    }
    return sum;
}

std::vector<float> conv3x3(const std::vector<float>& pixels,
                            std::size_t rows, std::size_t cols,
                            const std::array<float, 9>&weights) {

    std::vector<float> result;
    for (int row = 0; row+2 < rows; ++row) {
        for (int col = 0; col+2 < cols; ++col) {
            std::array<float, 9> window33{};
            for (int i = 0; i < 3; i++) {
                for (int j = 0; j < 3; j++) {
                    window33[i*3+j]=pixels[(row+i)*cols+(col+j)];
                }
            }
            result.push_back(filter(window33,weights)) ;
        }
    }
    return result;
}

std::vector<float> relu(const std::vector<float>& values) {
    std::vector<float> result;
    for (std::size_t i = 0; i < 2; i++) {
        for (std::size_t j = 0; j < 2; j++) {
            result.push_back(std::max(0.0f, values[i*2+j]));
        }
    }
    return result;
}

std::vector<float> maxPool2x2(const std::vector<float>& values,
                              std::size_t rows, std::size_t cols) {
    std::vector<float> result;

    for (std::size_t row = 0; row + 1 < rows; row += 2) {
        for (std::size_t col = 0; col + 1 < cols; col += 2) {
            const std::size_t k = row * cols + col;

            const float maximum = std::max({
                values[k],        values[k + 1],
                values[k + cols], values[k + cols + 1]
            });

            result.push_back(maximum);
        }
    }

    return result;
}


std::vector<float> extractFeatures(
    const std::vector<float>& pixels,
    std::size_t rows,
    std::size_t cols,
    const std::vector<std::array<float, 9>>& filters) {
    std::vector<float> features;
    for (const auto& weights : filters) {
        const auto resultConv = conv3x3(pixels, rows, cols, weights);
        const auto resultRELU = relu(resultConv);
        const auto pooled = maxPool2x2(resultRELU, rows-2, cols-2);

        for (float value : pooled) {
            features.push_back(value);
        }
    }
    return features;
}
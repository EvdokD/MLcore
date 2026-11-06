#include <cmath>
#include <iostream>
#include <vector>
#include <chrono>
#include <algorithm>
#include <filesystem>
#include <fstream>
#include <string>
#include "mlcore.h"

int main() {
    auto start = std::chrono::steady_clock::now();

    // Обучающая выборка XOR
    const std::vector<Data> data = {
        {{0, 0}, {1, 0}},
        {{0, 1}, {0, 1}},
        {{1, 0}, {0, 1}},
        {{1, 1}, {1, 0}}
    };

    // Создание и обучение модели
    dTModel model = createModel({2, 7, 2});
    trainModel(model, data, 0.5f,
        10000);
    saveModel(model, "model.txt");
    model = loadModel("model.txt");
    // Результаты
    std::cout << "========================\n";
    std::cout << "        RESULTS\n";
    std::cout << "========================\n";

    for (const Data& sample : data) {
        const auto& inputs = sample.inputs;
        const auto& targets = sample.targets;

        forwardResult fResult = forwardPass(inputs, model);
        const auto& outputs = fResult.activations.back();

        auto it = std::max_element(outputs.begin(), outputs.end());
        size_t prediction = std::distance(outputs.begin(), it);

        it = std::max_element(targets.begin(), targets.end());
        size_t targetClass = std::distance(targets.begin(), it);

        std::cout << "Input:    ["
                  << inputs[0] << ", " << inputs[1] << "]\n";

        std::cout << "Outputs: ";
        for (size_t out = 0; out < outputs.size(); ++out) {
            std::cout << fResult.activations.back()[out] << " ";
        }
        std::cout << "\n";

        std::cout << "Predict:  " << prediction << "\n";
        std::cout << "Target:   " << targetClass << "\n";
        std::cout << "Result:   "
                  << (prediction == targetClass ? "OK" : "ERR") << "\n";
        std::cout << "------------------------\n";
    }

    // Время выполнения
    auto finish = std::chrono::steady_clock::now();

    auto elapsed = std::chrono::duration<double, std::milli>(
        finish - start
    ).count();

    std::cout << "Training time: " << elapsed << " ms\n";

    return 0;
}

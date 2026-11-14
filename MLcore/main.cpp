#include "mlcore.h"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>
#include "mnist.h"

int main() {
    const auto start = std::chrono::steady_clock::now();
    const std::vector<Data> data = {
        {{0, 0}, {1, 0}},
        {{0, 1}, {0, 1}},
        {{1, 0}, {0, 1}},
        {{1, 1}, {1, 0}}
    };

    std::ifstream readme("README.md");
    std::string line;
    while (std::getline(readme, line) && !line.empty()) {
        std::cout << line << '\n';
    }
    std::ifstream images("data/mnist/train-images.idx3-ubyte",
        std::ios::binary);
    if (!images.is_open()) {throw std::runtime_error("failed to open img MNIST file");}
    //читаем файлы
    const auto magic = readUint32BE(images);
    const auto count = readUint32BE(images);
    const auto rows= readUint32BE(images);
    const auto cols = readUint32BE(images);
    std::cout << magic << '\n'
              << count << '\n'
              << rows  << '\n'
              << cols  << '\n';
    int mode = 0;
    std::cout << "1 - Train, 2 - Load\n";
    std::cin >> mode;

    dTModel model;
    if (mode == 1) {
        model = createModel({2, 7, 2});
        trainModel(model, data, 0.5f, 10000);
        saveModel(model, "model.txt");
    } else if (mode == 2) {
        model = loadModel("model.txt");
    } else {
        std::cerr << "Choose 1 or 2\n";
        return 1;
    }

    for (const Data& sample : data) {
        const auto& inputs = sample.inputs;
        const auto& targets = sample.targets;

        const forwardResult result = forwardPass(inputs, model);
        const auto& outputs = result.activations.back();

        const auto prediction = std::distance(
            outputs.begin(), std::max_element(outputs.begin(), outputs.end())
        );
        const auto targetClass = std::distance(
            targets.begin(), std::max_element(targets.begin(), targets.end())
        );

        std::cout << "Input:    [" << inputs[0] << ", " << inputs[1] << "]\n";
        std::cout << "Outputs: ";
        for (float output : outputs) {
            std::cout << output << ' ';
        }
        std::cout << '\n';
        std::cout << "Predict:  " << prediction << '\n';
        std::cout << "Target:   " << targetClass << '\n';
        std::cout << "Result:   " << (prediction == targetClass ? "OK" : "ERR") << '\n';
        std::cout << "------------------------\n";
    }

    const auto finish = std::chrono::steady_clock::now();
    const auto elapsed =
        std::chrono::duration<double, std::milli>(finish - start).count();

    std::cout << "Elapsed time: " << elapsed << " ms\n";
    return 0;
}
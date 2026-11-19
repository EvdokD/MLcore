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
    //читаем файлы с картинками
    const auto magic = readUint32BE(images);
    const auto count = readUint32BE(images);
    const auto rows= readUint32BE(images);
    const auto cols = readUint32BE(images);

    std::cout << magic << '\n'
              << count << '\n'
              << rows  << '\n'
              << cols  << '\n';

    std::ifstream labels("data/mnist/train-labels.idx1-ubyte",
   std::ios::binary);
    if (!labels.is_open()) {throw std::runtime_error("failed to open label MNIST file");}
    //читаем файлы с лейблами
    const auto magicL = readUint32BE(labels);
    const auto countL = readUint32BE(labels);
    if(magicL != 2049 || countL != count)
        {throw std::runtime_error("Invalid MNIST labels header");}

    std::vector<Data> mnistData;

    for (int i = 0; i < 3; ++i) {
        int label = labels.get();
        if(label < 0||label > 9){throw std::runtime_error("Invalid label");}
        std::cout << magicL << '\n';
        std::cout << countL << '\n';
        std::cout << label << '\n';
        std::vector<float> pixels;
        for (std::size_t size = 0; size < rows*cols; ++size) {
            int pixel = images.get();
            if(pixel == std::char_traits<char>::eof()) {throw std::runtime_error("Error reading images file");}
            pixels.push_back(static_cast<float>(pixel)/ 255.0f);
        }
        std::cout << "Pixels: " <<pixels.size() << '\n';

        for (int row=0; row<rows; ++row) {
            for (int col=0; col<cols; ++col) {
                float brightness = pixels[row*cols+col];
                if (brightness > 0.8f) {std::cout<<'#';}
                else if (brightness >0.1f){std::cout<<'!';}
                else {std::cout<<' ';}
            }
            std::cout<<'\n';
        }
        Data sample;
        sample.inputs = pixels;
        sample.targets = std::vector<float>(10, 0.0f);
        sample.targets[static_cast<std::size_t>(label)] = 1.0f;
        mnistData.push_back(sample);
    }
    dTModel digitModel = createModel({784, 32, 10});
    trainModel(digitModel, mnistData, 0.1f, 200);

    for (const Data& sample : mnistData) {
            const auto& result = forwardPass(sample.inputs, digitModel);
        const auto& outputs = result.activations.back();

        const auto prediction = std::distance(outputs.begin(),
            std::max_element(outputs.begin(), outputs.end()));
        const auto target = std::distance(
            sample.targets.begin(),
            std::max_element(sample.targets.begin(),
                    sample.targets.end())
            );
        std::cout << "Predict: " << prediction << ", Target: " << target << '\n';
    }


    int mode = 0;
    std::cout << "1 - Train, 2 - Load\n";
    std::cin >> mode;
    const auto start = std::chrono::steady_clock::now();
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
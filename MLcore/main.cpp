#include "mlcore.h"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>
#include "mnist.h"
#include <atomic>
#include <future>
#include "conv.h"


int main() {
    std::vector<float> values;
    const std::vector<float> pixels = {
        0.0f, 0.0f, 0.0f, 0.9f,
        0.0f, 0.0f, 0.8f, 0.0f,
        0.0f, 1.0f, 0.0f, 0.0f,
        0.7f, 0.0f, 0.0f, 0.0f
    };

    const std::array<float, 9> filterDiagLDtoRT = {
        -0.2f, -0.1f,  0.6f,
        -0.1f,  0.7f, -0.1f,
         0.6f, -0.1f, -0.2f
    };


    const std::array<float, 9> filterHorizontal = {
        -0.2f, -0.1f, -0.2f,
         0.6f,  0.7f,  0.6f,
        -0.2f, -0.1f, -0.2f
    };


    const std::vector<std::array<float, 9>> filters = {
        filterDiagLDtoRT, filterHorizontal
    };

    std::ifstream readme("README.md");
    std::string line;
    while (std::getline(readme, line) && !line.empty()) {
        std::cout << line << '\n';
    }
    const auto mnistData = loadMnist(
        "data/mnist/train-images.idx3-ubyte",
         "data/mnist/train-labels.idx1-ubyte",
                 60000);

    const auto features = extractFeatures(mnistData[0].inputs, 28, 28, filters);
    std::cout << "Features: " << features.size() << '\n';

    const auto classifier = createModel({features.size(), 10});
    const auto pass = forwardPass(features, classifier);
    const auto& outputs = pass.activations.back();

    for (std::size_t digit = 0; digit < outputs.size(); ++digit) {
        std::cout << digit << " -> " << outputs[digit] << '\n';
    }

    int mode = 0;
    std::cout << "1 - Train, 2 - Load\n";
    std::cin >> mode;
    const auto start = std::chrono::steady_clock::now();
    const auto split = mnistData.begin() + 50000;
    const std::vector<Data> trainData(mnistData.begin(), split);
    const std::vector<Data> checkData(split, mnistData.end());

    dTModel digitModel;
    if (mode == 1) {
        const int epochs = 20;
        digitModel = createModel({784, 1024, 10});
        std::atomic<int> completedEpochs{0};
        auto training = std::async(std::launch::async, [&] {

            trainModel(digitModel, trainData, 0.1f, epochs, [&](int epoch) {
                completedEpochs.store(epoch);
            });
        });

        const char* frames[] = {"   ", ".  ", ".. ", "..."};
        int frame = 0;
        do {
            std::cout << "\r\x1b[2KTraining" << frames[frame]
          << " (" << completedEpochs.load() << '/' << epochs << ')'
          << std::flush;
        } while (training.wait_for(std::chrono::milliseconds(150)) != std::future_status::ready);
        training.get();
        std::cout << "\r\x1b[2KTraining1... (" << epochs << '/' << epochs << ")\n";

        saveModel(digitModel, "digit-model.txt");
        std::cout <<"Saved\n\n";


    } else if (mode == 2) {
        digitModel = loadModel("digit-model.txt");
    } else {
        std::cerr << "Choose 1 or 2\n";
        return 1;
    }

    int correct = 0;
    for (const Data& sample : checkData) {
        const int prediction = predictDigit(sample.inputs, digitModel);
        const auto target = std::distance(
            sample.targets.begin(),
            std::max_element(sample.targets.begin(), sample.targets.end()));
        if (prediction == target) {
            ++correct;
        }
    }
    const double accuracy = 100.0 * static_cast<double>(correct)
                              / static_cast<double>(checkData.size());

    std::cout << "Correct: " << correct << " / " << checkData.size()
              << " (" << accuracy << "%)\n";

    const auto finish = std::chrono::steady_clock::now();
    const auto elapsed =
        std::chrono::duration<double, std::milli>(finish - start).count();

    std::cout << "Elapsed time: " << elapsed << " ms\n";
    return 0;
}

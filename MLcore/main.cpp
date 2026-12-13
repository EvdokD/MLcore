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

std::vector<float> calcFeatureDeltas(const dTModel& classifier,
    const std::vector<float>& outputs,
    const std::vector<float>& targets) {
    std::vector<float>featureDeltas(classifier.architecture.front(), 0.0f);

    for (std::size_t digit = 0; digit < outputs.size(); ++digit) {
        const float y = outputs[digit];
        const float delta = (targets[digit] - y) * y * (1.0f - y);
        for (std::size_t j = 0; j < featureDeltas.size(); ++j) {
            featureDeltas[j] += classifier.weights[0][digit][j] * delta;
        }
    }
    return featureDeltas;
}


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
    std::cout << "Features: " << features.values.size() << '\n';

    auto classifier = createModel({features.values.size(), 10});
    const auto pass = forwardPass(features.values, classifier);
    const auto& outputs = pass.activations.back();

    for (std::size_t digit = 0; digit < outputs.size(); ++digit) {
        std::cout << digit << " -> " << outputs[digit] << '\n';
    }

    int mode = 0;
    std::cout << "1 - Train, 2 - Load, 3 - Train on features,  4 - Train ConvNet\n";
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

    }
    else if (mode == 2) {
        digitModel = loadModel("digit-model.txt");
    }

    else if (mode == 3) {
        const std::size_t trainingCount = std::min<std::size_t>(1000, trainData.size());
        std::vector<Data> featureData;
        featureData.reserve(trainingCount);

        for (std::size_t i = 0; i < trainingCount; ++i) {
            const Data& sample = trainData[i];
            const auto features = extractFeatures(sample.inputs, 28, 28, filters);
            featureData.push_back({features.values, sample.targets});
        }

        trainModel(classifier, featureData, 0.1f, 20);


        const std::size_t checkCount = std::min<std::size_t>(10, checkData.size());
        for (std::size_t i = 0; i < checkCount; ++i) {
            const Data& sample = checkData[i];
            const auto checkFeatures = extractFeatures(sample.inputs, 28, 28, filters);
            const int prediction = predictDigit(checkFeatures.values, classifier);

            const auto bestTarget = std::max_element(sample.targets.begin(), sample.targets.end());
            const auto target = std::distance(sample.targets.begin(), bestTarget);

            std::cout << "Predict: " << prediction << ", Target: " << target << '\n';
        }

        return 0;
    }
    else if (mode == 4) {
        auto learningFilters = filters;
        constexpr float learningRate = 0.01f;
        const auto& sample = trainData.front();
        const auto features = extractFeatures(sample.inputs, 28, 28, learningFilters);
        const auto pass = forwardPass(features.values, classifier);
        const auto deltas = calcFeatureDeltas(classifier, pass.activations.back(), sample.targets);

        constexpr std::size_t featurePerFilter = 13*13;

        for (std::size_t f = 0; f < learningFilters.size(); ++f) {
            std::array<float, 9> changes{};
            const std::size_t first = f * featurePerFilter;
            for (std::size_t j = first; j < first + featurePerFilter; ++j) {
                if (features.values[j] == 0.0f){continue;}
                auto winner = features.indices[j];
                const std::size_t row = winner / 26;
                const std::size_t col = winner % 26;
                for (std::size_t dy = 0; dy < 3; ++dy) {
                    for (std::size_t dx = 0; dx < 3; ++dx) {
                        const float pixel = sample.inputs[(row + dy) * 28 + (col + dx)];
                        changes[dy * 3 + dx] += deltas[j] * pixel;
                    }


                }
            }

            for (std::size_t k = 0; k < changes.size(); ++k) {
                learningFilters[f][k] += learningRate * changes[k];
            }
            std::cout << "Center weight: " << filters[0][4]
              << " -> " << learningFilters[0][4] << '\n';
        }
        return 0;
    }
    else {
        std::cerr << "Choose 1, 2, 3 4 \n";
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
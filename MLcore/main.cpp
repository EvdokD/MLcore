#include <cmath>
#include <iostream>
#include <vector>
#include <random>
#include <stdexcept>
#include <chrono>
#include <algorithm>
#include <fstream>
// Блок структур

struct Data {
    std::vector<float> inputs;
    std::vector<float> targets;
};

struct forwardResult {
    std::vector<std::vector<float>> activations;
};

struct dTModel {
    std::vector<std::vector<std::vector<float>>> weights;
    std::vector<std::vector<float>> biases;
    std::vector<std::size_t> architecture;
};
// Вспомогательные функции

// Создание модели
dTModel createModel(const std::vector<std::size_t>& architecture) {
    if (architecture.size() < 2) {
        throw std::invalid_argument("Architecture must contain at least input and output layers");
    }

    for (std::size_t neurons : architecture) {
        if (neurons == 0) {
            throw std::invalid_argument("Each layer must contain at least one neuron");
        }
    }

    dTModel model;

    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    model.architecture = architecture;

    // Инициализация смещений
    for (std::size_t layer = 1; layer < model.architecture.size(); ++layer) {
        std::vector<float> layerBiases;

        for (std::size_t neuron = 0; neuron < model.architecture[layer]; ++neuron) {
            layerBiases.push_back(dist(gen));
        }

        model.biases.push_back(layerBiases);
    }

    // Инициализация весов
    for (std::size_t layer = 1; layer < model.architecture.size(); ++layer) {
        std::vector<std::vector<float>> layerWeights;

        for (std::size_t neuron = 0; neuron < model.architecture[layer]; ++neuron) {
            std::vector<float> neuronWeights;

            for (std::size_t w = 0; w < model.architecture[layer - 1]; ++w) {
                neuronWeights.push_back(dist(gen));
            }

            layerWeights.push_back(neuronWeights);
        }

        model.weights.push_back(layerWeights);
    }

    return model;
}

// Функция активации
float sigmoidActivation(float x) {
    return 1 / (1 + std::exp(-x));
}

// Производная сигмоиды
float pErrFun(float y) {
    return y * (1 - y);
}

// Прямой проход одного нейрона
float neuronForward(
    const std::vector<float>& inputs,
    const std::vector<float>& weights,
    const float bias
) {
    float sum = bias;

    if (inputs.size() != weights.size()) {
        throw std::invalid_argument("Inputs and weights size mismatch");
    }

    for (std::size_t i = 0; i < inputs.size(); ++i) {
        sum += weights[i] * inputs[i];
    }

    return sigmoidActivation(sum);
}

// Прямое распространение по сети
forwardResult forwardPass(
    const std::vector<float>& inputs,
    const dTModel& model
) {
    forwardResult result;
    result.activations.push_back(inputs);

    for (std::size_t layer = 0; layer < model.weights.size(); ++layer) {
        std::vector<float> layerActivations;

        for (std::size_t neuron = 0; neuron < model.architecture[layer + 1]; ++neuron) {
            float activation = neuronForward(
                result.activations[layer],
                model.weights[layer][neuron],
                model.biases[layer][neuron]
            );

            layerActivations.push_back(activation);
        }

        result.activations.push_back(layerActivations);
    }

    return result;
}

// Подсчёт ошибок классификации
int fpErr(const std::vector<Data>& data, const dTModel& model) {
    int eval_errors = 0;

    for (const Data& sample : data) {
        const auto& inputs = sample.inputs;
        const auto& targets = sample.targets;

        forwardResult fResult = forwardPass(inputs, model);
        const auto& outputs = fResult.activations.back();

        auto it = std::max_element(outputs.begin(), outputs.end());
        size_t predictedClass = std::distance(outputs.begin(), it);

        it = std::max_element(targets.begin(), targets.end());
        size_t targetClass = std::distance(targets.begin(), it);

        if (predictedClass != targetClass) {
            eval_errors++;
        }
    }

    return eval_errors;
}

// Обучение модели
void trainModel(
    dTModel& model,
    const std::vector<Data>& data,
    float lr,
    int epochs
) {
    for (int epoch = 1; epoch <= epochs; ++epoch) {
        for (const Data& sample : data) {
            const auto& inputs = sample.inputs;
            const auto& targets = sample.targets;

            forwardResult fResult = forwardPass(inputs, model);

            // Backpropagation
            std::vector<std::vector<float>> deltas(model.weights.size());

            std::size_t lastLayer = model.weights.size() - 1;
            deltas[lastLayer].resize(model.architecture.back());

            const auto& outputs = fResult.activations.back();

            // Ошибки выходного слоя
            for (std::size_t out = 0; out < outputs.size(); ++out) {
                deltas[lastLayer][out] =
                    (targets[out] - outputs[out]) * pErrFun(outputs[out]);
            }

            // Ошибки скрытых слоёв
            for (size_t layer = lastLayer; layer > 0; --layer) {
                deltas[layer - 1].resize(model.architecture[layer]);

                for (size_t neuron = 0; neuron < model.architecture[layer]; ++neuron) {
                    float sumHLErr = 0.0f;

                    for (size_t nextNeuron = 0;
                         nextNeuron < model.architecture[layer + 1];
                         ++nextNeuron) {
                        sumHLErr += model.weights[layer][nextNeuron][neuron]
                                  * deltas[layer][nextNeuron];
                    }

                    deltas[layer - 1][neuron] =
                        sumHLErr * pErrFun(fResult.activations[layer][neuron]);
                }
            }

            // Обновление весов и смещений
            for (size_t layer = 0; layer < model.weights.size(); ++layer) {
                for (size_t neuron = 0; neuron < model.architecture[layer + 1]; ++neuron) {
                    for (size_t w = 0; w < model.weights[layer][neuron].size(); ++w) {
                        model.weights[layer][neuron][w] +=
                            lr * deltas[layer][neuron] * fResult.activations[layer][w];
                    }

                    model.biases[layer][neuron] += lr * deltas[layer][neuron];
                }
            }
        }

        // Статистика обучения
        if (epoch % 1000 == 0) {
            int eval_errors = fpErr(data, model);
            std::cout << "Epoch: " << epoch << "\n";
            std::cout << "Errors: " << eval_errors << "\n";

            for (size_t layer = 0; layer < model.weights.size(); ++layer) {
                for (size_t neuron = 0; neuron < model.architecture[layer + 1]; ++neuron) {
                    std::cout << "Layer " << layer
                              << ", Neuron " << neuron << ": ";

                    for (size_t w = 0; w < model.weights[layer][neuron].size(); ++w) {
                        std::cout << "w" << w << " = "
                                  << model.weights[layer][neuron][w] << " ";
                    }

                    std::cout << "bias = "
                              << model.biases[layer][neuron] << "\n";
                }
            }
        }
    }
}
void saveModel(const dTModel& model, const std::string& path) {}
void loadModel(const std::string& path) {}
// Точка входа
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
    dTModel model = createModel({2, 4, 2});
    trainModel(model, data, 0.5f, 10000);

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

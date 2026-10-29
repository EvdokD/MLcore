#include <cmath>
#include <iostream>
#include<vector>
#include<random>
#include<stdexcept>
#include<chrono>

//блок структур
struct Data {
    std::vector<float>inputs;
    float target;
};
struct forwardResult {
    std::vector<std::vector<float>>activations;
};
struct dTModel {
    std::vector<std::vector<std::vector<float>>> weights;
    std::vector<std::vector<float>> biases;
    std::vector<std::size_t> architecture;
};
//вспомогательные функции

//главная функция модели
dTModel createModel() {
    dTModel model;
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    ///
     model.architecture={2,2,1};
    ///
    for (std::size_t layer=1; layer<model.architecture.size(); ++layer) {
        std::vector<float> layerBiases;
        for (std::size_t neuron=0; neuron<model.architecture[layer]; ++neuron) {
            layerBiases.push_back(dist(gen));
        }
        model.biases.push_back(layerBiases);
    }
    ///
    for (std::size_t layer=1; layer<model.architecture.size(); layer++) {
        std::vector<std::vector<float>> layerWeights;
        for (std::size_t neuron=0; neuron<model.architecture[layer]; ++neuron) {
            std::vector<float> neuronWeights;
            for (std::size_t w = 0; w<model.architecture[layer-1]; ++w) {
                neuronWeights.push_back(dist(gen));
            }
            layerWeights.push_back(neuronWeights);
        }
        model.weights.push_back(layerWeights);
    }
    ///
    return model;
}
float sigmoidActivation(float x) {
    return  1/(1+std::exp(-x));
}
float pErrFun(float y) {
    return y*(1-y);
}

float neuronForward(
    const std::vector<float>& inputs, const std::vector<float>&weights, const float bias) {
    float sum = bias;
    if (inputs.size()!=weights.size()) {
        throw std::invalid_argument("Inputs and weights size mismatch");
    }
    for (std::size_t i=0; i<inputs.size(); i++) {
        sum=sum+weights[i]*inputs[i];
    }
    return sigmoidActivation(sum);
}
forwardResult forwardPass(const std::vector<float>& inputs, const dTModel& model){
    forwardResult result;
    result.activations.push_back(inputs);
    for (std::size_t layer=0; layer<model.weights.size(); ++layer) {
        std::vector<float> layerActivations;
        for (std::size_t neuron=0; neuron<model.architecture[layer+1]; ++neuron) {
            float activation = neuronForward(result.activations[layer],model.weights[layer][neuron],
                model.biases[layer][neuron]);
            layerActivations.push_back(activation);
        }
        result.activations.push_back(layerActivations);
    }
    return result;
}

int fpErr(const std::vector<Data>& data, const dTModel& model) {
    int eval_errors = 0;
    for (const Data&sample: data) {
        const auto &inputs = sample.inputs;
        float target = sample.target;
        forwardResult fResult = forwardPass(inputs, model);
        float output = fResult.activations.back()[0];
        if (std::round(output)!=target) {eval_errors++;}
    }
    return eval_errors;
}
int main() {
    auto start = std::chrono::steady_clock::now();
    const std::vector<Data> data =  {
        {{0, 0}, 0},
        {{0, 1}, 1},
        {{1, 0}, 1},
        {{1, 1}, 0}
    };
    const float lr=0.5;
    int eval_errors = 0;
    dTModel model = createModel();
    for (int epochs=1;epochs<10000;epochs++) {
        for (const Data&sample: data) {
            const auto& inputs = sample.inputs;
            float target = sample.target;
            forwardResult fResult = forwardPass(inputs,model);
            // - здесь начинается backpropagation
            std::vector<std::vector<float>> deltas(model.weights.size());
            std::size_t lastLayer = model.weights.size()-1;
            deltas[lastLayer].resize(model.architecture.back());
            float output = fResult.activations.back()[0];
            deltas[lastLayer][0] = (target - output)*pErrFun(output);

            for (size_t layer = lastLayer; layer > 0; --layer) {
                deltas[layer-1].resize(model.architecture[layer]);
                for (size_t neuron = 0; neuron < model.architecture[layer]; ++neuron) {
                    float sumHLErr = 0.0f;
                    for (size_t nextNeuron = 0; nextNeuron < model.architecture[layer+1]; ++nextNeuron) {
                    sumHLErr += model.weights[layer][nextNeuron][neuron] * deltas[layer][nextNeuron];
                    }
                deltas[layer-1][neuron] = sumHLErr * pErrFun(fResult.activations[layer][neuron]);
                }
            }
            //обновляем веса
            for (size_t layer = 0; layer < model.weights.size(); ++layer) {
                for (size_t neuron = 0; neuron < model.architecture[layer+1]; ++neuron){
                    for(size_t w=0; w<model.weights[layer][neuron].size(); ++w) {
                model.weights[layer][neuron][w] += lr*deltas[layer][neuron]*fResult.activations[layer][w];
            }
            model.biases[layer][neuron]+=lr*deltas[layer][neuron];}
             }}
        eval_errors = fpErr(data,model);
        if (epochs%1000==0) {
            std::cout<<"Epoch: "<<epochs<<"\n";
            std::cout<<"Errors: "<<eval_errors<<"\n";

            for (size_t layer = 0; layer < model.weights.size(); ++layer) {
                for (size_t neuron = 0; neuron < model.architecture[layer + 1]; ++neuron) {
                    std::cout << "Layer " << layer << ", Neuron " << neuron << ": ";

                    for (size_t w = 0; w < model.weights[layer][neuron].size(); ++w) {
                        std::cout << "w" << w << " = " << model.weights[layer][neuron][w] << " ";
                    }

                    std::cout << "bias = " << model.biases[layer][neuron] << "\n";
                }
            }
        }
    }
    std::cout << "========================\n";
    std::cout << "        RESULTS\n";
    std::cout << "========================\n";

    for (const Data& sample : data) {
        const auto& inputs = sample.inputs;
        float target = sample.target;
        forwardResult fResult = forwardPass(inputs,model);
        int prediction = static_cast<int>(std::round(fResult.activations.back()[0]));
        std::cout << "Input:    [" << inputs[0] << ", " << inputs[1] << "]\n";
        std::cout << "Output:   " << fResult.activations.back()[0] << "\n";
        std::cout << "Predict:  " << prediction << "\n";
        std::cout << "Target:   " << target << "\n";
        std::cout << "Result:   " << (prediction == static_cast<int>(target) ? "OK" : "ERR") << "\n";
        std::cout << "------------------------\n";
    }
    auto finish = std::chrono::steady_clock::now();
    auto elapsed = std::chrono::duration<double, std::milli>(
        finish - start
    ).count();

    std::cout << "Training time: " << elapsed << " ms\n";
return 0;}
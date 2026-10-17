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
    float z1;
    float z2;
    float output;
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

    float z1 = neuronForward(inputs, model.weights1, model.biases[0]);
    float z2 = neuronForward(inputs, model.weights2, model.biases[1]);
    std::vector<float> resHiNeu = {z1, z2};
    float output = neuronForward(resHiNeu, model.weights3, model.biases[2]);
    forwardResult res = {z1, z2, output};
    return res;
}
int fpErr(const std::vector<Data>& data, const dTModel& model) {
    int eval_errors = 0;
    for (const Data&sample: data) {
        const auto &inputs = sample.inputs;
        float target = sample.target;
        forwardResult fResult = forwardPass(inputs, model);
        if (std::round(fResult.output)!=target) {eval_errors++;}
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
            float delta3 = (target - fResult.output)*pErrFun(fResult.output);
            float old_w30= model.weights3[0];
            float old_w31= model.weights3[1];

            float delta1 = pErrFun(fResult.z1)*old_w30*delta3;
            float delta2 = pErrFun(fResult.z2)*old_w31*delta3;

            //обновляем веса
            std::vector<float> mainDelta = {delta1, delta2, delta3};
            for (std::size_t i=0; i<model.weights1.size(); i++) {
                model.weights1[i] += lr*mainDelta[0] * inputs[i];
            }
            for (std::size_t i=0; i<model.weights2.size(); i++) {
                model.weights2[i] += lr*mainDelta[1] * inputs[i];
            }
            std::vector<float> resHiNeu = {fResult.z1, fResult.z2};
            for (std::size_t i=0; i<model.weights3.size(); i++) {
                model.weights3[i] += lr*mainDelta[2] * resHiNeu[i];
            }
            for (std::size_t i=0; i<model.biases.size(); i++) {
                model.biases[i] += lr*mainDelta[i];
            }
        }
        eval_errors = fpErr(data,model);
        if (epochs%1000==0) {
            std::cout<<"Epoch: "<<epochs<<"\n";
            std::cout<<"Errors: "<<eval_errors<<"\n";
            std::cout<<"w1= "<<model.weights1[0]<<" b1= "<<model.biases[0]<<"\n";
            std::cout<<"w2= "<<model.weights2[0]<<" b2= "<<model.biases[1]<<"\n";
            std::cout<<"w3= "<<model.weights3[0]<<" b3= "<<model.biases[2]<<"\n";
        }
    }
    std::cout << "========================\n";
    std::cout << "        RESULTS\n";
    std::cout << "========================\n";

    for (const Data& sample : data) {
        const auto& inputs = sample.inputs;
        float target = sample.target;
        forwardResult fResult = forwardPass(inputs,model);
        int prediction = static_cast<int>(std::round(fResult.output));
        std::cout << "Input:    [" << inputs[0] << ", " << inputs[1] << "]\n";
        std::cout << "Output:   " << fResult.output << "\n";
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
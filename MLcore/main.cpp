#include <cmath>
#include <iostream>
#include<vector>
#include<random>
#include<stdexcept>
struct Data {
    std::vector<float>inputs;
    float target;
};
struct forwardResult {
    float z1;
    float z2;
    float output;
};
// блок случайной генерации значений
std::random_device rd;
std::mt19937 gen(rd());
std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
std::vector<float> biases = {dist(gen),dist(gen), dist(gen)};
std::vector<float> weights1 = {dist(gen), dist(gen)};
std::vector<float> weights2 = {dist(gen), dist(gen)};
std::vector<float> weights3 = {dist(gen), dist(gen)};
//std::vector<std:: vector<float>> mainWeights = {weights1, weights2, weights3};


//вспомогательные функции
float sigmoidActivation(float x) {
    return  1/(1+std::exp(-x));
}
float pErrFun(float y) {
    return y*(1-y);
}

float neuronForward(
    const std::vector<float>& inputs, const std::vector<float>&weights, float bias) {
    float sum = bias;
    if (inputs.size()!=weights.size()) {
        throw std::invalid_argument("Inputs and weights size mismatch");
    }
    for (std::size_t i=0; i<inputs.size(); i++) {
        sum=sum+weights[i]*inputs[i];
    }
    return sigmoidActivation(sum);
}
forwardResult forwardPass(const std::vector<float>& inputs,
    const std::vector<float>& weights1,
    const std::vector<float>& weights2,
    const std::vector<float>& weights3,
    const std::vector<float>& biases){

    float z1 = neuronForward(inputs, weights1, biases[0]);
    float z2 = neuronForward(inputs, weights2, biases[1]);
    std::vector<float> resHiNeu = {z1, z2};
    float output = neuronForward(resHiNeu, weights3, biases[2]);
    forwardResult res = {z1, z2, output};
    return res;
}

int main() {
    const std::vector<Data> data =  {
        {{0, 0}, 0},
        {{0, 1}, 1},
        {{1, 0}, 1},
        {{1, 1}, 0}
    };
    const float lr=0.5;

    for (int epochs=1;epochs<10000;epochs++) {
        int eval_errors = 0;
        for (const Data&sample: data) {
            const auto& inputs = sample.inputs;
            float target = sample.target;

            // - здесь начинается forward pass
            forwardResult fResult = forwardPass(inputs,weights1,
                weights2,weights3,biases);
            // - здесь начинается backpropagation
            float delta3 = (target - fResult.output)*pErrFun(fResult.output);
            float old_w30= weights3[0];
            float old_w31= weights3[1];

            float delta1 = pErrFun(fResult.z1)*old_w30*delta3;
            float delta2 = pErrFun(fResult.z2)*old_w31*delta3;

            //обновляем веса
            std::vector<float> mainDelta = {delta1, delta2, delta3};
            for (std::size_t i=0; i<weights1.size(); i++) {
                weights1[i] += lr*mainDelta[0] * inputs[i];
            }
            for (std::size_t i=0; i<weights2.size(); i++) {
                weights2[i] += lr*mainDelta[1] * inputs[i];
            }
            std::vector<float> resHiNeu = {fResult.z1, fResult.z2};
            for (std::size_t i=0; i<weights3.size(); i++) {
                weights3[i] += lr*mainDelta[2] * resHiNeu[i];
            }
            for (std::size_t i=0; i<biases.size(); i++) {
                biases[i] += lr*mainDelta[i];
            }
        }
        for (const Data&sample: data) {
            const auto &inputs = sample.inputs;
            float target = sample.target;
            forwardResult fResult = forwardPass(inputs,weights1,
                weights2,weights3,biases);
            if (std::round(fResult.output)!=target) {eval_errors++;}
        }
        if (epochs%1000==0) {
            std::cout<<"Epoch: "<<epochs<<"\n";
            std::cout<<"Errors: "<<eval_errors<<"\n";
            std::cout<<"w1= "<<weights1[0]<<" b1= "<<biases[0]<<"\n";
            std::cout<<"w2= "<<weights2[0]<<" b2= "<<biases[1]<<"\n";
            std::cout<<"w3= "<<weights3[0]<<" b3= "<<biases[2]<<"\n";
        }
    }
    std::cout << "========================\n";
    std::cout << "        RESULTS\n";
    std::cout << "========================\n";

    for (const Data& sample : data) {
        const auto& inputs = sample.inputs;
        float target = sample.target;
        forwardResult fResult = forwardPass(inputs,weights1,
                weights2,weights3,biases);
        int prediction = static_cast<int>(std::round(fResult.output));
        std::cout << "Input:    [" << inputs[0] << ", " << inputs[1] << "]\n";
        std::cout << "Output:   " << fResult.output << "\n";
        std::cout << "Predict:  " << prediction << "\n";
        std::cout << "Target:   " << target << "\n";
        std::cout << "Result:   " << (prediction == static_cast<int>(target) ? "OK" : "ERR") << "\n";
        std::cout << "------------------------\n";
    }
return 0;}
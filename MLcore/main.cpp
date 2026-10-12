#include <cmath>
#include <iostream>
#include<vector>
#include<random>
#include<stdexcept>
struct Data {
    std::vector<float>inputs;
    float target;
};

//вспомогательные функции
float sigmoidActivation(float x){ return  1/(1+std::exp(-x));}
float pErrFun(float y) { return y*(1-y);}

float neuronForward(
    const std::vector<float>& inputs,
    const std::vector<float>&weights, float bias) {
    float sum = bias;
    for (std::size_t i=0; i<inputs.size(); i++) {
        sum=sum+weights[i]*inputs[i];
    }
    if (inputs.size()!=weights.size()) {
        throw std::invalid_argument("Inputs and weights size mismatch");
    }
    return sigmoidActivation(sum);
}

int main() {
    std::vector<Data> data;
    data =  {
        {{0, 0}, 0},
        {{0, 1}, 1},
        {{1, 0}, 1},
        {{1, 1}, 0}
    };
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    float b1={dist(gen)};
    float b2={dist(gen)};
    float b3={dist(gen)};
    std::vector<float> weights1 = {dist(gen), dist(gen)};
    std::vector<float> weights2 = {dist(gen), dist(gen)};
    std::vector<float> weights3 = {dist(gen), dist(gen)};
    float lr=0.5;
    for (int epochs=1;epochs<10000;epochs++) {
        int eval_errors = 0;
        for (const Data&sample: data) {
            const auto& inputs = sample.inputs;
            float target = sample.target;

            // - здесь начинается forward pass
            float z1 = neuronForward(inputs, weights1 , b1);
            float z2 = neuronForward(inputs, weights2, b2);
            std::vector<float> resHiNeu = {z1, z2};
            float output = neuronForward(resHiNeu, weights3, b3);

            // - здесь начинается backpropagation
            float delta3 = (target - output)*pErrFun(output);
            float old_w30= weights3[0];
            float old_w31= weights3[1];

            float delta1 = pErrFun(z1)*old_w30*delta3;
            float delta2 = pErrFun(z2)*old_w31*delta3;

            //обновляем веса
            for (std::size_t i=0; i<weights1.size(); i++) {
                weights1[i] += lr*delta1 * inputs[i];
            }
            for (std::size_t i=0; i<weights2.size(); i++) {
                weights2[i] += lr*delta2 * inputs[i];
            }
            for (std::size_t i=0; i<weights3.size(); i++) {
                weights3[i] += lr*delta3 * inputs[i];
            }
            b1 += lr*delta1;
            b2 += lr*delta2;
            b3 += lr * delta3;
        }
        for (const Data&sample: data) {
            const auto& inputs = sample.inputs;
            float target = sample.target;
            float z1 = neuronForward(inputs, weights1 , b1);
            float z2 = neuronForward(inputs, weights2, b2);
            std::vector<float> resHiNeu = {z1, z2};
            float output = neuronForward(resHiNeu, weights3, b3);
            if (std::round(output)!=target) {eval_errors++;}
        }
        if (epochs%1000==0) {
            std::cout<<"Epoch: "<<epochs<<"\n";
            std::cout<<"Errors: "<<eval_errors<<"\n";
            std::cout<<"w1= "<<weights1[0]<<" b1= "<<b1<<"\n";
            std::cout<<"w2= "<<weights2[0]<<" b2= "<<b2<<"\n";
            std::cout<<"w3= "<<weights3[0]<<" b3= "<<b3<<"\n";
        }
    }
    std::cout << "========================\n";
    std::cout << "        RESULTS\n";
    std::cout << "========================\n";

    for (const Data& sample : data) {
        const auto& inputs = sample.inputs;
        float target = sample.target;

        float z1 = neuronForward(inputs, weights1 , b1);
        float z2 = neuronForward(inputs, weights2, b2);
        std::vector<float> resHiNeu = {z1, z2};
        float output = neuronForward(resHiNeu, weights3, b3);

        int prediction = static_cast<int>(std::round(output));
        std::cout << "Input:    [" << inputs[0] << ", " << inputs[1] << "]\n";
        std::cout << "Output:   " << output << "\n";
        std::cout << "Predict:  " << prediction << "\n";
        std::cout << "Target:   " << target << "\n";
        std::cout << "Result:   " << (std::round(prediction) == target ? "OK" : "ERR") << "\n";
        std::cout << "------------------------\n";
    }
return 0;}
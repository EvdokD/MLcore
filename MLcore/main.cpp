#include <cmath>
#include <iostream>
#include<vector>
#include<random>
struct Data {
    std::vector<float>inputs;
    float target;
};

//вспомогательные функции
float sigmoidActivation(float x){ return  1/(1+std::exp(-x));}
float pErrFun(float y) { return y*(1-y);}

float neuronForward(float x1, float x2, float w1, float w2, float b1)
{float s1 = x1*w1+x2*w2+b1;
    float z1 = sigmoidActivation(s1);
    return z1;}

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
    float w1[2] = {dist(gen), dist(gen)};
    float b1={dist(gen)};
    float w2[2]={dist(gen), dist(gen)};
    float b2={dist(gen)};
    float w3[2]={dist(gen), dist(gen)};
    float b3={dist(gen)};
    float lr=0.5;
    for (int epochs=1;epochs<10000;epochs++) {
        int eval_errors = 0;
        for (const Data&sample: data) {
            const auto& inputs = sample.inputs;
            float target = sample.target;

            // - здесь начинается forward pass
            float z1 = neuronForward(inputs[0], inputs[1], w1[0], w1[1], b1);
            float z2 = neuronForward(inputs[0], inputs[1], w2[0], w2[1], b2);
            float output = neuronForward(z1, z2, w3[0], w3[1], b3);

            // - здесь начинается backpropagation
            float delta3 = (target - output)*pErrFun(output);
            float old_w30= w3[0];
            float old_w31= w3[1];

            float delta1 = pErrFun(z1)*old_w30*delta3;
            float delta2 = pErrFun(z2)*old_w31*delta3;

            //обновляем веса
            w1[0] += lr*delta1*inputs[0];
            w1[1] += lr*delta1*inputs[1];
            b1 += lr*delta1;

            w2[0] += lr*delta2*inputs[0];
            w2[1] += lr*delta2*inputs[1];
            b2 += lr*delta2;

            w3[0] += lr * delta3 * z1;
            w3[1] += lr * delta3 * z2;
            b3 += lr * delta3;
        }
        for (const Data&sample: data) {
            const auto& inputs = sample.inputs;
            float target = sample.target;
            float z1 = neuronForward(inputs[0], inputs[1], w1[0], w1[1], b1);
            float z2 = neuronForward(inputs[0], inputs[1], w2[0], w2[1], b2);
            float output = neuronForward(z1, z2, w3[0], w3[1], b3);
            if (std::round(output)!=target) {eval_errors++;}
        }
        if (epochs%1000==0) {
            std::cout<<"Epoch: "<<epochs<<"\n";
            std::cout<<"Errors: "<<eval_errors<<"\n";
            std::cout<<"w1= "<<w1[0]<<" b1= "<<b1<<"\n";
            std::cout<<"w2= "<<w2[0]<<" b2= "<<b2<<"\n";
            std::cout<<"w3= "<<w3[0]<<" b3= "<<b3<<"\n";
        }
    }
    std::cout << "========================\n";
    std::cout << "        RESULTS\n";
    std::cout << "========================\n";

    for (const Data& sample : data) {
        const auto& inputs = sample.inputs;
        float target = sample.target;

        float z1 = neuronForward(inputs[0], inputs[1], w1[0], w1[1], b1);
        float z2 = neuronForward(inputs[0], inputs[1], w2[0], w2[1], b2);
        float output = neuronForward(z1, z2, w3[0], w3[1], b3);

        int prediction = static_cast<int>(std::round(output));
        std::cout << "Input:    [" << inputs[0] << ", " << inputs[1] << "]\n";
        std::cout << "Output:   " << output << "\n";
        std::cout << "Predict:  " << prediction << "\n";
        std::cout << "Target:   " << target << "\n";
        std::cout << "Result:   " << (prediction == target ? "OK" : "ERROR") << "\n";
        std::cout << "------------------------\n";
    }
return 0;}
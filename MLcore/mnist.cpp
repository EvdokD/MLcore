#include <cstdint>
#include <istream>
#include <stdexcept>
#include "mnist.h"
#include <fstream>
#include <iostream>
#include <algorithm>
#include <iterator>

std::uint32_t readUint32BE(std::istream& file) {
    std::uint32_t value = 0;
    for (int i=1; i<=4; ++i) {
        int byte = file.get();
        if (byte == std::char_traits<char>::eof())
            {throw std::runtime_error("readUnit32BE: EOF");}
        value = value * 256 + static_cast<std::uint32_t>(byte);
    }
    return value;
}
std::vector<Data>loadMnist(const std::string& imagesPath, const std::string& labelsPath,
    std::size_t limit) {

    std::ifstream images(imagesPath,std::ios::binary);
    if (!images.is_open()) {throw std::runtime_error("failed to open img MNIST file");}

    std::ifstream labels(labelsPath, std::ios::binary);
    if (!labels.is_open()) {throw std::runtime_error("failed to open label MNIST file");}

    const auto magic = readUint32BE(images);
    const auto count = readUint32BE(images);
    const auto rows= readUint32BE(images);
    const auto cols = readUint32BE(images);

    if (magic != 2051 || rows != 28 || cols != 28) {
        throw std::runtime_error("Invalid MNIST file format");
    }
    const auto magicL = readUint32BE(labels);
    const auto countL = readUint32BE(labels);
    if(magicL != 2049 || countL != count)
    {throw std::runtime_error("Invalid MNIST labels header");}
    if (limit > count) {throw std::runtime_error("loadMnist: Limit exceeded");
    }

    std::vector<Data> mnistData;

    for (std::size_t i = 0; i < limit; ++i) {
        int label = labels.get();
        if(label < 0||label > 9){throw std::runtime_error("Invalid label");}
        std::vector<float> pixels;
        for (std::size_t size = 0; size < rows*cols; ++size) {
            int pixel = images.get();
            if(pixel == std::char_traits<char>::eof()) {throw std::runtime_error("Error reading images file");}
            pixels.push_back(static_cast<float>(pixel)/ 255.0f);
        }

        /*for (std::size_t row=0; row<rows; ++row) {
            for (int col=0; col<cols; ++col) {
                float brightness = pixels[row*cols+col];
                if (brightness > 0.8f) {std::cout<<'#';}
                else if (brightness >0.1f){std::cout<<'!';}
                else {std::cout<<' ';}
            }
            std::cout<<'\n';
        }*/
        Data sample;
        sample.inputs = pixels;
        sample.targets = std::vector<float>(10, 0.0f);
        sample.targets[static_cast<std::size_t>(label)] = 1.0f;
        mnistData.push_back(sample);
    }
    return mnistData;
}

int predictDigit(const std::vector<float>& pixels, const dTModel& model) {
    const auto result = forwardPass(pixels, model);
    const auto outputs = result.activations.back();
    const auto best = std::max_element(outputs.begin(),
        outputs.end());
    return static_cast<int>(std::distance(outputs.begin(), best));
}
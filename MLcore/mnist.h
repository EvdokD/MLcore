#pragma once

#include <cstdint>
#include <istream>
#include "mlcore.h"
#include <cstddef>
#include <vector>
#include <string>
std::uint32_t readUint32BE(std::istream& file);

std::vector<Data> loadMnist(const std::string& imagesPath, const std::string& labelsPath,
    std::size_t limit);

int predictDigit(const std::vector<float>& pixels, const dTModel& model);
#include <cstdint>
#include <istream>
#include <stdexcept>
#include "mnist.h"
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
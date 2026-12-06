cmake_minimum_required(VERSION 4.0)
project(MLcore)

set(CMAKE_CXX_STANDARD 20)

add_executable(MLcore main.cpp
        mlcore.cpp
        mnist.cpp
        mnist.h
        digit_ui.cpp
        conv.h
        conv.cpp)

add_executable(DigitUI WIN32 digit_ui.cpp
        conv.cpp)
target_link_libraries(DigitUI PRIVATE user32)
find_package(OpenMP REQUIRED COMPONENTS CXX)
target_link_libraries(MLcore PRIVATE OpenMP::OpenMP_CXX)
target_link_options(MLcore PRIVATE -fopenmp)
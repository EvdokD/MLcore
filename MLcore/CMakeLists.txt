cmake_minimum_required(VERSION 4.0)
project(MLcore)

set(CMAKE_CXX_STANDARD 20)

add_executable(MLcore main.cpp
        mlcore.cpp
        mnist.cpp
        mnist.h
        digit_ui.cpp)

add_executable(DigitUI WIN32 digit_ui.cpp)
target_link_libraries(DigitUI PRIVATE user32)
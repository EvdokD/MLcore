cmake_minimum_required(VERSION 4.0)
project(MLcore)

set(CMAKE_CXX_STANDARD 20)

add_executable(MLcore main.cpp
        mlcore.cpp
        mnist.cpp
        mnist.h)

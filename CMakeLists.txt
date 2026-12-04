cmake_minimum_required(VERSION 3.20)
project(ucor_xe VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
add_compile_options(-O3 -Wall -Wextra -Werror)

option(UCOR_XE_REQUIRE_WEB_UI "Require prebuilt static web UI during configure" OFF)
set(UCOR_XE_WEB_BUILD_DIR "${CMAKE_CURRENT_SOURCE_DIR}/web/build" CACHE PATH "Built Web UI directory")
if(UCOR_XE_REQUIRE_WEB_UI AND NOT EXISTS "${UCOR_XE_WEB_BUILD_DIR}/index.html")
    message(FATAL_ERROR "Missing static web UI index.html in ${UCOR_XE_WEB_BUILD_DIR}")
endif()

include(GNUInstallDirs)
find_package(OpenCL REQUIRED)
find_package(nlohmann_json CONFIG REQUIRED)
find_package(PkgConfig REQUIRED)
find_package(Threads REQUIRED)
find_package(CURL 7.85 REQUIRED)
find_package(OpenSSL REQUIRED COMPONENTS Crypto)
find_path(MUPDF_INCLUDE_DIR NAMES mupdf/fitz.h REQUIRED)
find_library(MUPDF_LIBRARY NAMES mupdf REQUIRED)
pkg_check_modules(LEVEL_ZERO REQUIRED IMPORTED_TARGET level-zero>=1.34)
if(DEFINED ENV{UCOR_XE_OCLOC_LIB} AND NOT DEFINED UCOR_XE_OCLOC_LIB)
    set(UCOR_XE_OCLOC_LIB "$ENV{UCOR_XE_OCLOC_LIB}" CACHE FILEPATH "Intel offline compiler library")
endif()
find_library(UCOR_XE_OCLOC_LIB NAMES ocloc)

pkg_check_modules(PCRE2 REQUIRED IMPORTED_TARGET libpcre2-8)
pkg_check_modules(LIBZIP REQUIRED IMPORTED_TARGET libzip)
pkg_search_module(HTTPLIB REQUIRED IMPORTED_TARGET httplib>=0.66.0 cpp-httplib>=0.66.0)

add_library(ucor_xe_core STATIC
    src/ocl_runtime.cpp
    src/kernels.cpp
    src/uocr_loader.cpp
    src/tokenizer.cpp
    src/vision_encoder.cpp
    src/llm_engine.cpp
    src/drafter.cpp
    src/window_manager.cpp
    src/mineru_server.cpp
    src/resource_budget.cpp
    src/result_writer.cpp
)

target_include_directories(ucor_xe_core PUBLIC include PRIVATE "${MUPDF_INCLUDE_DIR}")
if(UCOR_XE_OCLOC_LIB)
    target_compile_definitions(ucor_xe_core PRIVATE UCOR_XE_OCLOC_LIB="${UCOR_XE_OCLOC_LIB}")
endif()
target_link_libraries(ucor_xe_core
    PUBLIC OpenCL::OpenCL nlohmann_json::nlohmann_json
    PRIVATE
        "${MUPDF_LIBRARY}"
        PkgConfig::LEVEL_ZERO
        PkgConfig::PCRE2
        PkgConfig::LIBZIP
        PkgConfig::HTTPLIB
        CURL::libcurl
        OpenSSL::Crypto
        Threads::Threads
        ${CMAKE_DL_LIBS}
)

add_executable(ucor-xe src/main.cpp)
target_link_libraries(ucor-xe PRIVATE ucor_xe_core)
target_compile_definitions(ucor-xe PRIVATE
    UCOR_XE_KERNEL_DIR="${CMAKE_INSTALL_FULL_DATADIR}/ucor-xe/kernels"
    UCOR_XE_WEB_DIR="${CMAKE_INSTALL_FULL_DATADIR}/ucor-xe/web"
)

install(TARGETS ucor-xe RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
install(DIRECTORY kernels/ DESTINATION "${CMAKE_INSTALL_DATADIR}/ucor-xe/kernels")
if(EXISTS "${UCOR_XE_WEB_BUILD_DIR}/index.html")
    install(DIRECTORY "${UCOR_XE_WEB_BUILD_DIR}/" DESTINATION "${CMAKE_INSTALL_DATADIR}/ucor-xe/web")
endif()

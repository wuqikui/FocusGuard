cmake_minimum_required(VERSION 3.21)

# ============================================================
# FocusGuard —— 基于笔记本摄像头的实时专注度监测工作台
#   C++20 + Qt6 Widgets + OpenCV 4.13（MinGW 本地构建）
#
# 目标组织（依赖方向自上而下，由构建系统强制约束）：
#   FocusGuard  可执行应用（ui/ + main.cpp，组合各模块）
#   fg_tests    纯逻辑单元测试（不依赖 GUI 可独立运行）
#   fg_store    会话统计持久化           -> fg_core
#   fg_hpc      性能基准套件             -> fg_common
#   fg_core     管线/线程/状态机/采集/训练 -> fg_vision, fg_ml
#   fg_ml       特征提取/样本库/PCA+SVM   -> fg_common
#   fg_vision   人脸与眼部检测           -> fg_common
#   fg_common   仅提供 src/ 头文件搜索路径（接口库）
# ============================================================
project(FocusGuard VERSION 3.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_AUTOMOC ON)

# 统一告警级别；MSVC 下强制 UTF-8 源码编码
if(MSVC)
    add_compile_options(/utf-8 /W4)
else()
    add_compile_options(-Wall -Wextra -Wpedantic)
endif()

# ------------------------------------------------------------
# OpenCV 定位：默认使用本项目根目录下的 MinGW 本地构建产物
# （build-opencv-dnn/，由 winpack 自带源码针对 MinGW 13 编译而来，
#  与 Qt6 mingw_64 工具链 ABI 完全一致；官方 vc16 预编译包
#  无法被 MinGW 链接，故不作为候选）
# ------------------------------------------------------------
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/build-opencv-dnn/OpenCVConfig.cmake" AND
   (NOT DEFINED CACHE{OpenCV_DIR} OR OpenCV_DIR STREQUAL "${CMAKE_CURRENT_SOURCE_DIR}/opencv-build"))
    set(OpenCV_DIR "${CMAKE_CURRENT_SOURCE_DIR}/build-opencv-dnn" CACHE PATH "OpenCV with DNN" FORCE)
endif()
if(NOT DEFINED CACHE{OpenCV_DIR} AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/opencv-build/OpenCVConfig.cmake")
    set(OpenCV_DIR "${CMAKE_CURRENT_SOURCE_DIR}/opencv-build"
        CACHE PATH "OpenCV MinGW 构建目录（含 OpenCVConfig.cmake）" FORCE)
endif()

find_package(OpenCV REQUIRED
    COMPONENTS core imgproc imgcodecs videoio highgui objdetect ml dnn calib3d)
find_package(Qt6 6.5 REQUIRED COMPONENTS Core Gui Widgets)

message(STATUS "OpenCV ${OpenCV_VERSION} -> ${OpenCV_DIR}")
message(STATUS "Qt ${Qt6_VERSION}")

# ------------------------------------------------------------
# 模块库：目录边界即依赖边界
# ------------------------------------------------------------
add_library(fg_common INTERFACE)
target_include_directories(fg_common INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/src)

add_library(fg_vision STATIC
    src/vision/DeepVision.cpp
    src/vision/FaceTracker.h
    src/vision/FaceTracker.cpp)
target_link_libraries(fg_vision PUBLIC fg_common ${OpenCV_LIBS})

add_library(fg_ml STATIC
    src/ml/FeatureExtractor.h
    src/ml/FeatureExtractor.cpp
    src/ml/SampleStore.h
    src/ml/SampleStore.cpp
    src/ml/FocusClassifier.h
    src/ml/FocusClassifier.cpp)
target_link_libraries(fg_ml PUBLIC fg_common ${OpenCV_LIBS})

add_library(fg_core STATIC
    src/core/PreferencesStore.cpp
    src/core/Behavior.cpp
    src/core/FocusTypes.h
    src/core/FrameQueue.h
    src/core/CaptureWorker.h
    src/core/CaptureWorker.cpp
    src/core/FocusLogic.h
    src/core/FocusLogic.cpp
    src/core/SampleCollector.h
    src/core/SampleCollector.cpp
    src/core/TrainingController.h
    src/core/TrainingController.cpp
    src/core/PreviewRenderer.h
    src/core/PreviewRenderer.cpp
    src/core/FocusPipeline.h
    src/core/FocusPipeline.cpp)
target_link_libraries(fg_core PUBLIC fg_common fg_vision fg_ml
    Qt6::Core Qt6::Gui ${OpenCV_LIBS})

add_library(fg_hpc STATIC
    src/hpc/Benchmarker.h
    src/hpc/Benchmarker.cpp)
target_link_libraries(fg_hpc PUBLIC fg_common Qt6::Core ${OpenCV_LIBS})

add_library(fg_store STATIC
    src/store/StatsStore.h
    src/store/StatsStore.cpp)
target_link_libraries(fg_store PUBLIC fg_core ${OpenCV_LIBS})

# ------------------------------------------------------------
# 应用可执行文件（ui/ 只组合，不含算法）
# ------------------------------------------------------------
add_library(fg_ui STATIC
    src/ui/Settings.cpp
    src/ui/MainWindow.h
    src/ui/MainWindow.cpp
    src/ui/VideoView.h
    src/ui/VideoView.cpp
    src/ui/FocusChart.h
    src/ui/FocusChart.cpp
    src/ui/MonitorTab.h
    src/ui/MonitorTab.cpp
    src/ui/TrainTab.h
    src/ui/TrainTab.cpp
    src/ui/BenchTab.h
    src/ui/BenchTab.cpp
    src/ui/BenchTableModel.h
    src/ui/BenchTableModel.cpp)
target_link_libraries(fg_ui PUBLIC Qt6::Widgets fg_core fg_hpc fg_store)
qt_add_executable(FocusGuard WIN32 src/main.cpp)
target_link_libraries(FocusGuard PRIVATE fg_ui)
add_executable(fg_ui_check tests/ui_check.cpp)
target_link_libraries(fg_ui_check PRIVATE fg_ui)
add_test(NAME fg_ui_check COMMAND fg_ui_check)
set_tests_properties(fg_ui_check PROPERTIES ENVIRONMENT "QT_QPA_PLATFORM=offscreen" TIMEOUT 30)

# ------------------------------------------------------------
# 单元测试：只覆盖无 GUI 依赖的纯逻辑
# 运行：ctest 或直接执行 build/fg_tests.exe
# ------------------------------------------------------------
enable_testing()
add_executable(fg_tests tests/fg_tests.cpp)
target_link_libraries(fg_tests PRIVATE fg_core fg_hpc fg_store)
add_test(NAME fg_tests COMMAND fg_tests)
set_tests_properties(fg_tests PROPERTIES TIMEOUT 120)

# ------------------------------------------------------------
# 运行资源部署（Qt Creator 一键运行的关键）：
#  1. 构建期：把 Haar 级联模型复制到 build/models，
#     应用按“可执行文件同目录 /models”解析，无需环境变量
#  2. 链接后：把 OpenCV 运行时 DLL 复制到各可执行文件目录
#     （Qt 自身 DLL 由 Qt Creator 的运行环境自动注入 PATH）
# ------------------------------------------------------------
set(FG_CASCADE_SRC_DIR
    "${CMAKE_CURRENT_SOURCE_DIR}/../3rdparty/opencv-4.13.0/sources/data/haarcascades"
    CACHE PATH "OpenCV data/haarcascades directory")
set(FG_MODELS_DIR "${CMAKE_BINARY_DIR}/models")

if(EXISTS "${FG_CASCADE_SRC_DIR}/haarcascade_frontalface_alt2.xml" AND EXISTS "${FG_CASCADE_SRC_DIR}/haarcascade_eye.xml")
    file(COPY
        "${FG_CASCADE_SRC_DIR}/haarcascade_frontalface_alt2.xml"
        "${FG_CASCADE_SRC_DIR}/haarcascade_eye.xml"
        DESTINATION "${FG_MODELS_DIR}")
    message(STATUS "Haar 级联模型 -> ${FG_MODELS_DIR}")
else()
    message(WARNING "未找到 Haar 级联源数据：${FG_CASCADE_SRC_DIR}，应用将以降级模式运行")
endif()

if(MSVC)
    set(FG_OPENCV_BIN_DIR "${OpenCV_DIR}/x64/vc16/bin")
else()
    set(FG_OPENCV_BIN_DIR "${OpenCV_DIR}/bin")
endif()

if(WIN32 AND IS_DIRECTORY "${FG_OPENCV_BIN_DIR}")
foreach(_exe FocusGuard fg_tests)
    add_custom_command(TARGET ${_exe} POST_BUILD
        COMMAND ${CMAKE_COMMAND} -E copy_directory
            "${FG_OPENCV_BIN_DIR}" "$<TARGET_FILE_DIR:${_exe}>"
        COMMENT "复制 OpenCV 运行时 DLL 到 ${_exe} 输出目录")
endforeach()
endif()

# Optional offscreen test. No webcam or personal data is required.
set(FG_TEST_PHOTO "" CACHE FILEPATH "Local frontal face photo for the preview test")
if(WIN32 AND TARGET Qt6::QOffscreenIntegrationPlugin)
    add_custom_command(TARGET fg_ui_check POST_BUILD
            COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:fg_ui_check>/platforms"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different
                "$<TARGET_FILE:Qt6::QOffscreenIntegrationPlugin>"
                "$<TARGET_FILE_DIR:fg_ui_check>/platforms/")
endif()
if(FG_TEST_PHOTO)
    add_executable(fg_preview_test tests/train_preview.cpp)
    target_link_libraries(fg_preview_test PRIVATE fg_ui)
    add_test(NAME fg_preview_test COMMAND fg_preview_test "${FG_TEST_PHOTO}")
    set_tests_properties(fg_preview_test PROPERTIES TIMEOUT 30 ENVIRONMENT "QT_QPA_PLATFORM=offscreen")
endif()

foreach(model yunet pfld_landmark ocec_s yolov8n yolov8n-pose)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/models/${model}.onnx")
        configure_file("models/${model}.onnx" "${FG_MODELS_DIR}/${model}.onnx" COPYONLY)
    endif()
endforeach()

add_executable(fg_dnn_check tests/dnn_check.cpp)
target_link_libraries(fg_dnn_check PRIVATE fg_vision)
if(EXISTS "${FG_MODELS_DIR}/yolov8n-pose.onnx")
    add_test(NAME fg_dnn_check COMMAND fg_dnn_check ${FG_TEST_PHOTO})
    set_tests_properties(fg_dnn_check PROPERTIES TIMEOUT 30)
endif()

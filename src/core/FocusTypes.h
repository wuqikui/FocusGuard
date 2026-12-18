#pragma once
// ============================================================
// FocusTypes.h —— 全项目共享的数据类型定义
//
// 该头文件刻意保持“纯标准库 + OpenCV”依赖，不引入 Qt 类型，
// 使 core/vision/ml/hpc 模块可在无 GUI 环境下独立测试。
// UI 层（ui/）负责把这些结构与 QString/QImage 互转。
// ============================================================

#include <chrono>
#include <cstdint>
#include <vector>

#include <opencv2/core.hpp>

namespace fg {

// ------------------------------------------------------------
// 会话内事件种类（疲劳/分心提醒等）
// ------------------------------------------------------------
enum class FocusEvent : int {
    Away = 0,        // 检测不到人脸（疑似离席）
    BackToFocus = 1, // 离席后回到座位
    EyesClosed = 2,  // 闭眼/疲劳持续过久
    Distracted = 3,  // 视线或头姿长时间偏离屏幕
    Yawn = 5,
    Fatigue = 6,
    Phone = 7,
    Posture = 8,
    BreakDue = 4, // 连续工作达到阈值，建议休息
};

// 一条事件记录：时间戳为 epoch 毫秒；detail 为可读数值（如持续秒数）
struct EventRecord {
    FocusEvent type;
    std::int64_t timestampMs;
    double detail;
};

// ------------------------------------------------------------
// 几何特征：由人脸/眼部检测框推导的注意力相关量
// 全部归一化到无符号尺度，便于直接作为机器学习/规则输入
// ------------------------------------------------------------
struct GeomFeatures {
    bool faceValid = false;      // 本帧是否检出人脸
    bool eyesValid = false;      // 本帧是否同时检出双眼
    float eyeAngleDeg = 0.0f;    // 双眼连线相对水平线的滚转角（度）
    float eyeMidX = 0.0f;        // 双眼中点在人脸框内的水平偏移，[-1,1]
    float eyeMidY = 0.0f;        // 双眼中点在人脸框内的垂直偏移（0=眼线基准位置）
    float faceWidthRatio = 0.0f; // 人脸宽 / 帧宽，作为距离的代理量
    float ear = -1, mar = -1, cnn = -1;
    float yaw = 0, pitch = 0, roll = 0;
    bool pose = false;
    std::vector<cv::Point2f> points;
    bool usableEyes = false; // 本帧眼区尺寸和对比度足够，可采集或推理
    std::vector<cv::Rect> eyeRects;
};

// ------------------------------------------------------------
// 单帧综合结果：管线处理完一帧后的全部产出
// ------------------------------------------------------------
struct FrameResult {
    std::int64_t timestampMs = 0;
    bool faceFound = false;
    bool eyesOpen = false;      // 仅 eyeOpenScore >= 0 时有效
    float eyeOpenScore = 0.0f;  // -1 未知，0 闭眼，1 睁眼
    float distractScore = 0.0f; // [0,1] 分心程度（视线偏移+头姿偏转）
    float focusScore = 0.0f;    // [0,100] EMA 平滑后的专注度
    GeomFeatures geom;          // 原始几何特征（UI 叠加显示用）
    cv::Rect faceRect;          // 原始分辨率下的人脸框（无则全零）
};

// ------------------------------------------------------------
// 性能基准的单条结果（hpc 模块产出，UI 表格展示）
// ------------------------------------------------------------
struct BenchResult {
    std::string suite;  // 套件名，如 "GEMM"
    std::string config; // 具体配置，如 "n=1024, 线程=16"
    double ms = 0.0;    // 平均耗时（毫秒）
    std::string extra;  // 附加指标，如 GFLOPS / 加速比
};

// ------------------------------------------------------------
// 小工具：统一使用稳定时钟取 epoch 毫秒时间戳
// ------------------------------------------------------------
inline std::int64_t nowMs() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch())
        .count();
}

} // namespace fg

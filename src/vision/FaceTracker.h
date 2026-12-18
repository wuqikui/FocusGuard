// ============================================================
// FaceTracker.h —— 人脸与眼部检测 + 几何特征提取
//
// 技术选型说明：
//  使用 OpenCV 自带的 Haar 级联（haarcascade_frontalface_alt2 /
//  haarcascade_eye），模型文件随 OpenCV 源码树分发、随构建自动部署，
//  完全离线可用——这是保证“开箱即运行”的关键决策。
//  （DNN 类检测器需要额外下载 ONNX 模型，违背零外部依赖原则。）
//
// 优化策略：
//  1. 工作分辨率降采样：检测在等比缩放后的小图上进行，
//     结果再映射回原坐标，计算量降为约 (480/640)^2 ≈ 56%
//  2. 眼部仅在人脸框上半区检测，缩小搜索窗口
//  3. 仅使用当前帧定位眼区，避免丢脸时采入旧位置的背景。
// ============================================================

#pragma once

#include <opencv2/core.hpp>
#include <opencv2/objdetect.hpp>

#include "core/FocusTypes.h"

namespace fg {

class FaceTracker {
public:
    // 传入两个级联模型的路径；任一加载失败则进入降级模式
    FaceTracker(const std::string& faceCascadePath,
                const std::string& eyeCascadePath);

    // 处理一帧（BGR），返回几何特征与原图坐标系下的人脸框
    // 实现为不可重入，仅在管线线程调用
    GeomFeatures process(const cv::Mat& bgrFrame, cv::Rect& outFaceRect);

    static void locateEyeRegions(const cv::Mat& frame, const cv::Rect& face, GeomFeatures& g);
    bool available() const noexcept { return cascadeOk_; } // 级联是否加载成功

private:
    cv::CascadeClassifier faceCascade_;
    cv::CascadeClassifier eyeCascade_;
    bool cascadeOk_ = false;

};

} // namespace fg

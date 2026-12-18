// ============================================================
// FaceTracker.cpp —— Haar 级联检测与几何特征提取实现
// ============================================================

#include "vision/FaceTracker.h"

#include <algorithm>
#include <cmath>

#include <opencv2/imgproc.hpp>

namespace fg {

namespace {
// 检测在缩放后的“工作图”上进行：宽 480 足够检出 2m 内人脸，
// 且比 640 宽省约 44% 像素计算
constexpr int   kWorkWidth      = 480;
constexpr double kFaceScale     = 1.12;  // 人脸检测金字塔步长（越小越准越慢）
constexpr double kEyeScale      = 1.08;
constexpr int   kFaceMinNeigh   = 5;
constexpr int   kEyeMinNeigh    = 5;
const cv::Size kEyeMinSize{12, 12};      // cv::Size 非 literal 类型，用 const

float clampf(float v, float lo, float hi) {
    return std::clamp(v, lo, hi);
}

// 计算双眼几何特征（输入坐标基于传入的缩放图，faceRect 同系）
GeomFeatures computeGeom(const cv::Rect& face, const cv::Rect& leftEye,
                         const cv::Rect& rightEye, int frameWidth) {
    GeomFeatures g;
    g.faceValid = true;
    g.eyesValid = true;

    // 双眼中心
    const cv::Point2f lc(leftEye.x + leftEye.width  * 0.5f,
                         leftEye.y + leftEye.height * 0.5f);
    const cv::Point2f rc(rightEye.x + rightEye.width  * 0.5f,
                         rightEye.y + rightEye.height * 0.5f);

    // 滚转角：双眼连线与水平线的夹角
    g.eyeAngleDeg = static_cast<float>(
        std::atan2(rc.y - lc.y, rc.x - lc.x) * 180.0 / CV_PI);

    // 双眼中点在人脸框内的相对位置（0.5,0.5 表示正中）
    const cv::Point2f mid = (lc + rc) * 0.5f;
    g.eyeMidX = clampf((mid.x - (face.x + face.width  * 0.5f)) /
                           (face.width  * 0.5f), -1.f, 1.f);
    // 垂直方向以“眼线通常位于脸部 40% 高度”为基准
    g.eyeMidY = clampf((mid.y - (face.y + face.height * 0.40f)) /
                           (face.height * 0.5f), -1.f, 1.f);

    g.faceWidthRatio = face.width / static_cast<float>(frameWidth);
    return g;
}
} // namespace

FaceTracker::FaceTracker(const std::string& faceCascadePath,
                         const std::string& eyeCascadePath) {
    // 级联加载失败不抛异常：进入降级模式，UI 会给出明确提示
    cascadeOk_ = faceCascade_.load(faceCascadePath) &&
                 eyeCascade_.load(eyeCascadePath);
}

GeomFeatures FaceTracker::process(const cv::Mat& bgrFrame, cv::Rect& outFaceRect) {
    outFaceRect = cv::Rect();
    if (!cascadeOk_ || bgrFrame.empty()) {
        return {};
    }
    // ---- 1. 生成工作图（保持纵横比降采样 + 灰度 + 直方图均衡）----
    const double scale = std::min<double>(
        1.0, static_cast<double>(kWorkWidth) / bgrFrame.cols);
    cv::Mat work;
    cv::resize(bgrFrame, work, cv::Size(), scale, scale, cv::INTER_AREA);
    cv::Mat gray;
    cv::cvtColor(work, gray, cv::COLOR_BGR2GRAY);
    // 均衡化显著提升 Haar 在普通室内光照下的召回率；
    // 输出写入独立 Mat，不依赖原地处理的内部实现细节
    cv::Mat eq;
    cv::equalizeHist(gray, eq);
    gray = eq;

    // ---- 2. 全图人脸检测，取最大者（本体用户）----
    std::vector<cv::Rect> faces;
    faceCascade_.detectMultiScale(gray, faces, kFaceScale, kFaceMinNeigh, 0,
                                  cv::Size(60, 60));
    if (faces.empty()) {
        return GeomFeatures{}; // 真正离席
    }
    const cv::Rect faceWork = *std::max_element(
        faces.begin(), faces.end(),
        [](const cv::Rect& a, const cv::Rect& b) { return a.area() < b.area(); });

    // ---- 3. 眼部检测：仅搜索人脸框上半区 ----
    const cv::Rect upper(faceWork.x, faceWork.y + faceWork.height / 10,
                         faceWork.width, faceWork.height * 52 / 100);
    std::vector<cv::Rect> eyes;
    eyeCascade_.detectMultiScale(gray(upper), eyes, kEyeScale, kEyeMinNeigh,
                                 0, kEyeMinSize, {upper.width * 2 / 5, upper.width * 2 / 5});
    GeomFeatures g;
    g.faceValid = true;
    g.faceWidthRatio = float(faceWork.width) / work.cols;
    // 选位置合理且高度相近的一对，仅用于估计头姿。
    float best = 1.f;
    for (const auto& a : eyes) {
        for (const auto& b : eyes) {
            float x = (a.x + a.width * .5f) / upper.width;
            float y = (b.x + b.width * .5f) / upper.width;
            float dy = std::abs(a.y - b.y + (a.height - b.height) * .5f) / faceWork.height;
            if (x >= .48f || y <= .52f || y-x < .23f || y-x > .62f || dy > .15f) continue;
            float cost = std::abs(x-.31f) + std::abs(y-.69f) + dy;
            if (cost < best) {
                best = cost;
                g = computeGeom(faceWork, a + upper.tl(), b + upper.tl(), work.cols);
            }
        }
    }

    // ---- 4. 结果映射回原图坐标 ----
    const double inv = 1.0 / scale;
    outFaceRect = cv::Rect(static_cast<int>(faceWork.x * inv),
                           static_cast<int>(faceWork.y * inv),
                           static_cast<int>(faceWork.width * inv),
                           static_cast<int>(faceWork.height * inv)) &
                  cv::Rect(0, 0, bgrFrame.cols, bgrFrame.rows);
    locateEyeRegions(bgrFrame, outFaceRect, g);
    return g;
}

// 两种标签和推理使用同一裁剪策略，避免模型学到检测框大小而非眼睑形态。
void FaceTracker::locateEyeRegions(const cv::Mat& frame, const cv::Rect& face, GeomFeatures& g) {
    g.eyeRects.clear();
    g.usableEyes = false;
    if (!g.faceValid || face.width < 80 || face.height < 80 ||
        (face & cv::Rect(0, 0, frame.cols, frame.rows)) != face) return;
    for (int left : {15, 53}) {
        cv::Rect roi(face.x + face.width * left / 100, face.y + face.height * 26 / 100,
                     face.width * 32 / 100, face.height * 23 / 100);
        g.eyeRects.push_back(roi);
    }
    for (const auto& roi : g.eyeRects) {
        cv::Scalar mean, dev;
        cv::meanStdDev(frame(roi), mean, dev);
        int channel = frame.channels() == 1 ? 0 : 1;
        if (dev[channel] < 6 || mean[channel] < 18 || mean[channel] > 242) return;
    }
    g.usableEyes = true;
}

} // namespace fg

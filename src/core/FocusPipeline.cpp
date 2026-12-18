// ============================================================
// FocusPipeline.cpp —— 管线编排实现（重构后）
// ============================================================

#include "core/FocusPipeline.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <system_error>
#include <utility>

#include <opencv2/imgproc.hpp>

#include "core/PreviewRenderer.h"

using namespace std::chrono_literals;

namespace fg {

namespace {
// 评分权重：睁眼贡献过半，其余由“视线居中 + 头姿端正”构成
constexpr float kW_eyes          = 0.55f;
constexpr float kW_attention     = 0.45f;
constexpr float kDistractMaxX    = 0.60f;  // 眼中点水平偏移的分心饱和点
constexpr float kDistractMaxY    = 0.60f;
constexpr float kDistractMaxAngle = 25.0f; // 滚转角分心饱和点（度）
constexpr int   kPreviewIntervalMs = 50;   // UI 预览节流（≈20fps）
} // namespace

FocusPipeline::FocusPipeline(const std::string& cascadeDir, QObject* parent)
    : QObject(parent),
      tracker_(cascadeDir + "/haarcascade_frontalface_alt2.xml",
               cascadeDir + "/haarcascade_eye.xml"),
      cascadeDir_(cascadeDir) {
    // 尝试加载上次训练好的模型：有则直接进入智能模式；
    // 首次使用尚无模型属正常情况，先检查存在性避免 OpenCV 打印报错
    const std::string modelPath = cascadeDir + "/focus_model_v2.yml";
    std::error_code ec;
    if (std::filesystem::exists(modelPath, ec)) {
        classifier_.load(modelPath);
    }

    // 子组件信号统一经本类转发，保持对外信号面稳定
    connect(&collector_, &SampleCollector::samplesChanged,
            this, &FocusPipeline::samplesChanged);
    connect(&trainer_, &TrainingController::trainFinished,
            this, &FocusPipeline::trainFinished);
}

FocusPipeline::~FocusPipeline() {
    stop();
}

void FocusPipeline::start(int cameraIndex, bool previewOnly) {
    if (running_.exchange(true)) {
        return;
    }
    previewOnly_ = previewOnly;
    captureFps_ = inferFps_ = 0;
    if (!previewOnly_) logic_.reset();
    capture_ = std::make_unique<CaptureWorker>(
        queue_, cameraIndex, [this](const std::string& msg) {
            emit cameraError(QString::fromStdString(msg));
        });
    capture_->start();
    worker_ = std::jthread([this](std::stop_token st) { run(std::move(st)); });
}

void FocusPipeline::stop() {
    if (!running_.exchange(false)) {
        return;
    }
    setCaptureMode(0);
    if (worker_.joinable()) {
        worker_.request_stop();
        worker_.join();
    }
    if (capture_) {
        capture_->stop();
        capture_.reset();
    }
}

void FocusPipeline::trainAsync() {
    // 传快照副本给训练线程：采集线程继续入库也不会与训练产生竞争
    trainer_.trainAsync(collector_.featuresSnapshot(),
                        collector_.labelsSnapshot(),
                        classifier_,
                        cascadeDir_ + "/focus_model_v2.yml");
}

// ------------------------- 单帧判定 -------------------------

FocusPipeline::EyeState
FocusPipeline::decideEyeState(const cv::Mat& frame, const GeomFeatures& geom) const {
    if (!geom.usableEyes || geom.eyeRects.size() != 2 || !classifier_.isTrained()) {
        return {true, -1.f};
    }
    int left = 0, right = 0;
    if (!classifier_.predict(extractor_.extract(frame(geom.eyeRects[0])), left) ||
        !classifier_.predict(extractor_.extract(frame(geom.eyeRects[1])), right) ||
        left != right) return {true, -1.f};
    return {left == 0, left == 0 ? 1.f : 0.f};
}

float FocusPipeline::computeDistract(const GeomFeatures& geom) {
    if (!geom.faceValid || !geom.eyesValid) {
        return 0.0f;
    }
    const float distract = std::max({
        std::abs(geom.eyeMidX) / kDistractMaxX,
        std::abs(geom.eyeMidY) / kDistractMaxY,
        std::abs(geom.eyeAngleDeg) / kDistractMaxAngle});
    return std::clamp(distract, 0.0f, 1.0f);
}

// ------------------------- 管线线程 -------------------------

void FocusPipeline::run(std::stop_token st) try {
    std::int64_t lastCollect = 0;
    int  inferCount = 0;
    auto fpsWindow  = std::chrono::steady_clock::now();

    while (!st.stop_requested()) {
        FrameQueue::FramePtr frame = queue_.pop(st);
        if (!frame) {
            break; // 停机或队列被清空
        }
        const std::int64_t tMs = nowMs();

        // ---- 1. 视觉检测 ----
        cv::Rect faceRect;
        const GeomFeatures geom = tracker_.process(*frame, faceRect);

        // ---- 2. 判定与评分 ----
        const EyeState eyes = previewOnly_ ? EyeState{true, -1.f} : decideEyeState(*frame, geom);
        const float distract = computeDistract(geom);
        const bool scored = eyes.score >= 0 && (geom.eyesValid || !eyes.open);
        if (previewOnly_) {
            if (tMs - lastCollect >= 150 && geom.usableEyes && collector_.mode()) {
                collector_.collect(geom, *frame, extractor_);
                lastCollect = tMs;
            }
        } else {
            const float raw = !scored ? -1.f : !eyes.open ? 0.f :
                (kW_eyes + kW_attention * (1.f - distract)) * 100.f;
            logic_.onSample(tMs, geom.faceValid, eyes.open, distract, raw);
            for (const EventRecord& e : logic_.drainEvents()) {
                emit eventRaised(static_cast<int>(e.type), e.timestampMs, e.detail);
            }
        }

        // ---- 5. FPS 统计 ----
        ++inferCount;
        const auto now = std::chrono::steady_clock::now();
        const double secs = std::chrono::duration<double>(now - fpsWindow).count();
        if (secs >= 1.0) {
            inferFps_.store(inferCount / secs, std::memory_order_relaxed);
            captureFps_.store(capture_ ? capture_->captureFps() : 0.0,
                              std::memory_order_relaxed);
            inferCount = 0;
            fpsWindow = now;
        }

        // ---- 6. 节流预览帧 ----
        if (tMs - lastPreviewMs_ >= kPreviewIntervalMs) {
            lastPreviewMs_ = tMs;
            FrameResult r;
            r.timestampMs = tMs;
            r.faceFound = geom.faceValid;
            r.eyesOpen = eyes.open;
            r.eyeOpenScore = eyes.score;
            r.distractScore = distract;
            QString state;
            if (!geom.faceValid) state = "未检测到人脸 · 请正对镜头";
            else if (geom.eyeRects.empty()) state = "人脸太小 · 请靠近镜头";
            else if (!geom.usableEyes) state = "眼区对比度不足 · 请调整光线或遮挡";
            else if (previewOnly_) state = "眼区可采集 · 确认两框覆盖眼睛";
            else if (!modelTrained()) state = "未训练 · 请到「样本与训练」启用闭眼检测";
            else if (eyes.score < 0) state = "眼态未知 · 双眼判断不一致";
            else state = eyes.open ? "模型判断 · 睁眼" : "模型判断 · 闭眼";
            if (!previewOnly_ && geom.faceValid)
                state += !geom.eyesValid ? "  |  头姿未知" :
                    distract >= .5f ? "  |  头姿偏移" : "  |  头姿正常";
            emit diagnostics(state, geom.usableEyes);
            r.focusScore = scored ? logic_.focusScore() : -1.f;
            r.geom = geom;
            r.faceRect = faceRect;
            emit previewReady(PreviewRenderer::render(*frame, r),
                              geom.faceValid, eyes.open, r.focusScore);
        }
    }
} catch (const cv::Exception& e) {
    emit cameraError(QString("画面分析异常：%1").arg(e.what()));
}

} // namespace fg

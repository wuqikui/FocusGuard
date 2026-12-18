// ============================================================
// FocusPipeline.cpp —— 管线编排实现（重构后）
// ============================================================

#include "core/FocusPipeline.h"

#include <algorithm>
#include "core/PreferencesStore.h"
#include <chrono>
#include <filesystem>
#include <system_error>
#include <utility>

#include <opencv2/imgproc.hpp>

#include "core/PreviewRenderer.h"

using namespace std::chrono_literals;

namespace fg {

namespace {
constexpr int kPreviewIntervalMs = 50; // UI 预览节流（≈20fps）
} // namespace

FocusPipeline::FocusPipeline(const std::string& cascadeDir, QObject* parent)
    : QObject(parent), deep_(cascadeDir),
      tracker_(cascadeDir + "/haarcascade_frontalface_alt2.xml", cascadeDir + "/haarcascade_eye.xml"),
      cascadeDir_(cascadeDir) {
    options_ = loadPreferences();
    // 尝试加载上次训练好的模型：有则直接进入智能模式；
    // 首次使用尚无模型属正常情况，先检查存在性避免 OpenCV 打印报错
    const std::string modelPath = cascadeDir + "/focus_model_v3.yml";
    std::error_code ec;
    if (std::filesystem::exists(modelPath, ec)) {
        classifier_.load(modelPath);
    }

    // 子组件信号统一经本类转发，保持对外信号面稳定
    connect(&collector_, &SampleCollector::samplesChanged, this, &FocusPipeline::samplesChanged);
    connect(&trainer_, &TrainingController::trainFinished, this, &FocusPipeline::trainFinished);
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
    queue_.clear();
    if (!previewOnly_)
        logic_.reset();
    capture_ = std::make_unique<CaptureWorker>(queue_, cameraIndex, [this](const std::string& msg) {
        emit cameraError(QString::fromStdString(msg));
    });
    try {
        capture_->start();
        worker_ = std::jthread([this](std::stop_token st) { run(std::move(st)); });
    } catch (const std::system_error& e) {
        stop();
        emit cameraError(QString("无法创建工作线程：%1").arg(e.what()));
    }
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
    deep_.reset();
}

void FocusPipeline::trainAsync() {
    // 传快照副本给训练线程：采集线程继续入库也不会与训练产生竞争
    auto [features, labels] = collector_.snapshot();
    trainer_.trainAsync(std::move(features), std::move(labels), classifier_,
                        cascadeDir_ + "/focus_model_v3.yml");
}

void FocusPipeline::configure(const Preferences& p) {
    {
        std::lock_guard lock(optionMutex_);
        options_ = p;
    }
    savePreferences(p);
}

int FocusPipeline::personalEye(const cv::Mat& frame, const GeomFeatures& g) const {
    if (!g.usableEyes || !modelTrained() || g.eyeRects.size() != 2)
        return -1;
    int a, b;
    if (!classifier_.predict(extractor_.extract(frame(g.eyeRects[0])), a) ||
        !classifier_.predict(extractor_.extract(frame(g.eyeRects[1])), b) || a != b)
        return -1;
    return 1 - a;
}

// ------------------------- 管线线程 -------------------------

void FocusPipeline::run(std::stop_token st) try {
    std::int64_t lastCollect = 0;
    Behavior behavior;
    deep_.reset();
    int inferCount = 0;
    auto fpsWindow = std::chrono::steady_clock::now();

    while (!st.stop_requested()) {
        FrameQueue::FramePtr frame = queue_.pop(st);
        if (!frame) {
            break; // 停机或队列被清空
        }
        const std::int64_t tMs = nowMs();

        // ---- 1. 视觉检测 ----
        cv::Rect faceRect;
        auto geom =
            deep_.available() ? deep_.detect(*frame, faceRect) : tracker_.process(*frame, faceRect);
        auto p = options();
        Scene scene;
        Trends stats;
        Observation obs;
        if (previewOnly_) {
            if (geom.usableEyes && geom.pose && geom.ear > 0)
                emit calibrationFrame(geom.ear, geom.pitch, geom.yaw, geom.roll, geom.faceWidthRatio);
            if (tMs - lastCollect >= 150 && geom.usableEyes && collector_.mode()) {
                collector_.collect(geom, *frame, extractor_);
                lastCollect = tMs;
            }
        } else {
            scene = deep_.update(*frame, faceRect, tMs, p.phone && deep_.phones(),
                                 p.posture && deep_.posture());
            obs = Behavior::fuse(geom, p, p.personal ? personalEye(*frame, geom) : -1);
            stats = behavior.step(tMs, obs, geom, scene, p);
            float raw = obs.eye < 0 ? -1.f : obs.eye == 0 ? 0.f : 100.f - 45.f * obs.distract;
            logic_.onSample(tMs, geom.faceValid, obs.eye != 0, obs.distract, raw, p.awayMs, p.eyesMs,
                            p.distractMs, p.breakMin, p.cooldown);
            auto events = logic_.drainEvents();
            events.insert(events.end(), stats.events.begin(), stats.events.end());
            for (const auto& e : events)
                emit eventRaised(static_cast<int>(e.type), e.timestampMs, e.detail);
        }

        // ---- 5. FPS 统计 ----
        ++inferCount;
        const auto now = std::chrono::steady_clock::now();
        const double secs = std::chrono::duration<double>(now - fpsWindow).count();
        if (secs >= 1.0) {
            inferFps_.store(inferCount / secs, std::memory_order_relaxed);
            captureFps_.store(capture_ ? capture_->captureFps() : 0.0, std::memory_order_relaxed);
            inferCount = 0;
            fpsWindow = now;
        }

        // ---- 6. 节流预览帧 ----
        if (tMs - lastPreviewMs_ >= kPreviewIntervalMs) {
            lastPreviewMs_ = tMs;
            FrameResult r;
            r.timestampMs = tMs;
            r.faceFound = geom.faceValid;
            r.eyesOpen = obs.eye != 0;
            r.eyeOpenScore = obs.eye;
            r.distractScore = obs.distract;
            QString state;
            if (!geom.faceValid)
                state = "未检测到人脸 · 请正对镜头";
            else if (!geom.usableEyes)
                state = "眼区不清晰 · 请靠近镜头、正视并补光";
            else if (previewOnly_)
                state = "眼区可采集 · 请确认两框覆盖眼睛";
            else if (obs.eye < 0)
                state = "眼态不确定 · 暂停评分";
            else
                state = obs.eye ? "已检测到人脸   /   睁眼" : "已检测到人脸   /   闭眼";
            if (!previewOnly_) {
                if (geom.pose)
                    state += obs.distract >= .5f ? "   /   头姿偏移"
                             : obs.lookingDown   ? "   /   低头"
                                                 : "   /   头姿平稳";
                auto percent = stats.perclos < 0
                                   ? QString("采集中 %1 / 15 秒").arg(int(stats.validSeconds))
                                   : QString("%1%").arg(stats.perclos, 0, 'f', 1);
                QString eye = QString("闭眼占比 %1    眨眼 %2 次    疑似哈欠 %3 次")
                                  .arg(percent)
                                  .arg(stats.blinks)
                                  .arg(stats.yawns);
                eye += "\n嘴部开合  ";
                if (geom.mar < 0)
                    eye += "未定位";
                else {
                    eye += QString::number(geom.mar, 'f', 2) + "    ";
                    if (stats.mouthMs >= Trends::yawnMs)
                        eye += "本次已计入";
                    else if (stats.mouthMs > 0)
                        eye += QString("张口 %1 / 1.2 秒").arg(stats.mouthMs / 1000., 0, 'f', 1);
                    else
                        eye += "达到 0.38 开始计时";
                }
                QString pose = geom.pose ? QString("转头 %1°    俯仰 %2°    歪头 %3°")
                                               .arg(qRound(geom.yaw - p.yaw))
                                               .arg(qRound(geom.pitch - p.pitch))
                                               .arg(qRound(geom.roll - p.roll))
                                         : QString("头姿暂不可用");
                QString context = !p.phone              ? "手机关闭"
                                  : !deep_.phones()     ? "手机模型缺失"
                                  : !scene.phoneChecked ? "手机待检测"
                                  : scene.phone.empty() ? "未见近处手机"
                                                        : "脸旁有手机";
                context += "    /    ";
                context += !p.posture         ? "坐姿关闭"
                           : !deep_.posture() ? "坐姿模型缺失"
                           : !scene.shoulders ? "双肩未入镜"
                           : scene.tilt > 14  ? "双肩倾斜"
                                              : "双肩平稳";
                if (p.width > 0 && geom.faceWidthRatio > p.width * 1.35f)
                    context += "    ·  请坐远一点";
                if (!geom.faceValid) {
                    pose = "头姿待检测";
                    context = "等待重新入镜";
                }
                QString level = !geom.faceValid                      ? "暂无人脸"
                                : stats.tired                        ? "建议休息"
                                : stats.perclos < 0                  ? "观察中"
                                : stats.perclos >= 15 || stats.yawns ? "留意疲劳"
                                                                     : "平稳";
                emit trends(
                    eye, pose, context,
                    QString("疲劳趋势  %1     ·     平均眨眼 %2")
                        .arg(level, stats.blinks ? QString("%1 ms").arg(stats.blinkMs) : QString("—")));
            }
            emit diagnostics(state, geom.usableEyes);
            r.focusScore = obs.eye >= 0 ? logic_.focusScore() : -1.f;
            r.geom = geom;
            r.faceRect = faceRect;
            if (!previewOnly_ && !p.marks) {
                r.geom.points.clear();
                r.geom.eyeRects.clear();
            }
            auto image = PreviewRenderer::render(*frame, r);
            if (p.marks && !previewOnly_) {
                cv::Mat rgb(image.height(), image.width(), CV_8UC3, image.bits(), image.bytesPerLine());
                if (scene.shoulders)
                    cv::line(rgb, scene.left, scene.right, {40, 210, 210}, 2);
                if (!scene.phone.empty())
                    cv::rectangle(rgb, scene.phone, {250, 180, 50}, 2);
            }
            emit previewReady(image, geom.faceValid, r.eyesOpen, r.focusScore);
        }
    }
} catch (const std::exception& e) {
    emit cameraError(QString("画面分析异常：%1").arg(e.what()));
}

} // namespace fg

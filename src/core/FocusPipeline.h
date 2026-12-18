// ============================================================
// FocusPipeline.h —— 实时分析管线（重构后：只做管线编排）
//
// 职责边界（重构后）：
//   本类    ：线程编排与帧流转（采集 -> 检测 -> 判定 -> 评分 -> 事件）
//   SampleCollector    样本采集入库
//   TrainingController 后台训练与模型持久化
//   PreviewRenderer    预览帧叠加绘制（纯函数）
//   FocusLogic         评分平滑与事件状态机
//
// 线程模型（三速率解耦）：
//   采集线程 ~30fps  : CaptureWorker（jthread），只负责读帧入队
//   管线线程 全速    : 本类的 run() 循环，检测+判定+评分
//   UI 线程  ~20fps  : previewReady 信号经 Qt 队列连接节流送达
//
// Qt 集成方式：本对象驻留 UI 线程，信号由工作线程发出——
// Qt 跨线程信号自动按 QueuedConnection 投递到接收者线程。
// ============================================================

#pragma once

#include <atomic>
#include <memory>
#include <string>
#include <thread>

#include <QObject>
#include <QImage>

#include "core/CaptureWorker.h"
#include "core/Behavior.h"
#include "core/FrameQueue.h"
#include "core/FocusLogic.h"
#include "core/FocusTypes.h"
#include "core/SampleCollector.h"
#include "core/TrainingController.h"
#include "ml/FocusClassifier.h"
#include "ml/FeatureExtractor.h"
#include "vision/FaceTracker.h"

namespace fg {

class FocusPipeline : public QObject {
    Q_OBJECT
  public:
    // cascadeDir: 级联模型目录（含 frontalface_alt2.xml 与 eye.xml）
    explicit FocusPipeline(const std::string& cascadeDir, QObject* parent = nullptr);
    ~FocusPipeline() override;

    FocusPipeline(const FocusPipeline&) = delete;
    FocusPipeline& operator=(const FocusPipeline&) = delete;

    // ---- 生命周期 ----
    void start(int cameraIndex, bool previewOnly = false);
    bool previewOnly() const { return previewOnly_; }
    void stop();
    bool isRunning() const noexcept { return running_.load(); }
    bool trackerAvailable() const noexcept { return deep_.available() || tracker_.available(); }

    Preferences options() const {
        std::lock_guard lock(optionMutex_);
        return options_;
    }
    void configure(const Preferences& p);
    const DeepVision& models() const { return deep_; }

    // ---- 样本采集（委托 SampleCollector）----
    void setCaptureMode(int mode) { collector_.setMode(mode); }
    int sampleCount(int label) const { return collector_.countOf(label); }
    void clearSamples() { collector_.clear(); }
    bool saveSamples(const std::string& path) const { return collector_.save(path); }
    bool loadSamples(const std::string& path) { return collector_.load(path); }

    // ---- 训练（委托 TrainingController）----
    void trainAsync(); // 后台训练，结果经信号返回
    bool isTraining() const noexcept { return trainer_.isTraining(); }
    bool saveModel(const std::string& path) const { return classifier_.save(path); }
    bool loadModel(const std::string& path) { return classifier_.load(path); }
    bool modelTrained() const noexcept { return classifier_.isTrained(); }

    // ---- UI 状态查询（线程安全，内部转发 FocusLogic / FPS 统计）----
    float focusScore() const { return logic_.focusScore(); }
    bool isAway() const { return logic_.isAway(); }
    std::int64_t continuousWorkMs(std::int64_t nowMs) const { return logic_.continuousWorkMs(nowMs); }
    std::vector<FocusLogic::SeriesPoint> series(std::int64_t lastMs) const {
        return logic_.series(lastMs);
    }
    std::vector<FocusLogic::MinuteStat> minuteSeries() const { return logic_.minuteSeries(); }

    double captureFps() const noexcept { return captureFps_.load(std::memory_order_relaxed); }
    double inferFps() const noexcept { return inferFps_.load(std::memory_order_relaxed); }

  signals:
    void trends(QString eyes, QString pose, QString scene, QString fatigue);
    void calibrationFrame(float ear, float pitch, float yaw, float roll, float width);
    void diagnostics(const QString& status, bool ready);
    void previewReady(const QImage& frame, bool faceFound, bool eyesOpen, float focusScore);
    void eventRaised(int eventType, qint64 timestampMs, double detail);
    void cameraError(const QString& message);
    void samplesChanged(int openCount, int closedCount);
    void trainFinished(bool ok, const QString& message, double accuracy, int pcaDims);

  private:
    void run(std::stop_token st);
    int personalEye(const cv::Mat&, const GeomFeatures&) const;
    DeepVision deep_;
    mutable std::mutex optionMutex_;
    Preferences options_;

    // ---- 成员顺序即生命周期契约（后声明者先析构）----
    FrameQueue queue_{1}; // 有界队列：满时丢最旧帧
    FaceTracker tracker_;
    FeatureExtractor extractor_;
    FocusClassifier classifier_; // 须晚于 trainer_ 析构（训练线程引用它）
    SampleCollector collector_;
    TrainingController trainer_;
    FocusLogic logic_;

    std::unique_ptr<CaptureWorker> capture_;
    std::jthread worker_;
    bool previewOnly_ = false;
    std::atomic_bool running_{false};
    std::atomic<double> captureFps_{0.0};
    std::atomic<double> inferFps_{0.0};

    std::string cascadeDir_;
    std::int64_t lastPreviewMs_ = 0; // 仅在管线线程访问，无需原子
};

} // namespace fg

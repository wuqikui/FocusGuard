// ============================================================
// TrainingController.h —— 模型训练线程管理
//
// 从 FocusPipeline 拆出的单一职责组件：
//   只负责“把训练放到后台线程跑完并回报结果”，
//   不关心数据来源与模型用途。
//
// 生命周期契约：
//   trainAsync 传入的 FocusClassifier 引用必须比本对象活得久。
//   FocusPipeline 中通过成员声明顺序保证这一点
//   （classifier_ 声明在 trainer_ 之前 → 后析构）。
// ============================================================

#pragma once

#include <atomic>
#include <string>
#include <thread>

#include <QObject>
#include <QString>

#include "ml/FocusClassifier.h"

namespace fg {

class TrainingController : public QObject {
    Q_OBJECT
public:
    explicit TrainingController(QObject* parent = nullptr);
    ~TrainingController() override;

    TrainingController(const TrainingController&) = delete;
    TrainingController& operator=(const TrainingController&) = delete;

    bool isTraining() const noexcept { return training_.load(); }

    // 后台训练：特征/标签为调用方提供的快照副本（内部不共享），
    // 训练成功后由本控制器持久化模型到 modelPath
    void trainAsync(cv::Mat features, cv::Mat labels,
                    FocusClassifier& classifier, std::string modelPath);

signals:
    // 由训练线程发出，Qt 自动队列投递到 UI 线程
    void trainFinished(bool ok, const QString& message, double accuracy,
                       int pcaDims);

private:
    void runTrain(cv::Mat features, cv::Mat labels,
                  FocusClassifier* classifier, std::string modelPath);

    std::jthread thread_;
    std::atomic_bool training_{false};
};

} // namespace fg

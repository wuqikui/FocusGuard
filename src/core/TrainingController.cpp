// ============================================================
// TrainingController.cpp —— 训练线程管理实现
// ============================================================

#include "core/TrainingController.h"

namespace fg {

TrainingController::TrainingController(QObject* parent) : QObject(parent) {}

TrainingController::~TrainingController() {
    if (thread_.joinable()) {
        thread_.join(); // 训练是一次性计算，自然结束即可，无需请求停止
    }
}

void TrainingController::trainAsync(cv::Mat features, cv::Mat labels,
                                    FocusClassifier& classifier,
                                    std::string modelPath) {
    if (training_.exchange(true)) {
        return; // 已在训练，幂等保护
    }
    if (thread_.joinable()) {
        thread_.join();
    }
    thread_ = std::jthread([this, features = std::move(features),
                            labels = std::move(labels), &classifier,
                            path = std::move(modelPath)]() mutable {
        try {
            runTrain(std::move(features), std::move(labels), &classifier, std::move(path));
        } catch (const std::exception& e) {
            training_.store(false);
            emit trainFinished(false, QString("训练或保存异常：%1").arg(e.what()), 0, 0);
        }
    });
}

void TrainingController::runTrain(cv::Mat features, cv::Mat labels,
                                  FocusClassifier* classifier,
                                  std::string modelPath) {
    const auto rep = classifier->train(features, labels);
    bool saved = false;
    QString msg = QString::fromStdString(rep.message);
    if (rep.ok) {
        // 训练成功即持久化，下次启动自动生效
        saved = classifier->save(modelPath);
        msg += QString("：准确率 %1%（训练 %2 / 验证 %3 条，PCA %4 维）%5")
                   .arg(rep.accuracy * 100, 0, 'f', 1)
                   .arg(rep.trainSamples)
                   .arg(rep.testSamples)
                   .arg(rep.pcaDims)
                   .arg(saved ? "，模型已保存" : "（模型保存失败）");
    }
    training_.store(false);
    emit trainFinished(rep.ok, msg, rep.accuracy, rep.pcaDims);
}

} // namespace fg

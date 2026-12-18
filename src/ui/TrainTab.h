// ============================================================
// TrainTab.h —— 机器学习训练页
//
// 完整闭环操作入口：
//   1. 对着摄像头睁眼/闭眼，分别按住对应按钮采集样本
//   2. 点击训练：PCA 降维 + SVM 训练（后台线程），显示留出集准确率
//   3. 模型自动持久化，监测页实时推理立即生效
// ============================================================

#pragma once

#include <QTimer>
#include <array>
#include <QElapsedTimer>
#include <QLabel>
#include <QPushButton>
#include <QWidget>

#include "core/FocusPipeline.h"

namespace fg {

class TrainTab : public QWidget {
    Q_OBJECT
  public:
    explicit TrainTab(FocusPipeline& pipe, QWidget* parent = nullptr);

    void closePreview();
  signals:
    void stopMonitoring();
  private slots:
    void onCaptureToggled(); // 两个采集按钮互斥
    void onTrainClicked();
    void onSamplesChanged(int openN, int closedN);
    void onTrainFinished(bool ok, const QString& msg, double accuracy, int pcaDims);
    void onClearSamples();
    void onLoadSamples();
    void onSaveSamples();

  private:
    void updateCounts();
    void finishBatch(bool completed);
    void calibrate();
    void endCalibration(bool save);
    void calibrationTick();
    QTimer guide_;
    QElapsedTimer guideTime_;
    std::array<std::vector<std::array<float, 5>>, 5> readings_;
    QPushButton* calibrateBtn_;
    QPushButton* resetBtn_;
    QLabel* guideLabel_;
    int phase_ = -1;
    QTimer timer_;
    QElapsedTimer elapsed_;
    int mode_ = 0;
    int before_ = 0;
    bool ready_ = false;
    QPushButton* previewBtn_;
    QLabel* preview_;
    QLabel* status_;
    QString dataDir() const; // 样本文件所在目录

    FocusPipeline& pipe_;
    QPushButton* openBtn_;
    QPushButton* closedBtn_;
    QPushButton* clearBtn_;
    QPushButton* loadBtn_;
    QPushButton* saveBtn_;
    QPushButton* trainBtn_;
    QLabel* countsLabel_;
    QLabel* resultLabel_;
    QLabel* hintLabel_;
};

} // namespace fg

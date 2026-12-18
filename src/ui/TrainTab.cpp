// ============================================================
// TrainTab.cpp —— 训练页实现
// ============================================================

#include "ui/TrainTab.h"

#include <QCoreApplication>
#include <QFileDialog>
#include <QHBoxLayout>
#include <QHeaderView>
#include <QVBoxLayout>

#include <QApplication>
#include <QDir>
#include <QMessageBox>
#include <algorithm>
#include <cmath>

namespace fg {

namespace {
constexpr int kMinPerClass = SampleStore::kMinPerClass; // 24 条/类
} // namespace

TrainTab::TrainTab(FocusPipeline& pipe, QWidget* parent) : QWidget(parent), pipe_(pipe) {
    // ---------------- 控件 ----------------
    openBtn_ = new QPushButton(QStringLiteral("采集睁眼样本"), this);
    closedBtn_ = new QPushButton(QStringLiteral("采集闭眼样本"), this);
    clearBtn_ = new QPushButton(QStringLiteral("清空样本"), this);
    loadBtn_ = new QPushButton(QStringLiteral("载入样本…"), this);
    saveBtn_ = new QPushButton(QStringLiteral("保存样本…"), this);
    trainBtn_ = new QPushButton(QStringLiteral("训练模型 (PCA + SVM)"), this);

    countsLabel_ = new QLabel(this);
    resultLabel_ = new QLabel(this);
    resultLabel_->setWordWrap(true);
    hintLabel_ = new QLabel(
        "预训练模型可直接使用。若眼态误判较多，可额外训练个人模型。\n"
        "点击睁眼或闭眼后保持对应状态 5 秒，含准备 2 秒。结束时有提示音，每个有效帧增加两条。",
        this);
    hintLabel_->setWordWrap(true);
    previewBtn_ = new QPushButton("开启训练预览（结束当前监测）", this);
    previewBtn_->setObjectName("primary");
    previewBtn_->setCheckable(true);
    previewBtn_->setEnabled(pipe_.trackerAvailable());
    preview_ = new QLabel("请先开启训练预览", this);
    preview_->setAlignment(Qt::AlignCenter);
    preview_->setMinimumSize(320, 240);
    preview_->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Ignored);
    preview_->setStyleSheet("background:#111c2c; color:#cadbe9; border-radius:10px");
    status_ = new QLabel(
        pipe_.trackerAvailable() ? "预览未启动" : "缺少级联文件，请检查程序目录下的 models", this);
    status_->setWordWrap(true);
    openBtn_->setCheckable(true);
    closedBtn_->setCheckable(true);
    auto* left = new QVBoxLayout;
    left->addWidget(preview_, 1);
    left->addWidget(status_);
    left->addWidget(previewBtn_);
    auto* right = new QVBoxLayout;
    right->setSpacing(10);
    right->addWidget(new QLabel("<h3>个人校准</h3>", this));
    guideLabel_ = new QLabel(this);
    guideLabel_->setStyleSheet("background:#15475a;color:white;padding:12px;border-radius:8px;");
    guideLabel_->setWordWrap(true);
    guideLabel_->setText(pipe_.options().width > 0
                             ? "已使用个人基准 · 更换坐姿或摄像头后可重新校准"
                             : "先开启左侧预览。按提示正视、转头、低头和闭眼，约 25 秒。");
    right->addWidget(guideLabel_);
    auto* guideRow = new QHBoxLayout;
    calibrateBtn_ = new QPushButton("开始校准", this);
    resetBtn_ = new QPushButton("恢复默认基准", this);
    guideRow->addWidget(calibrateBtn_);
    guideRow->addWidget(resetBtn_);
    right->addLayout(guideRow);
    connect(calibrateBtn_, &QPushButton::clicked, this, &TrainTab::calibrate);
    connect(resetBtn_, &QPushButton::clicked, this, [this] {
        auto p = pipe_.options();
        Preferences defaults;
        p.open = defaults.open;
        p.closed = defaults.closed;
        p.pitch = p.yaw = p.roll = p.width = 0;
        p.turn = defaults.turn;
        p.down = defaults.down;
        pipe_.configure(p);
        guideLabel_->setText("已恢复默认眼态和头姿基准");
        updateCounts();
    });
    connect(&guide_, &QTimer::timeout, this, &TrainTab::calibrationTick);
    connect(&pipe_, &FocusPipeline::calibrationFrame, this,
            [this](float ear, float pitch, float yaw, float roll, float width) {
                if (phase_ < 0 || guideTime_.elapsed() < 1800 || guideTime_.elapsed() > 5000)
                    return;
                readings_[phase_].push_back({ear, pitch, yaw, roll, width});
            });
    right->addWidget(new QLabel("<h3>眼态训练 · 可选</h3>", this));
    right->addWidget(hintLabel_);
    right->addWidget(countsLabel_);
    auto* buttons = new QHBoxLayout;
    buttons->addWidget(openBtn_);
    buttons->addWidget(closedBtn_);
    right->addLayout(buttons);
    right->addWidget(trainBtn_);
    right->addWidget(resultLabel_);
    right->addStretch();
    auto* files = new QHBoxLayout;
    for (auto* b : {loadBtn_, saveBtn_, clearBtn_})
        files->addWidget(b);
    right->addLayout(files);
    auto* layout = new QHBoxLayout(this);
    layout->setSpacing(24);
    layout->addLayout(left, 3);
    layout->addLayout(right, 2);

    connect(previewBtn_, &QPushButton::toggled, this, [this](bool on) {
        ready_ = false;
        if (on) {
            emit stopMonitoring();
            previewBtn_->setText("关闭训练预览");
            status_->setText("正在打开摄像头…");
            pipe_.start(0, true);
        } else {
            if (phase_ >= 0)
                endCalibration(false);
            finishBatch(false);
            pipe_.stop();
            preview_->setText("请先开启训练预览");
            status_->setText("预览已关闭");
            previewBtn_->setText("开启训练预览（结束当前监测）");
        }
        updateCounts();
    });
    connect(&pipe_, &FocusPipeline::cameraError, this, [this](const QString& error) {
        if (!previewBtn_->isChecked())
            return;
        closePreview();
        status_->setText(error);
    });
    connect(&pipe_, &FocusPipeline::previewReady, this, [this](const QImage& img) {
        if (previewBtn_->isChecked())
            preview_->setPixmap(QPixmap::fromImage(img).scaled(preview_->size(), Qt::KeepAspectRatio,
                                                               Qt::FastTransformation));
    });
    connect(&pipe_, &FocusPipeline::diagnostics, this, [this](const QString& msg, bool ready) {
        if (!previewBtn_->isChecked())
            return;
        status_->setText(msg);
        if (ready_ != ready) {
            ready_ = ready;
            updateCounts();
        }
    });
    connect(&timer_, &QTimer::timeout, this, [this] {
        const auto ms = elapsed_.elapsed();
        if (ms >= 5000) {
            finishBatch(true);
            return;
        }
        if (ms >= 2000)
            pipe_.setCaptureMode(mode_);
        resultLabel_->setText(QString("%1 · 请保持%2 · 剩余 %3 秒")
                                  .arg(ms < 2000 ? "准备中"
                                       : ready_  ? "采集中"
                                                 : "等待有效画面")
                                  .arg(mode_ == 1 ? "睁眼" : "闭眼")
                                  .arg((5000 - ms) / 1000., 0, 'f', 1));
    });

    // ---------------- 信号接线 ----------------
    connect(openBtn_, &QPushButton::clicked, this, &TrainTab::onCaptureToggled);
    connect(closedBtn_, &QPushButton::clicked, this, &TrainTab::onCaptureToggled);
    connect(trainBtn_, &QPushButton::clicked, this, &TrainTab::onTrainClicked);
    connect(clearBtn_, &QPushButton::clicked, this, &TrainTab::onClearSamples);
    connect(loadBtn_, &QPushButton::clicked, this, &TrainTab::onLoadSamples);
    connect(saveBtn_, &QPushButton::clicked, this, &TrainTab::onSaveSamples);
    connect(&pipe_, &FocusPipeline::samplesChanged, this, &TrainTab::onSamplesChanged);
    connect(&pipe_, &FocusPipeline::trainFinished, this, &TrainTab::onTrainFinished);

    updateCounts();
    resultLabel_->setText(pipe_.modelTrained()
                              ? QStringLiteral("已加载历史训练模型，监测页实时推理已启用")
                              : QStringLiteral("内置模型可直接监测 · 样本需手动保存"));
}

QString TrainTab::dataDir() const {
    return QCoreApplication::applicationDirPath() + QStringLiteral("/data");
}

void TrainTab::closePreview() {
    previewBtn_->setChecked(false);
}

void TrainTab::calibrate() {
    if (phase_ >= 0) {
        endCalibration(false);
        return;
    }
    for (auto& part : readings_)
        part.clear();
    phase_ = 0;
    calibrateBtn_->setText("取消校准");
    guideTime_.start();
    guide_.start(100);
    calibrationTick();
    updateCounts();
}

void TrainTab::calibrationTick() {
    static const QStringList cues{"自然睁眼，正视屏幕", "向左转头约 25°，保持双眼入镜",
                                  "向右转头约 25°，保持双眼入镜", "像阅读纸张一样轻轻低头",
                                  "请闭眼保持到提示音响起"};
    if (guideTime_.elapsed() >= 5000) {
        QApplication::beep();
        if (readings_[phase_].size() < 8) {
            endCalibration(false);
            guideLabel_->setText("有效画面不足，原基准已保留。请补光并减小转头幅度后重试。");
            return;
        }
        if (++phase_ == 5) {
            endCalibration(true);
            return;
        }
        guideTime_.restart();
    }
    guideLabel_->setText(QString("%1 / 5     %2 秒\n%3")
                             .arg(phase_ + 1)
                             .arg(5 - guideTime_.elapsed() / 1000)
                             .arg(cues[phase_]));
}

void TrainTab::endCalibration(bool save) {
    phase_ = -1;
    guide_.stop();
    calibrateBtn_->setText("开始校准");
    guideLabel_->setText("校准已取消，原基准已保留");
    if (save) {
        auto median = [this](int step, int field) {
            std::vector<float> values;
            for (const auto& r : readings_[step])
                values.push_back(r[field]);
            std::sort(values.begin(), values.end());
            return values[values.size() / 2];
        };
        auto p = pipe_.options();
        p.open = median(0, 0);
        p.closed = median(4, 0);
        p.pitch = median(0, 1);
        p.yaw = median(0, 2);
        p.roll = median(0, 3);
        p.width = median(0, 4);
        float a = median(1, 2) - p.yaw, b = median(2, 2) - p.yaw;
        float down = median(3, 1) - p.pitch;
        if (p.open - p.closed < .035f || a * b >= 0 || std::min(std::abs(a), std::abs(b)) < 7 ||
            down < 4) {
            guideLabel_->setText(
                "动作差异不够明显，未覆盖旧基准。请确认睁闭眼、左右转头和低头动作后重试。");
        } else {
            p.turn = std::clamp((std::abs(a) + std::abs(b)) * .5f, 18.f, 40.f);
            p.down = std::clamp(down * .85f, 12.f, 30.f);
            pipe_.configure(p);
            guideLabel_->setText(QString("校准完成 · 已保存眼态、距离与头姿基准\n转头 %1°   低头 %2°")
                                     .arg(qRound(p.turn))
                                     .arg(qRound(p.down)));
        }
    }
    updateCounts();
}

void TrainTab::onCaptureToggled() {
    if (mode_) {
        finishBatch(false);
        return;
    }
    mode_ = sender() == openBtn_ ? 1 : 2;
    before_ = pipe_.sampleCount(mode_ - 1);
    resultLabel_->setStyleSheet({});
    resultLabel_->setText("准备中 · 请保持所选眼态");
    elapsed_.start();
    timer_.start(100);
    updateCounts();
}

void TrainTab::finishBatch(bool completed) {
    if (!mode_)
        return;
    timer_.stop();
    pipe_.setCaptureMode(0);
    const int added = pipe_.sampleCount(mode_ - 1) - before_;
    mode_ = 0;
    openBtn_->setChecked(false);
    closedBtn_->setChecked(false);
    resultLabel_->setText(QString("本轮%1 · 新增 %2 条%3")
                              .arg(completed ? "结束" : "已停止")
                              .arg(added)
                              .arg(added ? "" : " · 请检查眼区位置和光线后重试"));
    if (completed)
        QApplication::beep();
    updateCounts();
}

void TrainTab::onTrainClicked() {
    if (pipe_.isTraining()) {
        return;
    }
    // 训练前置检查：两类样本均需达到下限（给出可操作提示）
    if (pipe_.sampleCount(0) < kMinPerClass || pipe_.sampleCount(1) < kMinPerClass) {
        resultLabel_->setText(
            QStringLiteral("样本不足：请每类采集至少 %1 条后再训练").arg(kMinPerClass));
        resultLabel_->setStyleSheet(QStringLiteral("color: #c33;"));
        return;
    }
    closePreview();
    resultLabel_->setText("正在训练并验证两类样本…");
    pipe_.trainAsync();
    updateCounts();
    trainBtn_->setEnabled(false);
    trainBtn_->setText(QStringLiteral("训练中…（后台线程）"));
}

void TrainTab::onSamplesChanged(int, int) {
    updateCounts();
}

void TrainTab::updateCounts() {
    bool idle = !mode_ && !pipe_.isTraining() && phase_ < 0;
    calibrateBtn_->setEnabled(phase_ >= 0 || (idle && ready_ && pipe_.models().landmarks()));
    resetBtn_->setEnabled(idle && pipe_.options().width > 0);
    bool any = pipe_.sampleCount(0) + pipe_.sampleCount(1) > 0;
    trainBtn_->setEnabled(idle && pipe_.sampleCount(0) >= kMinPerClass &&
                          pipe_.sampleCount(1) >= kMinPerClass);
    openBtn_->setEnabled(mode_ == 1 || (idle && ready_));
    closedBtn_->setEnabled(mode_ == 2 || (idle && ready_));
    openBtn_->setText(mode_ == 1 ? "停止采集" : "采集睁眼样本");
    closedBtn_->setText(mode_ == 2 ? "停止采集" : "采集闭眼样本");
    loadBtn_->setEnabled(idle);
    saveBtn_->setEnabled(idle && any);
    clearBtn_->setEnabled(idle && any);
    previewBtn_->setEnabled(!pipe_.isTraining() && pipe_.trackerAvailable());
    countsLabel_->setText(QStringLiteral("睁眼样本：%1 条    闭眼样本：%2 条    （每类 ≥ %3 条可训练）")
                              .arg(pipe_.sampleCount(0))
                              .arg(pipe_.sampleCount(1))
                              .arg(kMinPerClass));
}

void TrainTab::onTrainFinished(bool ok, const QString& msg, double accuracy, int pcaDims) {
    updateCounts();
    trainBtn_->setText(QStringLiteral("训练模型 (PCA + SVM)"));
    resultLabel_->setText(msg);
    resultLabel_->setStyleSheet(ok ? QStringLiteral("color: #3a3;") : QStringLiteral("color: #c33;"));
    (void)accuracy;
    (void)pcaDims; // 细节数值已并入 msg 展示
}

void TrainTab::onClearSamples() {
    if (QMessageBox::question(this, "清空样本", "清空内存中的样本？已训练模型和磁盘文件会保留。") !=
        QMessageBox::Yes)
        return;
    pipe_.clearSamples();
    updateCounts();
}

void TrainTab::onLoadSamples() {
    const QString path = QFileDialog::getOpenFileName(this, QStringLiteral("载入样本"), dataDir(),
                                                      QStringLiteral("样本文件 (*.yml *.yaml)"));
    if (path.isEmpty()) {
        return;
    }
    if (pipe_.loadSamples(path.toStdString())) {
        resultLabel_->setStyleSheet({});
        resultLabel_->setText("已载入样本，可继续采集或训练");
    } else {
        resultLabel_->setText(QStringLiteral("样本无效或来自旧版裁剪方式，请重新采集"));
        resultLabel_->setStyleSheet(QStringLiteral("color: #c33;"));
    }
    updateCounts();
}

void TrainTab::onSaveSamples() {
    QDir().mkpath(dataDir());
    const QString path = QFileDialog::getSaveFileName(this, QStringLiteral("保存样本"),
                                                      dataDir() + QStringLiteral("/eye_samples.yml"),
                                                      QStringLiteral("样本文件 (*.yml)"));
    if (path.isEmpty()) {
        return;
    }
    if (!pipe_.saveSamples(path.toStdString())) {
        resultLabel_->setText("样本保存失败，请检查路径和写入权限");
        return;
    }
    resultLabel_->setText(QStringLiteral("样本已保存：%1").arg(path));
    resultLabel_->setStyleSheet(QStringLiteral("color: #3a3;"));
}

} // namespace fg

// ============================================================
// MonitorTab.cpp —— 实时监测页实现
// ============================================================

#include "ui/MonitorTab.h"

#include <QDateTime>
#include <QHBoxLayout>
#include <QLabel>
#include <QTimer>
#include <QVBoxLayout>

#include <algorithm>

namespace fg {

namespace {
// 事件 -> 展示文本与颜色
QString eventText(int type, double detail) {
    switch (static_cast<FocusEvent>(type)) {
        case FocusEvent::Away:
            return QStringLiteral("检测不到人脸，疑似离席（%1 秒）")
                .arg(detail, 0, 'f', 0);
        case FocusEvent::BackToFocus:
            return QStringLiteral("回到座位，欢迎回来");
        case FocusEvent::EyesClosed:
            return QStringLiteral("持续闭眼 %1 秒，注意休息眼睛").arg(detail, 0, 'f', 1);
        case FocusEvent::Distracted:
            return QStringLiteral("头姿偏移 %1 秒，请检查坐姿").arg(detail, 0, 'f', 1);
        case FocusEvent::BreakDue:
            return QStringLiteral("已连续工作 %1 分钟，建议起身活动").arg(detail, 0, 'f', 0);
        default:
            return QStringLiteral("未知事件");
    }
}

QColor eventColor(int type) {
    switch (static_cast<FocusEvent>(type)) {
        case FocusEvent::Away:
        case FocusEvent::EyesClosed: return QColor(220, 90, 90);
        case FocusEvent::Distracted: return QColor(220, 160, 60);
        case FocusEvent::BackToFocus:return QColor(90, 200, 120);
        case FocusEvent::BreakDue:   return QColor(110, 170, 230);
        default:                     return QColor(150, 150, 150);
    }
}
} // namespace

MonitorTab::MonitorTab(FocusPipeline& pipe, QWidget* parent)
    : QWidget(parent), pipe_(pipe) {
    // ---------------- 布局 ----------------
    video_ = new VideoView(this);
    chart_ = new FocusChart(this);
    eventList_ = new QListWidget(this);
    eventList_->setAlternatingRowColors(true);
    eventList_->setSelectionMode(QAbstractItemView::NoSelection);

    auto* right = new QVBoxLayout;
    auto* state = new QLabel("等待启动 · 监测不会采集训练样本", this);
    state->setWordWrap(true);
    state->setStyleSheet("font-weight:600; padding:10px; color:#c9f4ec; background:#114b4a; border-radius:6px");
    right->addWidget(state);
    auto* rules = new QLabel("事件记录  ·  无人脸 4 秒判离席，重新出现记回座\n"
                             "头姿偏移 3 秒  ·  久坐 45 分钟（离席 1 分钟重置）\n"
                             "训练后启用持续闭眼 1.5 秒提醒和专注趋势估计", this);
    rules->setWordWrap(true);
    right->addWidget(rules);
    connect(&pipe_, &FocusPipeline::diagnostics, this, [this, state](const QString& text, bool) {
        if (running_) state->setText(text);
    });
    right->addWidget(chart_, 2);
    auto* listLabel = new QLabel(QStringLiteral("事件记录"), this);
    right->addWidget(listLabel, 0);
    right->addWidget(eventList_, 3);
    streamBtn_ = new QPushButton(QStringLiteral("开始监测"), this);
    streamBtn_->setCheckable(true);
    connect(streamBtn_, &QPushButton::toggled, this, [state](bool on) {
        state->setText(on ? "正在打开摄像头…" : "监测已停止 · 不采集训练样本");
    });
    right->addWidget(streamBtn_, 0);

    auto* rightBox = new QWidget(this);
    rightBox->setLayout(right);

    auto* main = new QHBoxLayout(this);
    main->setContentsMargins(8, 8, 8, 8);
    main->addWidget(video_, 3);
    main->addWidget(rightBox, 2);
    setLayout(main);

    // ---------------- 信号接线 ----------------
    connect(streamBtn_, &QPushButton::toggled, this,
            &MonitorTab::toggleStream);
    connect(&pipe_, &FocusPipeline::previewReady, this, &MonitorTab::onPreview);
    connect(&pipe_, &FocusPipeline::eventRaised, this, &MonitorTab::onEvent);
    connect(&pipe_, &FocusPipeline::cameraError, this, &MonitorTab::onCameraError);

    // 曲线低频刷新（250ms），与 20fps 预览解耦
    chartTimer_ = new QTimer(this);
    connect(chartTimer_, &QTimer::timeout, this, &MonitorTab::refreshChart);

    if (!pipe_.trackerAvailable()) {
        video_->setPlaceholderText(
            QStringLiteral("级联模型缺失（build/models），视觉功能不可用"));
        streamBtn_->setEnabled(false);
    }
}

void MonitorTab::toggleStream() {
    if (streamBtn_->isChecked()) {
        pipe_.start(0); // 笔记本内置摄像头
        if (!pipe_.isRunning()) {
            streamBtn_->setChecked(false);
            return;
        }
        awayCount_ = fatigueCount_ = distractCount_ = 0;
        eventList_->clear();
        refreshChart();
        running_ = true;
        streamBtn_->setText(QStringLiteral("停止监测"));
        chartTimer_->start(250);
    } else {
        pipe_.stop();
        running_ = false;
        streamBtn_->setText(QStringLiteral("开始监测"));
        chartTimer_->stop();
        video_->setFrame(QImage(), false, true, 0.0f);
        video_->setPlaceholderText(QStringLiteral("摄像头未启动"));
    }
}

void MonitorTab::onPreview(const QImage& img, bool faceFound, bool eyesOpen,
                           float focus) {
    if (running_) {
        video_->setFrame(img, faceFound, eyesOpen, focus);
    }
}

void MonitorTab::onEvent(int type, qint64 tsMs, double detail) {
    if (!running_) return;
    const QString time = QDateTime::fromMSecsSinceEpoch(tsMs)
                             .toString(QStringLiteral("HH:mm:ss"));
    const QString text = eventText(type, detail);
    appendEventLine(QStringLiteral("[%1] %2").arg(time, text),
                    eventColor(type));

    switch (static_cast<FocusEvent>(type)) {
        case FocusEvent::Away:          ++awayCount_; break;
        case FocusEvent::EyesClosed:    ++fatigueCount_; break;
        case FocusEvent::Distracted:    ++distractCount_; break;
        default: break;
    }
    emit eventOccurred(type, text);
}

void MonitorTab::onCameraError(const QString& msg) {
    if (!running_) return;
    stop();
    appendEventLine(QStringLiteral("[错误] %1").arg(msg), QColor(230, 80, 80));
    video_->setFrame(QImage(), false, true, 0.0f);
    video_->setPlaceholderText(msg);

}

void MonitorTab::appendEventLine(const QString& text, const QColor& color) {
    auto* item = new QListWidgetItem(text);
    item->setForeground(color);
    eventList_->insertItem(0, item); // 最新事件置顶
    // 限制列表长度，防止长时间运行内存膨胀
    while (eventList_->count() > 200) {
        delete eventList_->takeItem(eventList_->count() - 1);
    }
}

void MonitorTab::refreshChart() {
    // FocusChart 内部自行裁剪 3 分钟窗口，这里传入全量即可
    chart_->updateData(pipe_.series(0), pipe_.minuteSeries());
}

} // namespace fg

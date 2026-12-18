// ============================================================
// MonitorTab.cpp —— 实时监测页实现
// ============================================================

#include "ui/MonitorTab.h"

#include <QDateTime>
#include <QHBoxLayout>
#include <QLabel>
#include <QTimer>
#include <QComboBox>
#include <QGroupBox>
#include <QVBoxLayout>

#include <algorithm>

namespace fg {

namespace {
// 事件 -> 展示文本与颜色
QString eventText(int type, double detail) {
    switch (static_cast<FocusEvent>(type)) {
    case FocusEvent::Away:
        return QStringLiteral("检测不到人脸，疑似离席（%1 秒）").arg(detail, 0, 'f', 0);
    case FocusEvent::BackToFocus:
        return QStringLiteral("回到座位，欢迎回来");
    case FocusEvent::EyesClosed:
        return QStringLiteral("持续闭眼 %1 秒，注意休息眼睛").arg(detail, 0, 'f', 1);
    case FocusEvent::Distracted:
        return QStringLiteral("头姿偏移 %1 秒，请检查坐姿").arg(detail, 0, 'f', 1);
    case FocusEvent::BreakDue:
        return QStringLiteral("已连续工作 %1 分钟，建议起身活动").arg(detail, 0, 'f', 0);
    case FocusEvent::Yawn:
        return "持续张口，疑似打哈欠";
    case FocusEvent::Fatigue:
        return "近期闭眼或哈欠较多，建议休息";
    case FocusEvent::Phone:
        return "持续低头且脸旁有手机，请留意使用时间";
    case FocusEvent::Posture:
        return QString("双肩倾斜 %1°，请调整坐姿").arg(qRound(detail));
    default:
        return "未知事件";
    }
}

QColor eventColor(int type) {
    switch (static_cast<FocusEvent>(type)) {
    case FocusEvent::Away:
    case FocusEvent::Fatigue:
    case FocusEvent::EyesClosed:
        return QColor(220, 90, 90);
    case FocusEvent::Yawn:
    case FocusEvent::Posture:
    case FocusEvent::Phone:
    case FocusEvent::Distracted:
        return QColor(220, 160, 60);
    case FocusEvent::BackToFocus:
        return QColor(90, 200, 120);
    case FocusEvent::BreakDue:
        return QColor(110, 170, 230);
    default:
        return QColor(150, 150, 150);
    }
}
} // namespace

MonitorTab::MonitorTab(FocusPipeline& pipe, QWidget* parent) : QWidget(parent), pipe_(pipe) {
    // ---------------- 布局 ----------------
    video_ = new VideoView(this);
    video_->setPlaceholderText("点击「开始监测」开启摄像头");
    chart_ = new FocusChart(this);
    eventList_ = new QListWidget(this);
    eventList_->setWordWrap(true);
    eventList_->setSelectionMode(QAbstractItemView::NoSelection);

    auto* right = new QVBoxLayout;
    right->setSpacing(9);
    auto* state = new QLabel("等待启动 · 监测不会采集训练样本", this);
    state->setWordWrap(true);
    state->setStyleSheet(
        "font-weight:600; padding:10px; color:#c9f4ec; background:#114b4a; border-radius:6px");
    right->addWidget(state);
    auto* data = new QGroupBox("最近 60 秒", this);
    auto* info = new QVBoxLayout(data);
    auto* eye = new QLabel(data);
    auto* fatigue = new QLabel(data);
    auto* pose = new QLabel(this);
    auto* context = new QLabel(this);
    for (auto* label : {eye, fatigue, pose, context})
        label->setWordWrap(true);
    info->addWidget(eye);
    info->addWidget(fatigue);
    right->addWidget(data);
    right->addWidget(pose);
    right->addWidget(context);
    auto reset = [=] {
        eye->setText("闭眼占比  —     眨眼  —     疑似哈欠  —");
        fatigue->setText("疲劳趋势需要至少 15 秒有效眼态");
        pose->setText("头姿   /   等待人脸");
        context->setText("手机与坐姿   /   在提醒设置中管理");
    };
    reset();
    connect(&pipe_, &FocusPipeline::trends, this,
            [this, eye, fatigue, pose, context](QString a, QString b, QString c, QString d) {
                if (!running_)
                    return;
                eye->setText(a);
                pose->setText(b);
                context->setText(c);
                fatigue->setText(d);
            });
    connect(&pipe_, &FocusPipeline::diagnostics, this, [this, state](const QString& text, bool) {
        if (running_)
            state->setText(text);
    });
    right->addWidget(chart_, 2);
    auto* listLabel = new QLabel(QStringLiteral("事件记录"), this);
    right->addWidget(listLabel, 0);
    right->addWidget(eventList_, 3);
    streamBtn_ = new QPushButton(QStringLiteral("开始监测"), this);
    streamBtn_->setObjectName("primary");
    streamBtn_->setCheckable(true);
    connect(streamBtn_, &QPushButton::toggled, this, [reset](bool) { reset(); });
    connect(streamBtn_, &QPushButton::toggled, this, [state](bool on) {
        state->setText(on ? "正在打开摄像头…" : "监测已停止 · 不采集训练样本");
    });
    right->addWidget(streamBtn_, 0);

    auto* rightBox = new QWidget(this);
    rightBox->setLayout(right);

    auto* main = new QHBoxLayout(this);
    main->setContentsMargins(8, 8, 8, 8);
    auto* left = new QVBoxLayout;
    auto* row = new QHBoxLayout;
    row->addWidget(new QLabel("工作场景", this));
    auto* scene = new QComboBox(this);
    scene->addItems({"编程", "阅读", "网课", "自习"});
    row->addWidget(scene);
    auto* note = new QLabel(this);
    note->setWordWrap(true);
    row->addWidget(note, 1);
    auto describe = [note](int i) {
        note->setText(QStringList{"适合长时间看屏幕", "允许低头阅读，减少转头提醒", "对持续转头更敏感",
                                  "放宽低头，手机提醒提前至 2 秒"}
                          .at(i));
    };
    scene->setCurrentIndex(std::clamp(pipe_.options().mode, 0, 3));
    describe(scene->currentIndex());
    connect(scene, &QComboBox::currentIndexChanged, this, [this, describe](int mode) {
        auto p = pipe_.options();
        p.mode = mode;
        pipe_.configure(p);
        describe(mode);
    });
    left->addLayout(row);
    left->addWidget(video_, 1);
    auto* hint = new QLabel("正对摄像头，让双肩入镜。无需训练即可开始，识别不稳时可做个人校准。", this);
    hint->setWordWrap(true);
    left->addWidget(hint);
    main->addLayout(left, 3);
    main->addWidget(rightBox, 2);
    setLayout(main);

    // ---------------- 信号接线 ----------------
    connect(streamBtn_, &QPushButton::toggled, this, &MonitorTab::toggleStream);
    connect(&pipe_, &FocusPipeline::previewReady, this, &MonitorTab::onPreview);
    connect(&pipe_, &FocusPipeline::eventRaised, this, &MonitorTab::onEvent);
    connect(&pipe_, &FocusPipeline::cameraError, this, &MonitorTab::onCameraError);

    // 曲线低频刷新（250ms），与 20fps 预览解耦
    chartTimer_ = new QTimer(this);
    connect(chartTimer_, &QTimer::timeout, this, &MonitorTab::refreshChart);

    if (!pipe_.trackerAvailable()) {
        video_->setPlaceholderText(QStringLiteral("级联模型缺失（build/models），视觉功能不可用"));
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

void MonitorTab::onPreview(const QImage& img, bool faceFound, bool eyesOpen, float focus) {
    if (running_) {
        video_->setFrame(img, faceFound, eyesOpen, focus);
    }
}

void MonitorTab::onEvent(int type, qint64 tsMs, double detail) {
    if (!running_)
        return;
    const QString time = QDateTime::fromMSecsSinceEpoch(tsMs).toString(QStringLiteral("HH:mm:ss"));
    const QString text = eventText(type, detail);
    appendEventLine(QStringLiteral("[%1] %2").arg(time, text), eventColor(type));

    switch (static_cast<FocusEvent>(type)) {
    case FocusEvent::Away:
        ++awayCount_;
        break;
    case FocusEvent::Fatigue:
    case FocusEvent::EyesClosed:
        ++fatigueCount_;
        break;
    case FocusEvent::Distracted:
        ++distractCount_;
        break;
    default:
        break;
    }
    emit eventOccurred(type, text);
}

void MonitorTab::onCameraError(const QString& msg) {
    if (!running_)
        return;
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

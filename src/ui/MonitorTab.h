// ============================================================
// MonitorTab.h —— 实时监测页
//
// 布局：左侧摄像头预览（大），右侧专注度曲线 + 事件流水。
// 本页持有对 FocusPipeline 的引用，仅做信号-槽接线与展示，
// 不含任何算法逻辑（展示与业务分离）。
// ============================================================

#pragma once

#include <QListWidget>
#include <QPushButton>
#include <QWidget>

#include "core/FocusPipeline.h"
#include "ui/FocusChart.h"
#include "ui/VideoView.h"

class QTimer;

namespace fg {

class MonitorTab : public QWidget {
    Q_OBJECT
public:
    explicit MonitorTab(FocusPipeline& pipe, QWidget* parent = nullptr);

    void stop() { streamBtn_->setChecked(false); }
    // 事件计数的只读接口（主窗口导出统计时使用）
    int awayCount() const noexcept { return awayCount_; }
    int fatigueCount() const noexcept { return fatigueCount_; }
    int distractCount() const noexcept { return distractCount_; }

signals:
    // 有新事件时通知主窗口（用于托盘提醒）
    void eventOccurred(int type, const QString& text);

private slots:
    void toggleStream();                              // 开始/停止
    void onPreview(const QImage& img, bool faceFound,
                   bool eyesOpen, float focus);
    void onEvent(int type, qint64 tsMs, double detail);
    void onCameraError(const QString& msg);
    void refreshChart();                              // 定时刷新曲线

private:
    void appendEventLine(const QString& text, const QColor& color);

    FocusPipeline& pipe_;
    VideoView*  video_;
    FocusChart* chart_;
    QListWidget* eventList_;
    QPushButton* streamBtn_;
    QTimer*      chartTimer_;

    bool running_ = false;
    int  awayCount_ = 0;
    int  fatigueCount_ = 0;
    int  distractCount_ = 0;
};

} // namespace fg

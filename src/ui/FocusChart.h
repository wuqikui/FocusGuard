// ============================================================
// FocusChart.h —— 专注度时域曲线 / DFT 频谱双模式图表
//
// 全部 QPainter 自绘，不依赖 Qt Charts（保持零额外依赖）。
//
// 频谱模式演示 OpenCV 的高性能信号处理能力：
//   对最近若干分钟专注分序列（1Hz 重采样）做 cv::dft，
//   展示专注度波动的频率构成——例如约 0.2Hz 的规律波动
//   对应约 5 分钟周期的注意力起伏。
// ============================================================

#pragma once

#include <QWidget>

#include "core/FocusLogic.h"

namespace fg {

class FocusChart : public QWidget {
    Q_OBJECT
  public:
    enum class Mode { Timeline, Spectrum };

    explicit FocusChart(QWidget* parent = nullptr);

    // UI 定时器调用：刷新数据源
    void updateData(std::vector<FocusLogic::SeriesPoint> series,
                    std::vector<FocusLogic::MinuteStat> minutes);

    void setMode(Mode m);
    Mode mode() const noexcept { return mode_; }

    QString lastSpectrumNote() const { return spectrumNote_; }

  protected:
    void paintEvent(QPaintEvent* event) override;

  private:
    void drawTimeline(QPainter& p, const QRectF& area);
    void drawSpectrum(QPainter& p, const QRectF& area);
    // 由分钟序列构建 1Hz 信号并计算幅度谱（bin 数 = 64）
    void computeSpectrum();

    std::vector<FocusLogic::SeriesPoint> series_; // 明细曲线
    std::vector<FocusLogic::MinuteStat> minutes_; // 分钟聚合
    Mode mode_ = Mode::Timeline;

    // 频谱缓存：只有分钟数据变化时才重算（DFT 本身微秒级，缓存为礼节）
    std::vector<double> spectrum_;
    double spectrumPeakHz_ = 0.0;
    QString spectrumNote_;
};

} // namespace fg

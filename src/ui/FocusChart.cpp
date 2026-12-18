// ============================================================
// FocusChart.cpp —— 图表绘制与 DFT 频谱实现
// ============================================================

#include "ui/FocusChart.h"

#include <QPainter>
#include <QPainterPath>

#include <opencv2/core.hpp>

#include <algorithm>
#include <cmath>

namespace fg {

namespace {
constexpr int   kSpecBins   = 64;  // 频谱分辨率（点数即 DFT 长度）
constexpr float kScoreMax   = 100.0f;
constexpr int   kTimeSpanMs = 3 * 60 * 1000; // 时域视图窗口：3 分钟
} // namespace

FocusChart::FocusChart(QWidget* parent) : QWidget(parent) {
    setMinimumSize(280, 160);
}

void FocusChart::updateData(std::vector<FocusLogic::SeriesPoint> series,
                            std::vector<FocusLogic::MinuteStat> minutes) {
    const bool minutesChanged = minutes.size() != minutes_.size();
    series_  = std::move(series);
    minutes_ = std::move(minutes);
    if (minutesChanged) {
        computeSpectrum();
    }
    update();
}

void FocusChart::setMode(Mode m) {
    mode_ = m;
    update();
}

// ---------------- 频谱计算（cv::dft） ----------------

void FocusChart::computeSpectrum() {
    spectrum_.clear();
    spectrumPeakHz_ = 0.0;
    spectrumNote_.clear();
    if (minutes_.size() < kSpecBins) {
        spectrumNote_ = QStringLiteral("至少 %1 分钟数据后显示频谱")
                            .arg(kSpecBins);
        return;
    }

    // 取最近 kSpecBins 分钟均值，重采样为 1Hz 阶跃信号（分钟级平稳
    // 信号的标准做法），去直流后加窗再做 DFT
    cv::Mat sig(1, kSpecBins, CV_32F);
    for (int i = 0; i < kSpecBins; ++i) {
        sig.at<float>(0, i) = minutes_[minutes_.size() - kSpecBins + i].avgScore;
    }
    // 去直流（均值归零）：频谱关注波动而非绝对水平
    const double mean = cv::mean(sig)[0];
    sig -= static_cast<float>(mean);
    // 汉宁窗抑制频谱泄漏
    for (int i = 0; i < kSpecBins; ++i) {
        const double w = 0.5 * (1.0 - std::cos(2.0 * CV_PI * i / (kSpecBins - 1)));
        sig.at<float>(0, i) *= static_cast<float>(w);
    }

    cv::Mat spectrum;
    cv::dft(sig, spectrum, cv::DFT_SCALE | cv::DFT_COMPLEX_OUTPUT);

    // 取前 kSpecBins/2 个 bin 的幅度（实信号频谱对称）
    // DFT_COMPLEX_OUTPUT 下输出与输入同形状、类型 CV_32FC2（交错复数）
    spectrum_.resize(kSpecBins / 2);
    double peak = 0.0;
    int peakBin = 1;
    for (int k = 1; k < kSpecBins / 2; ++k) { // 跳过直流
        const cv::Vec2f c = spectrum.at<cv::Vec2f>(0, k);
        const double mag = std::sqrt(c[0] * c[0] + c[1] * c[1]);
        spectrum_[k] = mag;
        if (mag > peak) {
            peak = mag;
            peakBin = k;
        }
    }
    // 频率分辨率 = 1 / 总时长（分钟），主峰频率即每分钟波动次数
    spectrumPeakHz_ = static_cast<double>(peakBin) / kSpecBins;
    const double periodMin = 1.0 / std::max(spectrumPeakHz_, 1e-9);
    spectrumNote_ = QStringLiteral("主波动周期约 %1 分钟（%2 分钟窗口）")
                        .arg(periodMin, 0, 'f', 1)
                        .arg(kSpecBins);
}

// ---------------- 绘制 ----------------

void FocusChart::paintEvent(QPaintEvent* /*event*/) {
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing);
    p.fillRect(rect(), QColor(16, 18, 24));

    // 外框与标题
    const QRectF area = rect().adjusted(44, 26, -10, -30);
    QFont f = p.font();
    f.setPointSize(9);
    p.setFont(f);
    p.setPen(QColor(150, 150, 160));
    p.drawText(rect().adjusted(6, 4, -6, 0), Qt::AlignLeft | Qt::AlignTop,
               mode_ == Mode::Timeline ? QStringLiteral("专注度 · 最近 3 分钟")
                                       : QStringLiteral("专注度 · 频谱 (DFT)"));

    p.setPen(QColor(60, 64, 76));
    p.setBrush(Qt::NoBrush);
    p.drawRect(area);

    if (mode_ == Mode::Timeline) {
        drawTimeline(p, area);
    } else {
        drawSpectrum(p, area);
    }
}

void FocusChart::drawTimeline(QPainter& p, const QRectF& area) {
    // 网格与刻度
    p.setPen(QColor(40, 44, 54));
    for (int i = 1; i < 4; ++i) {
        const double y = area.top() + area.height() * i / 4.0;
        p.drawLine(QPointF(area.left(), y), QPointF(area.right(), y));
    }
    p.setPen(QColor(110, 110, 120));
    p.drawText(area.adjusted(-40, 0, 0, 0).adjusted(0, -4, 0, 0),
               Qt::AlignLeft | Qt::AlignTop, QStringLiteral("100"));
    p.drawText(area.adjusted(-40, 0, 0, 0),
               Qt::AlignLeft | Qt::AlignVCenter, QStringLiteral("50"));
    p.drawText(area.adjusted(-40, 0, 0, 0),
               Qt::AlignLeft | Qt::AlignBottom, QStringLiteral("0"));

    if (series_.size() < 2) {
        p.setPen(QColor(110, 110, 120));
        p.drawText(area, Qt::AlignCenter, QStringLiteral("等待有效评分 · 需训练眼态模型"));
        return;
    }

    // 最近 3 分钟的点
    const std::int64_t tEnd = nowMs();
    const std::int64_t tStart = tEnd - kTimeSpanMs;
    QPainterPath path;
    std::int64_t previous = 0;
    for (const auto& [tMs, score] : series_) {
        if (tMs < tStart) {
            continue;
        }
        const double x = area.left() + area.width() *
            static_cast<double>(tMs - tStart) / kTimeSpanMs;
        const double y = area.bottom() - area.height() *
            std::clamp<double>(score, 0.0, kScoreMax) / kScoreMax;
        if (!previous || tMs - previous > 1000) {
            path.moveTo(x, y);
        } else {
            path.lineTo(x, y);
        }
        previous = tMs;
    }
    // 专注（绿）到低分（橙）之间的可视色：统一用青绿色调即可
    p.setPen(QPen(QColor(60, 200, 140), 1.8));
    p.drawPath(path);

    // 70 分参考线（“专注”阈值）
    const double refY = area.bottom() - area.height() * 70.0 / kScoreMax;
    p.setPen(QPen(QColor(120, 120, 60), 1, Qt::DashLine));
    p.drawLine(QPointF(area.left(), refY), QPointF(area.right(), refY));
}

void FocusChart::drawSpectrum(QPainter& p, const QRectF& area) {
    if (spectrum_.empty()) {
        p.setPen(QColor(110, 110, 120));
        p.drawText(area, Qt::AlignCenter, spectrumNote_);
        return;
    }
    const double maxMag = *std::max_element(spectrum_.begin(), spectrum_.end());
    if (maxMag <= 1e-9) {
        p.setPen(QColor(110, 110, 120));
        p.drawText(area, Qt::AlignCenter, QStringLiteral("信号平稳，无明显周期"));
        return;
    }
    // 柱状幅度谱（跳过直流，bin 1..N）
    const int n = static_cast<int>(spectrum_.size()) - 1;
    const double bw = area.width() / std::max(1, n);
    QBrush barBrush(QColor(80, 160, 220));
    p.setBrush(barBrush);
    p.setPen(Qt::NoPen);
    for (int k = 1; k <= n; ++k) {
        const double h = spectrum_[k] / maxMag * (area.height() - 6);
        const double x = area.left() + (k - 1) * bw;
        p.drawRect(QRectF(x, area.bottom() - h, std::max(1.0, bw - 1.0), h));
    }
    // 标注主峰
    if (spectrumPeakHz_ > 0) {
        p.setPen(QColor(150, 200, 255));
        p.drawText(area.adjusted(0, -16, 0, 0), Qt::AlignRight | Qt::AlignBottom,
                   spectrumNote_);
    }
}

} // namespace fg

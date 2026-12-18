// ============================================================
// VideoView.cpp —— 预览画布实现
// ============================================================

#include "ui/VideoView.h"

#include <QPainter>
#include <QPainterPath>

#include <algorithm>

namespace fg {

VideoView::VideoView(QWidget* parent) : QWidget(parent) {
    setMinimumSize(320, 240);
    // 自绘控件默认开启背景擦除即可，无闪烁问题（QImage 绘制很快）
}

void VideoView::setFrame(const QImage& img, bool faceFound, bool eyesOpen,
                         float focusScore) {
    frame_ = img;
    faceFound_ = faceFound;
    eyesOpen_ = eyesOpen;
    focusScore_ = focusScore;
    update(); // 触发重绘（与信号发送线程解耦，paintEvent 在 UI 线程执行）
}

void VideoView::setPlaceholderText(const QString& text) {
    placeholder_ = text;
    update();
}

void VideoView::paintEvent(QPaintEvent* /*event*/) {
    QPainter p(this);
    p.setRenderHint(QPainter::Antialiasing);
    p.fillRect(rect(), QColor(18, 18, 22));

    if (frame_.isNull()) {
        // 占位提示（未启动/无摄像头）
        p.setPen(QColor(120, 120, 130));
        p.drawText(rect(), Qt::AlignCenter,
                   placeholder_.isEmpty() ? QStringLiteral("摄像头未启动")
                                          : placeholder_);
        return;
    }

    // ---- 等比缩放居中绘制（letterbox）----
    const QSizeF avail(width(), height());
    const QSizeF src(frame_.size());
    const double scale = std::min(avail.width() / src.width(),
                                  avail.height() / src.height());
    const QSizeF dst = src * scale;
    const QRectF target((width() - dst.width()) / 2.0,
                        (height() - dst.height()) / 2.0, dst.width(),
                        dst.height());
    p.drawImage(target, frame_, QRectF(frame_.rect()));

    // ---- 左上角状态角标 ----
    QFont f = p.font();
    f.setPointSize(10);
    f.setBold(true);
    p.setFont(f);
    const QString state = [&] {
        if (!faceFound_) return QStringLiteral("未检测到人脸");
        if (focusScore_ < 0) return QStringLiteral("已检测到人脸");
        if (!eyesOpen_)  return QStringLiteral("闭眼");
        return QStringLiteral("专注 %1").arg(focusScore_, 0, 'f', 0);
    }();
    const QColor badgeBg = faceFound_ && focusScore_ >= 0 ? (eyesOpen_ ? QColor(40, 130, 70)
                                                   : QColor(150, 45, 45))
                                      : QColor(90, 90, 95);
    const QRect badge(8, 8, p.fontMetrics().horizontalAdvance(state) + 18, 26);
    p.setPen(Qt::NoPen);
    p.setBrush(badgeBg);
    p.drawRoundedRect(badge, 6, 6);
    p.setPen(Qt::white);
    p.drawText(badge, Qt::AlignCenter, state);
}

} // namespace fg

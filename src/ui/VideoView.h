// ============================================================
// VideoView.h —— 摄像头预览画布
//
// 自绘 QWidget：paintEvent 里按可用区域等比缩放绘制 QImage，
// 并叠加状态角标（专注分/离席提示）。避免依赖 Qt Multimedia。
// ============================================================

#pragma once

#include <QImage>
#include <QWidget>

namespace fg {

class VideoView : public QWidget {
    Q_OBJECT
public:
    explicit VideoView(QWidget* parent = nullptr);

    // 更新待显示帧（隐式共享，拷贝开销极小）
    void setFrame(const QImage& img, bool faceFound, bool eyesOpen,
                  float focusScore);

    void setPlaceholderText(const QString& text);

protected:
    void paintEvent(QPaintEvent* event) override;

private:
    QImage frame_;
    bool   faceFound_ = false;
    bool   eyesOpen_  = true;
    float  focusScore_ = 0.0f;
    QString placeholder_;
};

} // namespace fg

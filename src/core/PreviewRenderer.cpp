// ============================================================
// PreviewRenderer.cpp —— 预览渲染实现
// ============================================================

#include "core/PreviewRenderer.h"

#include <algorithm>

#include <opencv2/imgproc.hpp>

namespace fg {

QImage PreviewRenderer::render(const cv::Mat& frame, const FrameResult& r) {
    // 在副本上绘制叠加层：不污染队列中的原始帧
    cv::Mat canvas;
    cv::cvtColor(frame, canvas, cv::COLOR_BGR2RGB);

    if (r.faceFound) {
        const cv::Scalar faceColor = r.geom.eyesValid
            ? cv::Scalar(60, 180, 75) : cv::Scalar(200, 170, 40);
        cv::rectangle(canvas, r.faceRect, faceColor, 2);
        for (const cv::Rect& e : r.geom.eyeRects) {
            cv::rectangle(canvas, e,
                          r.eyeOpenScore < 0 ? cv::Scalar(240, 180, 60) : r.eyesOpen ? cv::Scalar(60, 180, 75)
                                     : cv::Scalar(220, 60, 60),
                          2);
        }
        // 状态角标
        const std::string tag = r.eyeOpenScore < 0 ? "EYE ROI" : r.eyesOpen ? "EYES OPEN" : "EYES CLOSED";
        cv::putText(canvas, tag, {r.faceRect.x, std::max(20, r.faceRect.y - 8)},
                    cv::FONT_HERSHEY_SIMPLEX, 0.55, faceColor, 2);
    }

    // 深拷贝进 QImage：QImage 构造不拷贝像素，必须 copy() 保证
    // 跨线程投递后的生命周期安全（源 Mat 在本轮循环后即释放）
    QImage img(canvas.data, canvas.cols, canvas.rows,
               static_cast<qsizetype>(canvas.step), QImage::Format_RGB888);
    return img.copy();
}

} // namespace fg

// ============================================================
// PreviewRenderer.h —— 预览帧渲染（叠加绘制 + Mat→QImage 转换）
//
// 从 FocusPipeline 拆出的纯函数组件：无状态、无副作用，
// 输入（原始帧 + 帧结果）完全决定输出，可直接单元测试。
// ============================================================

#pragma once

#include <QImage>

#include "core/FocusTypes.h"

namespace fg {

struct PreviewRenderer {
    PreviewRenderer() = delete; // 纯静态工具，禁止实例化

    // 在原始帧的副本上绘制检测框与状态角标，返回深拷贝的 QImage
    // （可安全跨线程投递；不修改传入的 frame）
    static QImage render(const cv::Mat& frame, const FrameResult& result);
};

} // namespace fg

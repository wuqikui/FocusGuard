// ============================================================
// FeatureExtractor.h —— 眼部 ROI 特征提取
//
// 将单只眼睛的灰度 ROI 编码为定长特征向量：
//   [ 归一化 24x12 灰度 | 行梯度投影 | 列梯度投影 ]
//   维度 = 288 + 12 + 24 = 324
//
// 设计动机：
//  - 灰度编码保留眼睑/瞳孔整体形态，闭眼与睁眼差异显著
//  - 梯度投影突出睫毛与眼睑边缘的结构变化，对光照缓慢变化稳健
//  - 高维原始特征交给 PCA 降维（演示 cv::PCA 在 ML 链路中的作用）
// ============================================================

#pragma once

#include <opencv2/core.hpp>

namespace fg {

class FeatureExtractor {
  public:
    static constexpr int kGridW = 24;
    static constexpr int kGridH = 12;
    static constexpr int kDim = kGridW * kGridH + kGridH + kGridW; // 324

    // 输入：眼部区域的灰度或 BGR 图；输出：1 x kDim 的 CV_32F 行向量
    // ROI 为空时返回空 Mat，调用方据此跳过
    cv::Mat extract(const cv::Mat& eyeRoi) const;
};

} // namespace fg

// ============================================================
// FeatureExtractor.cpp —— 眼部特征提取实现
// ============================================================

#include "ml/FeatureExtractor.h"

#include <opencv2/imgproc.hpp>

namespace fg {

cv::Mat FeatureExtractor::extract(const cv::Mat& eyeRoi) const {
    if (eyeRoi.empty()) {
        return {};
    }

    // ---- 1. 统一为灰度并缩放到固定网格 ----
    // 全程 src/dst 分离：不依赖原地处理的内部实现细节，
    // 避免 OpenCV 收紧断言时（参照 Canny 的原地禁令）出现运行时错误
    cv::Mat gray;
    if (eyeRoi.channels() == 3) {
        cv::cvtColor(eyeRoi, gray, cv::COLOR_BGR2GRAY);
    } else {
        gray = eyeRoi.clone(); // clone 保证后续修改不影响调用方数据
    }
    // 放大到 48x24 再提取：保留梯度细节，最终投影到目标网格
    cv::Mat enlarged;
    cv::resize(gray, enlarged, {kGridW * 2, kGridH * 2}, 0, 0, cv::INTER_LINEAR);

    // ---- 2. 光照归一化：直方图均衡 + 均值方差标准化 ----
    cv::Mat eq;
    cv::equalizeHist(enlarged, eq);
    cv::Scalar mean, stddev;
    cv::meanStdDev(eq, mean, stddev);
    // 方差过低（如纯黑框）时跳过标准化，防止除零放大噪声
    cv::Mat normalized;
    if (stddev[0] > 1e-3f) {
        eq.convertTo(normalized, CV_32F, 1.0 / stddev[0], -mean[0] / stddev[0]);
    } else {
        eq.convertTo(normalized, CV_32F);
    }

    // 缩小到目标网格，天然完成邻域平均降噪
    cv::Mat small;
    cv::resize(normalized, small, {kGridW, kGridH}, 0, 0, cv::INTER_AREA);

    // ---- 3. 梯度投影：Sobel 后按行/列求和 ----
    // gx (kGridH x kGridW) reduce dim=0 -> 1 x kGridW（每列梯度幅值和）
    // gy (kGridH x kGridW) reduce dim=1 -> kGridH x 1（每行梯度幅值和）
    cv::Mat gx, gy;
    cv::Sobel(small, gx, CV_32F, 1, 0, 3);
    cv::Sobel(small, gy, CV_32F, 0, 1, 3);
    cv::Mat projCol, projRow;
    cv::reduce(cv::abs(gx), projCol, 0, cv::REDUCE_SUM); // 1 x kGridW
    cv::reduce(cv::abs(gy), projRow, 1, cv::REDUCE_SUM); // kGridH x 1

    // ---- 4. 拼接为单一行向量：[288 灰度 | 12 行投影 | 24 列投影] ----
    cv::Mat flat = small.reshape(1, 1); // 1 x (kGridW*kGridH)
    cv::Mat feat(1, kDim, CV_32F);
    flat.copyTo(feat.colRange(0, kGridW * kGridH));

    cv::Mat rowT = projRow.t(); // 转为 1 x kGridH
    rowT.copyTo(feat.colRange(kGridW * kGridH, kGridW * kGridH + kGridH));
    projCol.copyTo(feat.colRange(kGridW * kGridH + kGridH, kDim));

    return feat;
}

} // namespace fg

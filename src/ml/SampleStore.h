// ============================================================
// SampleStore.h —— 眼部标注样本的采集与持久化
//
// 数据模型：特征矩阵 samples (N x d, CV_32F) + 标签列 labels (N x 1, S16)
//   标签 0 = 睁眼，1 = 闭眼
// 持久化：cv::FileStorage (YAML)，人类可读且与模型文件格式统一
// ============================================================

#pragma once

#include <opencv2/core.hpp>

namespace fg {

class SampleStore {
public:
    // 追加一条样本（特征为 1 x d 行向量）
    void add(const cv::Mat& feature, int label);

    void clear() { samples_.release(); labels_.release(); count_ = 0; }

    int  count()  const noexcept { return count_; }
    int  countOf(int label) const noexcept;         // 某类样本数量
    bool readyToTrain() const noexcept;             // 两类样本均达到下限
    int  featureDim() const noexcept { return samples_.cols; }

    // 访问内部矩阵（只读，供训练器使用）
    const cv::Mat& samples() const noexcept { return samples_; }
    const cv::Mat& labels()  const noexcept { return labels_; }

    bool save(const std::string& yamlPath) const;   // 覆盖保存
    bool load(const std::string& yamlPath);         // 载入（追加到现有数据前清空）

    static constexpr int kMinPerClass = 24;         // 训练最低样本量/类

private:
    cv::Mat samples_;   // N x d，逐行累积
    cv::Mat labels_;    // N x 1，CV_16S
    int     count_ = 0;
};

} // namespace fg

// ============================================================
// FocusClassifier.h —— 睁/闭眼二分类器（PCA 降维 + SVM）
//
// 完整机器学习闭环：
//   摄像头自采样本 -> 特征提取(324维) -> PCA 降维(<=32维)
//   -> SVM(RBF) 训练 -> 留出集评估 -> FileStorage 持久化 -> 实时推理
//
// 模型文件布局（单个 YAML 同时容纳 PCA 与 SVM 两级参数）：
//   format / dim / pcaMean / pcaEigVecs / svmlib (SVM 自带序列化段)
// ============================================================

#pragma once

#include <atomic>
#include <memory>
#include <string>

#include <opencv2/core.hpp>
#include <opencv2/ml.hpp>

#include "ml/FeatureExtractor.h"

namespace fg {

class FocusClassifier {
public:
    struct TrainReport {
        bool   ok = false;
        int    trainSamples = 0;
        int    testSamples  = 0;
        int    pcaDims      = 0;
        double accuracy     = 0.0;   // 留出集准确率 [0,1]
        std::string message;         // 失败原因或成功摘要
    };

    // ---- 训练（耗时操作，调用方应放在后台线程执行）----
    // 特征矩阵来自 SampleStore；训练完成后模型仅驻留内存，
    // 由调用方决定是否调用 save() 持久化
    TrainReport train(const cv::Mat& features, const cv::Mat& labels);

    // ---- 推理（管线线程调用；未训练时返回 false 且不改动 outLabel）----
    bool predict(const cv::Mat& feature, int& outLabel) const;

    bool isTrained() const noexcept { return trained_.load(); }
    int  pcaDims()   const noexcept;

    // ---- 持久化 ----
    bool save(const std::string& yamlPath) const;
    bool load(const std::string& yamlPath);

private:
    // 原子持有的模型快照：训练完成后一次性替换（线程安全的“热更新”）
    // predict 在管线线程高频调用，绝不能读到训练到一半的模型
    struct Model {
        cv::PCA                pca;
        cv::Ptr<cv::ml::SVM>   svm;
        int                    dims = 0;
    };
    // C++20 std::atomic<std::shared_ptr>：训练线程发布、推理线程读取并发安全
    std::atomic<std::shared_ptr<const Model>> model_;
    std::atomic_bool trained_{false};

    std::shared_ptr<const Model> snapshot() const { return model_.load(std::memory_order_acquire); }
};

} // namespace fg

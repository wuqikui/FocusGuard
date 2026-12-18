// ============================================================
// SampleStore.cpp —— 样本采集与 FileStorage 持久化实现
// ============================================================

#include "ml/SampleStore.h"

#include <opencv2/core.hpp>

namespace fg {

void SampleStore::add(const cv::Mat& feature, int label) {
    if (feature.rows != 1 || label < 0 || label > 1 || feature.empty() || feature.type() != CV_32F) {
        return;
    }
    // 首条样本：确定特征维度并预分配
    if (samples_.empty()) {
        samples_ = cv::Mat(0, feature.cols, CV_32F);
        labels_ = cv::Mat(0, 1, CV_16S);
    }
    if (feature.cols != samples_.cols) {
        return; // 维度不一致：来自不同配置的样本，拒绝混入
    }
    samples_.push_back(feature);
    short lab[] = {static_cast<short>(label)}; // 非 const 数据指针才能传给 Mat
    labels_.push_back(cv::Mat(1, 1, CV_16S, lab));
}

int SampleStore::countOf(int label) const noexcept {
    int n = 0;
    for (int i = 0; i < labels_.rows; ++i) {
        if (labels_.at<short>(i, 0) == label) {
            ++n;
        }
    }
    return n;
}

bool SampleStore::readyToTrain() const noexcept {
    return countOf(0) >= kMinPerClass && countOf(1) >= kMinPerClass;
}

bool SampleStore::save(const std::string& yamlPath) const try {
    if (count() == 0) {
        return false;
    }
    cv::FileStorage fs(yamlPath, cv::FileStorage::WRITE);
    if (!fs.isOpened()) {
        return false;
    }
    fs << "format"
       << "fg-eye-samples-v3"
       << "count" << count() << "dim" << samples_.cols << "samples" << samples_ << "labels" << labels_;
    return true;
} catch (const cv::Exception&) {
    return false;
}

bool SampleStore::load(const std::string& yamlPath) try {
    cv::FileStorage fs(yamlPath, cv::FileStorage::READ);
    if (!fs.isOpened()) {
        return false;
    }
    if (fs["format"].string() != "fg-eye-samples-v3")
        return false;
    cv::Mat samples, labels;
    fs["samples"] >> samples;
    fs["labels"] >> labels;
    if (samples.empty() || samples.rows != labels.rows || samples.type() != CV_32F ||
        labels.type() != CV_16S || labels.cols != 1 || !cv::checkRange(samples) ||
        !cv::checkRange(labels, true, nullptr, 0, 2)) {
        return false;
    }
    clear();
    samples_ = samples;
    labels_ = labels;

    return true;
} catch (const cv::Exception&) {
    return false;
}

} // namespace fg

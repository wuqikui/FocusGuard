// ============================================================
// SampleCollector.cpp —— 样本采集器实现
// ============================================================

#include "core/SampleCollector.h"

namespace fg {

SampleCollector::SampleCollector(QObject* parent) : QObject(parent) {}

void SampleCollector::collect(const GeomFeatures& geom, const cv::Mat& frame,
                              const FeatureExtractor& extractor) {
    const int mode = mode_.load();
    if (mode < 1 || mode > 2 || !geom.faceValid || !geom.usableEyes || geom.eyeRects.size() < 2) {
        return;
    }
    // 特征提取放在锁外：耗时操作不扩大临界区
    const cv::Mat f1 = extractor.extract(frame(geom.eyeRects[0]));
    const cv::Mat f2 = extractor.extract(frame(geom.eyeRects[1]));
    if (f1.empty() || f2.empty()) {
        return;
    }
    const int label = mode - 1; // 1->睁眼(0)  2->闭眼(1)
    int openN = 0, closedN = 0;
    {
        std::lock_guard lock(mutex_);
        if (mode_.load() != mode) return;
        store_.add(f1, label);
        store_.add(f2, label);
        openN = store_.countOf(0);
        closedN = store_.countOf(1);
    }
    emit samplesChanged(openN, closedN);
}

int SampleCollector::countOf(int label) const {
    std::lock_guard lock(mutex_);
    return store_.countOf(label);
}

cv::Mat SampleCollector::featuresSnapshot() const {
    std::lock_guard lock(mutex_);
    return store_.samples().clone();
}

cv::Mat SampleCollector::labelsSnapshot() const {
    std::lock_guard lock(mutex_);
    return store_.labels().clone();
}

void SampleCollector::clear() {
    int openN = 0, closedN = 0;
    {
        std::lock_guard lock(mutex_);
        store_.clear();
        openN = store_.countOf(0);
        closedN = store_.countOf(1);
    }
    emit samplesChanged(openN, closedN);
}

bool SampleCollector::save(const std::string& path) const {
    std::lock_guard lock(mutex_);
    return store_.save(path);
}

bool SampleCollector::load(const std::string& path) {
    int openN = 0, closedN = 0;
    bool ok = false;
    {
        std::lock_guard lock(mutex_);
        SampleStore candidate;
        ok = candidate.load(path) && candidate.featureDim() == FeatureExtractor::kDim;
        if (ok) store_ = std::move(candidate);
        if (ok) {
            openN = store_.countOf(0);
            closedN = store_.countOf(1);
        }
    }
    if (ok) {
        emit samplesChanged(openN, closedN);
    }
    return ok;
}

} // namespace fg

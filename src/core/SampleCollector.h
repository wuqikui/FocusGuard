// ============================================================
// SampleCollector.h —— 眼部训练样本采集器
//
// 从 FocusPipeline 拆出的单一职责组件：
//   只负责“什么情况下把眼部 ROI 特征写入样本库”，
//   不关心帧从哪来、也不参与训练。
//
// 线程模型：
//   collect()      由管线线程高频调用（每处理帧一次）
//   其余接口       由 UI 线程调用（按钮触发）
//   内部以互斥量保护样本库，消除原实现中“采集线程写入
//   与训练线程读取 Mat”的潜在数据竞争
// ============================================================

#pragma once

#include <atomic>
#include <mutex>
#include <utility>

#include <QObject>

#include "core/FocusTypes.h"
#include "ml/FeatureExtractor.h"
#include "ml/SampleStore.h"

namespace fg {

class SampleCollector : public QObject {
    Q_OBJECT
  public:
    explicit SampleCollector(QObject* parent = nullptr);

    // 采集模式：0=停止 1=睁眼(label 0) 2=闭眼(label 1)
    void setMode(int mode) {
        std::lock_guard lock(mutex_);
        mode_.store(mode);
    }
    int mode() const noexcept { return mode_.load(); }

    // 管线线程调用：检出双眼且采集模式激活时提取特征入库
    void collect(const GeomFeatures& geom, const cv::Mat& frame, const FeatureExtractor& extractor);

    int countOf(int label) const;
    // 在同一临界区复制两张矩阵，保证每行与标签对应。
    std::pair<cv::Mat, cv::Mat> snapshot() const;
    void clear();
    bool save(const std::string& path) const;
    bool load(const std::string& path);

  signals:
    void samplesChanged(int openCount, int closedCount);

  private:
    std::atomic_int mode_{0};
    mutable std::mutex mutex_; // 保护 store_ 的跨线程访问
    SampleStore store_;
};

} // namespace fg

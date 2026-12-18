// ============================================================
// CaptureWorker.h —— 摄像头采集线程封装
//
// 职责单一：以独立 std::jthread 持续读取摄像头帧，
// 将帧以 shared_ptr<const Mat> 推入有界 FrameQueue。
// 不做任何算法处理，与管线线程完全解耦（生产者-消费者）。
// ============================================================

#pragma once

#include <atomic>
#include <functional>
#include <string>
#include <thread>

#include <opencv2/videoio.hpp>

#include "core/FrameQueue.h"

namespace fg {

class CaptureWorker {
public:
    // 摄像头打开失败/读取失败时回调（会在采集线程内被调用）
    using ErrorCallback = std::function<void(const std::string&)>;

    CaptureWorker(FrameQueue& queue, int cameraIndex, ErrorCallback onError);
    ~CaptureWorker();

    CaptureWorker(const CaptureWorker&) = delete;
    CaptureWorker& operator=(const CaptureWorker&) = delete;

    void start();                       // 启动采集线程
    void stop() noexcept;               // 请求停止并 join（RAII 兜底）
    bool isRunning() const noexcept { return running_.load(); }

    // 最近 1 秒的实测采集帧率（原子量，供状态栏读取）
    double captureFps() const noexcept { return fps_.load(std::memory_order_relaxed); }

private:
    void run(std::stop_token st);       // 线程主体

    FrameQueue&   queue_;
    int           cameraIndex_;
    ErrorCallback onError_;

    std::jthread           thread_;
    std::atomic_bool       running_{false};
    std::atomic_bool       stopFps_{false};
    std::atomic<double>    fps_{0.0};
};

} // namespace fg

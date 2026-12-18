// ============================================================
// CaptureWorker.cpp —— 采集线程实现
// ============================================================

#include "core/CaptureWorker.h"

#include <chrono>
#include <thread>

using namespace std::chrono_literals;

namespace fg {

CaptureWorker::CaptureWorker(FrameQueue& queue, int cameraIndex, ErrorCallback onError)
    : queue_(queue), cameraIndex_(cameraIndex), onError_(std::move(onError)) {}

CaptureWorker::~CaptureWorker() {
    stop();
}

void CaptureWorker::start() {
    if (running_.exchange(true)) {
        return; // 已在运行，幂等保护
    }
    stopFps_.store(false);
    thread_ = std::jthread([this](std::stop_token st) { run(std::move(st)); });
}

void CaptureWorker::stop() noexcept {
    if (!running_.exchange(false)) {
        return;
    }
    stopFps_.store(true);
    if (thread_.joinable()) {
        thread_.request_stop();
        thread_.join();
    }
}

void CaptureWorker::run(std::stop_token st) try {
    // --------------------------------------------------------
    // CAP_DSHOW：Windows 上 DirectShow 后端枚举/打开最快，
    // 且完全不依赖 FFmpeg 等第三方运行库（离线可运行的关键）
    // --------------------------------------------------------
    cv::VideoCapture cap(cameraIndex_, cv::CAP_DSHOW);
    if (!cap.isOpened()) cap.open(cameraIndex_, cv::CAP_ANY);
    if (!cap.isOpened()) {
        if (onError_) {
            onError_("无法打开摄像头（索引 " + std::to_string(cameraIndex_) +
                     "）。请检查设备是否被其他程序占用。");
        }
        running_.store(false);
        return;
    }

    // 固定工作分辨率：640x480 是检测精度与 CPU 耗时的平衡点
    cap.set(cv::CAP_PROP_FRAME_WIDTH, 640);
    cap.set(cv::CAP_PROP_FRAME_HEIGHT, 480);
    // 请求 30 FPS，状态栏显示实际读帧速度
    cap.set(cv::CAP_PROP_FPS, 30);

    // 帧率统计：滚动计数器，每秒刷新一次实测值
    int    frameCount = 0;
    auto   windowStart = std::chrono::steady_clock::now();
    int    consecutiveFailures = 0;   // 连续读取失败计数

    while (!st.stop_requested()) {
        auto frame = std::make_shared<cv::Mat>();
        if (!cap.read(*frame) || frame->empty()) {
            // 读取失败：可能是设备被抢占。短暂退避后重试，
            // 连续失败则回调报错并退出线程。
            if (++consecutiveFailures > 30) {
                if (onError_) {
                    onError_("摄像头连续读取失败，采集线程退出。");
                }
                break;
            }
            std::this_thread::sleep_for(50ms);
            continue;
        }
        consecutiveFailures = 0;

        queue_.push(std::move(frame));

        // ---- 帧率统计 ----
        ++frameCount;
        auto now = std::chrono::steady_clock::now();
        if (stopFps_.load() || now - windowStart >= 1s) {
            const double secs =
                std::chrono::duration<double>(now - windowStart).count();
            if (secs > 0.01) {
                fps_.store(frameCount / secs, std::memory_order_relaxed);
            }
            frameCount = 0;
            windowStart = now;
        }
    }

    cap.release();
    queue_.clear();
    running_.store(false);
} catch (const cv::Exception& e) {
    if (!st.stop_requested() && onError_) onError_(std::string("摄像头异常：") + e.what());
    running_.store(false);
}

} // namespace fg

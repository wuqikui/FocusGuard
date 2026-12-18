#pragma once
// ============================================================
// FrameQueue.h —— 有界阻塞帧队列（生产者：采集线程 / 消费者：管线线程）
//
// 设计要点：
//  1. 有界容量：防止 UI 卡顿时帧无限堆积导致内存膨胀（内存安全红线）
//  2. 满时丢弃最旧帧：实时应用的正确背压策略——宁可丢帧也不累积延迟
//  3. 元素为 shared_ptr<const cv::Mat>：跨线程零拷贝传递，且消费侧
//     只读，天然规避数据竞争
//  4. pop 支持 std::stop_token：配合 std::jthread 实现“停机即返回”，
//     不需要手动 join 等待标志位
// ============================================================

#include <condition_variable>
#include <cstddef>
#include <deque>
#include <memory>
#include <mutex>

#include <opencv2/core.hpp>

namespace fg {

class FrameQueue {
  public:
    using FramePtr = std::shared_ptr<const cv::Mat>;

    explicit FrameQueue(std::size_t capacity = 4) : capacity_(capacity ? capacity : 1) {}

    // 阻塞入队；队列满时丢弃最旧帧以保证最新帧优先（返回是否丢弃）
    bool push(FramePtr frame) {
        bool dropped = false;
        {
            std::lock_guard lock(mutex_);
            while (queue_.size() >= capacity_) {
                queue_.pop_front();
                dropped = true;
            }
            queue_.push_back(std::move(frame));
        }
        cv_.notify_one();
        return dropped;
    }

    // 阻塞出队；收到 stop 请求时立即返回空指针，工作线程据此退出
    FramePtr pop(std::stop_token st) {
        std::unique_lock lock(mutex_);
        if (!cv_.wait(lock, st, [this] { return !queue_.empty(); })) {
            return nullptr; // 停机请求：队列仍为空
        }
        if (st.stop_requested())
            return nullptr;
        FramePtr f = std::move(queue_.front());
        queue_.pop_front();
        return f;
    }

    // 清空队列（停止采集时调用，避免残留帧误导下一次会话）
    void clear() {
        std::lock_guard lock(mutex_);
        queue_.clear();
    }

  private:
    std::size_t capacity_;
    std::deque<FramePtr> queue_;
    mutable std::mutex mutex_;
    std::condition_variable_any cv_;
};

} // namespace fg

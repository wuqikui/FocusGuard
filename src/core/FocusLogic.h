// ============================================================
// FocusLogic.h —— 专注度评分平滑与事件状态机
//
// 职责：
//  1. 对管线产出的原始专注分做指数滑动平均（EMA），抑制单帧抖动
//  2. 状态机判定事件：离席 / 回座 / 疲劳闭眼 / 分心 / 久坐提醒，
//     每类事件带独立冷却时间，避免重复轰炸
//  3. 维护两条时间序列：明细曲线（供 UI 实时绘制）与
//     分钟级聚合（供 DFT 频谱分析与会话统计）
//
// 线程模型：管线线程调用 onSample/drainEvents，UI 线程调用
// series/minuteSeries/focusScore，内部以互斥量保护全部可变状态。
// ============================================================

#pragma once

#include <deque>
#include <mutex>
#include <utility>
#include <vector>

#include "core/FocusTypes.h"

namespace fg {

class FocusLogic {
  public:
    // 由管线线程每处理帧调用一次
    // rawScore: [0,100] 未平滑的当帧专注分；faceValid=false 时不更新 EMA
    // rawScore < 0 表示当前帧无法评分，仍处理离席、头姿和久坐。
    void onSample(std::int64_t tMs, bool faceValid, bool eyesOpen, float distractScore, float rawScore,
                  int awayMs = 4000, int eyeMs = 1500, int headMs = 3000, int breakMin = 45,
                  int cooldown = 0);

    // 取走累积的事件（每次调用后清空），供管线转发到 UI
    std::vector<EventRecord> drainEvents();

    // ---- UI 读取接口（线程安全）----
    float focusScore() const;                                   // 当前 EMA 专注分
    bool isAway() const;                                        // 当前是否离席
    std::int64_t continuousWorkMs(std::int64_t nowMs) const;    // 连续工作时长
    using SeriesPoint = std::pair<std::int64_t, float>;         // (epochMs, score)
    std::vector<SeriesPoint> series(std::int64_t lastMs) const; // 最近一段明细

    struct MinuteStat {
        std::int64_t minuteEpochSec; // 该分钟的起始 epoch 秒
        float avgScore;              // 分钟内平均专注分
        int samples = 1;
    };
    std::vector<MinuteStat> minuteSeries() const;

    void reset(); // 开始新会话

  private:
    void raiseEvent(std::int64_t tMs, FocusEvent type, double detail, std::int64_t cooldownMs);
    std::int64_t workMsLocked(std::int64_t nowMs) const; // 须在持锁时调用

    mutable std::mutex mutex_;
    float emaScore_ = 0.0f; // EMA 平滑后的专注分
    bool away_ = false;     // 当前离席状态

    std::int64_t lastSampleMs_ = 0;
    std::int64_t sessionStartMs_ = 0;
    std::int64_t awayAccumMs_ = 0;   // 累计离席时长（从连续工作时间里扣除）
    std::int64_t noFaceSinceMs_ = 0; // 连续无人脸的起始时刻，0=有人脸

    std::int64_t eyesClosedSinceMs_ = 0;   // 连续闭眼起始，0=睁眼
    std::int64_t lastEyesClosedEvtMs_ = 0; // 上次疲劳事件时刻（冷却）
    std::int64_t distractSinceMs_ = 0;     // 连续分心起始，0=专注
    std::int64_t lastDistractEvtMs_ = 0;
    std::int64_t lastBreakEvtMs_ = 0;

    std::deque<EventRecord> pendingEvents_; // 待 UI 消费的事件

    // 明细曲线：约 5Hz 采样，保留 5 分钟
    std::deque<SeriesPoint> series_;
    std::int64_t lastSeriesMs_ = 0;
    // 分钟聚合：保留 8 小时
    std::deque<MinuteStat> minutes_;
};

} // namespace fg

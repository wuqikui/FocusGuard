// ============================================================
// FocusLogic.cpp —— 专注度平滑与事件状态机实现
// ============================================================

#include "core/FocusLogic.h"

#include <algorithm>

namespace fg {

// ------------------------- 可调参数 -------------------------
namespace {
constexpr int   kAwayEnterMs      = 4000;   // 连续无人脸多久判定离席
constexpr int   kFatigueMs        = 1500;   // 连续闭眼多久判定疲劳
constexpr int   kFatigueCooldown  = 10000;  // 疲劳事件冷却
constexpr float kDistractThresh   = 0.5f;   // 分心分阈值
constexpr int   kDistractHoldMs   = 3000;   // 分心需持续多久
constexpr int   kDistractCooldown = 15000;  // 分心事件冷却
constexpr int   kBreakAfterMs     = 45 * 60 * 1000; // 连续工作 45 分钟
constexpr int   kBreakCooldown    = 30 * 60 * 1000; // 久坐提醒冷却
constexpr float kEmaAlpha         = 0.25f;  // EMA 新样本权重
constexpr int   kSeriesSampleMs   = 200;    // 明细曲线采样间隔
constexpr int   kSeriesKeepMs     = 5 * 60 * 1000;
constexpr int   kMinutesKeep      = 8 * 60; // 分钟统计保留条数
} // namespace

void FocusLogic::reset() {
    std::lock_guard lock(mutex_);
    emaScore_ = 0.0f;
    away_ = false;
    hasFace_ = false;
    lastSeriesMs_ = 0;
    lastSampleMs_ = 0;
    sessionStartMs_ = 0;
    awayAccumMs_ = 0;
    noFaceSinceMs_ = 0;
    eyesClosedSinceMs_ = 0;
    lastEyesClosedEvtMs_ = 0;
    distractSinceMs_ = 0;
    lastDistractEvtMs_ = 0;
    lastBreakEvtMs_ = 0;
    pendingEvents_.clear();
    series_.clear();
    minutes_.clear();
}

void FocusLogic::onSample(std::int64_t tMs, bool faceValid, bool eyesOpen,
                          float distractScore, float rawScore) {
    std::lock_guard lock(mutex_);

    if (sessionStartMs_ == 0) {
        sessionStartMs_ = tMs;
    }
    const std::int64_t dt = (lastSampleMs_ == 0) ? 0 : (tMs - lastSampleMs_);
    lastSampleMs_ = tMs;

    // ---- 1. 离席 / 回座状态切换 ----
    if (dt > 1200 || dt < 0) {
        eyesClosedSinceMs_ = distractSinceMs_ = noFaceSinceMs_ = 0;
        if (dt > 0) awayAccumMs_ += dt;
    }
    if (!faceValid) {
        eyesClosedSinceMs_ = distractSinceMs_ = 0;
        if (noFaceSinceMs_ == 0) {
            noFaceSinceMs_ = tMs;
        }
        if (!away_ && tMs - noFaceSinceMs_ >= kAwayEnterMs) {
            away_ = true;
            raiseEvent(tMs, FocusEvent::Away,
                       (tMs - noFaceSinceMs_) / 1000.0, 0);
        }
        // 离席期间的时长累加，供“连续工作时长”扣除
        if (away_ && dt > 0 && dt <= 1200) {
            awayAccumMs_ += dt;
        }
        hasFace_ = false;
        return; // 离席时冻结专注分，不产生疲劳/分心事件
    }

    if (away_) {
        if (noFaceSinceMs_ && tMs - noFaceSinceMs_ >= 60000) {
            sessionStartMs_ = tMs;
            awayAccumMs_ = lastBreakEvtMs_ = 0;
        }
        away_ = false;
        raiseEvent(tMs, FocusEvent::BackToFocus, 0.0, 0);
    }
    noFaceSinceMs_ = 0;
    hasFace_ = true;

    // ---- 2. EMA 平滑（仅在有脸时更新，避免离席拉低分数）----
    if (rawScore >= 0) {
        emaScore_ = minutes_.empty() ? rawScore : emaScore_ * (1.0f - kEmaAlpha) + rawScore * kEmaAlpha;

        // ---- 3. 明细曲线（限频采样）----
        if (tMs - lastSeriesMs_ >= kSeriesSampleMs) {
            lastSeriesMs_ = tMs;
            series_.emplace_back(tMs, emaScore_);
            while (!series_.empty() && tMs - series_.front().first > kSeriesKeepMs) {
                series_.pop_front();
            }
        }

        // ---- 4. 分钟聚合（按 epoch 分钟归桶）----
        const std::int64_t bucket = tMs / 60000;
        if (!minutes_.empty() && minutes_.back().minuteEpochSec == bucket * 60) {
            // 滚动平均，避免保存全部样本
            MinuteStat& m = minutes_.back();
            m.avgScore += (emaScore_ - m.avgScore) / ++m.samples;
        } else {
            minutes_.push_back({bucket * 60, emaScore_});
            while (minutes_.size() > static_cast<std::size_t>(kMinutesKeep)) {
                minutes_.pop_front();
            }
        }

    }

    // ---- 5. 疲劳闭眼判定 ----
    if (!eyesOpen) {
        if (eyesClosedSinceMs_ == 0) {
            eyesClosedSinceMs_ = tMs;
        }
        if (tMs - eyesClosedSinceMs_ >= kFatigueMs) {
            raiseEvent(tMs, FocusEvent::EyesClosed,
                       (tMs - eyesClosedSinceMs_) / 1000.0, kFatigueCooldown);
            // 事件触发后重置连续闭眼计时，进入下一轮观察
            eyesClosedSinceMs_ = tMs;
        }
    } else {
        eyesClosedSinceMs_ = 0;
    }

    // ---- 6. 分心判定（视线偏移 / 头姿偏转）----
    if (distractScore >= kDistractThresh) {
        if (distractSinceMs_ == 0) {
            distractSinceMs_ = tMs;
        }
        if (tMs - distractSinceMs_ >= kDistractHoldMs) {
            raiseEvent(tMs, FocusEvent::Distracted,
                       (tMs - distractSinceMs_) / 1000.0, kDistractCooldown);
            distractSinceMs_ = tMs;
        }
    } else {
        distractSinceMs_ = 0;
    }

    // ---- 7. 久坐提醒（离席时间不计入连续工作）----
    const std::int64_t workMs = workMsLocked(tMs);
    if (workMs >= kBreakAfterMs) {
        raiseEvent(tMs, FocusEvent::BreakDue, workMs / 60000.0, kBreakCooldown);
    }
}

std::int64_t FocusLogic::workMsLocked(std::int64_t nowMs) const {
    // 前置条件：调用方已持有 mutex_（非递归锁，切勿重复加锁）
    if (sessionStartMs_ == 0) {
        return 0;
    }
    return std::max<std::int64_t>(0, nowMs - sessionStartMs_ - awayAccumMs_);
}

void FocusLogic::raiseEvent(std::int64_t tMs, FocusEvent type, double detail,
                            std::int64_t cooldownMs) {
    // 冷却检查：同类型事件在冷却期内不重复触发
    std::int64_t lastMs = 0;
    switch (type) {
        case FocusEvent::EyesClosed: lastMs = lastEyesClosedEvtMs_; break;
        case FocusEvent::Distracted: lastMs = lastDistractEvtMs_;   break;
        case FocusEvent::BreakDue:   lastMs = lastBreakEvtMs_;      break;
        default: break; // 离席/回座无冷却（状态切换型事件）
    }
    if (cooldownMs > 0 && lastMs != 0 && tMs - lastMs < cooldownMs) {
        return;
    }
    switch (type) {
        case FocusEvent::EyesClosed: lastEyesClosedEvtMs_ = tMs; break;
        case FocusEvent::Distracted: lastDistractEvtMs_ = tMs;   break;
        case FocusEvent::BreakDue:   lastBreakEvtMs_ = tMs;      break;
        default: break;
    }
    pendingEvents_.push_back({type, tMs, detail});
}

std::vector<EventRecord> FocusLogic::drainEvents() {
    std::lock_guard lock(mutex_);
    std::vector<EventRecord> out(std::make_move_iterator(pendingEvents_.begin()),
                                 std::make_move_iterator(pendingEvents_.end()));
    pendingEvents_.clear();
    return out;
}

float FocusLogic::focusScore() const {
    std::lock_guard lock(mutex_);
    return emaScore_;
}

bool FocusLogic::isAway() const {
    std::lock_guard lock(mutex_);
    return away_;
}

std::int64_t FocusLogic::continuousWorkMs(std::int64_t nowMs) const {
    std::lock_guard lock(mutex_);
    return workMsLocked(nowMs);
}

std::vector<FocusLogic::SeriesPoint> FocusLogic::series(std::int64_t lastMs) const {
    std::lock_guard lock(mutex_);
    std::vector<SeriesPoint> out;
    out.reserve(series_.size());
    for (const auto& p : series_) {
        if (lastMs <= 0 || p.first >= lastMs) {
            out.push_back(p);
        }
    }
    return out;
}

std::vector<FocusLogic::MinuteStat> FocusLogic::minuteSeries() const {
    std::lock_guard lock(mutex_);
    return {minutes_.begin(), minutes_.end()};
}

} // namespace fg

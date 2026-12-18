#include "core/Behavior.h"
#include <algorithm>
#include <cmath>

namespace fg {
Observation Behavior::fuse(const GeomFeatures& g, const Preferences& p, int svm) {
    Observation o;
    if (!g.faceValid)
        return o;
    if (g.pose) {
        float tilt = g.pitch - p.pitch;
        o.lookingDown = tilt > std::max(9.f, p.down * .65f);
        const float yaw = std::abs(g.yaw - p.yaw) / (p.turn * (p.mode == 2   ? .8f
                                                               : p.mode == 1 ? 1.3f
                                                                             : 1.f));
        float pitch = tilt < 0 ? -tilt / 25 : tilt / p.down;
        if (tilt > 0 && p.mode == 1)
            pitch = 0; // 阅读允许低头
        if (tilt > 0 && p.mode == 3)
            pitch *= .55f;
        o.distract = std::min(1.f, .5f * std::max({yaw, pitch, std::abs(g.roll - p.roll) / 22.f}));
    } else if (g.eyesValid && g.points.empty()) {
        o.distract = std::min(1.f, std::abs(g.eyeAngleDeg) / 35.f);
    }
    if (!g.usableEyes)
        return o;
    float votes = 0, weights = 0;
    if (g.ear >= 0) {
        votes += .35f * std::clamp((g.ear - p.closed) / std::max(.035f, p.open - p.closed), 0.f, 1.f);
        weights += .35f;
    }
    if (g.cnn >= 0) {
        votes += .55f * g.cnn;
        weights += .55f;
    }
    if (p.personal && svm >= 0) {
        votes += .25f * svm;
        weights += .25f;
    }
    if (weights > 0) {
        float value = votes / weights;
        if (value >= .61f)
            o.eye = 1;
        if (value <= .39f)
            o.eye = 0;
    }
    return o;
}

Trends Behavior::step(int64_t t, const Observation& o, const GeomFeatures& g, const Scene& s,
                      const Preferences& p) {
    Trends result;
    if (previous_ && t < previous_)
        *this = Behavior{};
    auto dt = t - previous_;
    if (!previous_ || dt > 500) {
        shut_ = 0;
        since_.fill(0);
        previousEye_ = -1;
        lastWide_ = mouthMs_ = 0;
    }
    if (previousEye_ >= 0 && o.eye >= 0 && dt > 0)
        window_.push_back({t, dt, previousEye_ == 0});
    if (o.eye == 0 && !shut_)
        shut_ = t;
    if (o.eye != 0) {
        if (o.eye == 1 && shut_ && t - shut_ >= 70 && t - shut_ <= 500)
            blinks_.emplace_back(t, int(t - shut_));
        shut_ = 0;
    }
    previous_ = t;
    previousEye_ = o.eye;
    const auto start = t - 60000;
    while (!window_.empty() && window_.front().end <= start)
        window_.pop_front();
    while (!blinks_.empty() && blinks_.front().first <= start)
        blinks_.pop_front();
    while (!yawns_.empty() && yawns_.front() <= start)
        yawns_.pop_front();
    int valid = 0, closed = 0;
    for (const auto& x : window_) {
        auto length = std::min(x.duration, x.end - start);
        valid += length;
        if (x.closed)
            closed += length;
    }
    result.validSeconds = valid / 1000.f;
    if (valid >= 15000)
        result.perclos = 100.f * closed / valid;
    result.blinks = int(blinks_.size());
    for (auto& blink : blinks_)
        result.blinkMs += blink.second;
    if (result.blinks)
        result.blinkMs /= result.blinks;

    auto hold = [&](FocusEvent event, bool condition, int ms, double value) {
        const auto i = static_cast<int>(event);
        if (!condition) {
            since_[i] = 0;
            return false;
        }
        if (!since_[i])
            since_[i] = t;
        if (t - since_[i] < ms)
            return false;
        if (last_[i] < since_[i] && (!last_[i] || t - last_[i] >= p.cooldown * 1000)) {
            result.events.push_back({event, t, value});
            last_[i] = t;
        }
        return true;
    };
    // 双阈值避免临界抖动。短暂丢点只暂停，缺失时长不计入张口时间。
    if (t - lastWide_ > 250) {
        lastWide_ = mouthMs_ = 0;
        previousWide_ = false;
    }
    const bool wide = g.faceValid && g.mar >= (lastWide_ ? .28f : Trends::mouthOpen);
    if (wide) {
        lastWide_ = t;
        if (previousWide_ && mouthMs_ < Trends::yawnMs) {
            mouthMs_ += int(dt);
            if (mouthMs_ >= Trends::yawnMs) {
                yawns_.push_back(t);
                auto& last = last_[static_cast<int>(FocusEvent::Yawn)];
                if (!last || t - last >= p.cooldown * 1000) {
                    result.events.push_back({FocusEvent::Yawn, t, g.mar});
                    last = t;
                }
            }
        }
    }
    previousWide_ = wide;
    result.mouthMs = mouthMs_;
    result.yawns = int(yawns_.size());
    result.tired = result.perclos >= 25 || result.yawns >= 3;
    hold(FocusEvent::Fatigue, g.faceValid && o.eye >= 0 && result.tired, 3000, result.perclos);
    hold(FocusEvent::Phone, p.phone && o.lookingDown && !s.phone.empty(), p.mode == 3 ? 2000 : 4000, 0);
    hold(FocusEvent::Posture, p.posture && s.shoulders && s.tilt > 14, 6000, s.tilt);
    return result;
}
} // namespace fg

#pragma once
#include "vision/DeepVision.h"
#include <array>
#include <deque>

namespace fg {
struct Preferences {
    int mode = 0;
    bool phone = true, posture = true, marks = false, personal = true;
    int eyesMs = 1500, awayMs = 4000, distractMs = 3000, breakMin = 45, cooldown = 15;
    float open = .30f, closed = .12f, pitch = 0, yaw = 0, roll = 0, width = 0;
    float turn = 28, down = 18;
    std::array<bool, 9> alerts{true, true, true, true, true, true, true, true, true};
};

struct Observation {
    int eye = -1; // unknown, closed, open
    float distract = 0;
    bool lookingDown = false;
};
struct Trends {
    float perclos = -1, validSeconds = 0;
    int blinks = 0, yawns = 0, blinkMs = 0;
    static constexpr int yawnMs = 1200;
    static constexpr float mouthOpen = .38f;
    int mouthMs = 0;
    bool tired = false;
    std::vector<EventRecord> events;
};
class Behavior {
  public:
    static Observation fuse(const GeomFeatures&, const Preferences&, int svm);
    Trends step(int64_t, const Observation&, const GeomFeatures&, const Scene&, const Preferences&);

  private:
    struct Segment {
        int64_t end, duration;
        bool closed;
    };
    std::deque<Segment> window_;
    std::deque<std::pair<int64_t, int>> blinks_;
    std::deque<int64_t> yawns_;
    int64_t previous_ = 0, shut_ = 0;
    int previousEye_ = -1;
    std::array<int64_t, 9> since_{}, last_{};
    int64_t lastWide_ = 0;
    int mouthMs_ = 0;
    bool previousWide_ = false;
};
} // namespace fg

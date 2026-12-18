#pragma once
#include "core/FocusTypes.h"
#include <opencv2/dnn.hpp>
#include <opencv2/objdetect.hpp>
#include <future>

namespace fg {
struct Scene {
    int64_t time = 0;
    bool phoneChecked = false, shoulders = false;
    cv::Rect phone;
    cv::Point2f left, right;
    float tilt = 0;
};

class DeepVision {
  public:
    explicit DeepVision(const std::string& dir);
    bool available() const { return !detector_.empty(); }
    bool landmarks() const { return !pfld_.empty(); }
    bool eyes() const { return !eye_.empty(); }
    bool phones() const { return !phone_.empty(); }
    bool posture() const { return !body_.empty(); }
    GeomFeatures detect(const cv::Mat&, cv::Rect&);
    Scene inspect(const cv::Mat&, cv::Rect, int64_t, bool, bool);
    Scene update(const cv::Mat&, cv::Rect, int64_t, bool, bool);
    void reset();

  private:
    cv::Ptr<cv::FaceDetectorYN> detector_;
    cv::dnn::Net pfld_, eye_, phone_, body_;
    Scene recent_;
    int64_t lastJob_ = 0;
    std::future<Scene> job_;
};
} // namespace fg

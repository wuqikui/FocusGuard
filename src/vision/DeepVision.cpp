#include "vision/DeepVision.h"
#include "vision/FaceTracker.h"
#include <opencv2/calib3d.hpp>
#include <opencv2/imgproc.hpp>
#include <filesystem>
#include <iostream>

namespace fg {
namespace {
using namespace cv;
dnn::Net loadNet(const std::string& name, Size size) {
    if (!std::filesystem::exists(name))
        return {};
    try {
        auto net = dnn::readNetFromONNX(name);
        net.setPreferableBackend(dnn::DNN_BACKEND_OPENCV);
        net.setPreferableTarget(dnn::DNN_TARGET_CPU);
        net.setInput(dnn::blobFromImage(Mat::zeros(size, CV_8UC3)));
        net.forward();
        return net;
    } catch (const Exception& e) {
        std::cerr << name << ": " << e.what() << '\n';
        return {};
    }
}

void estimatePose(GeomFeatures& g, Size size) {
    const auto& p = g.points;
    // Coordinates use the camera convention (y down, positive z away).
    const std::vector<Point3d> model{{0, 0, 0},        {0, 330, 65},     {-225, -170, 135},
                                     {225, -170, 135}, {-150, 150, 125}, {150, 150, 125}};
    std::vector<Point2d> image;
    for (int i : {54, 16, 60, 72, 76, 82})
        image.emplace_back(p[i]);
    double f = size.width;
    Matx33d K(f, 0, f / 2, 0, f, size.height / 2., 0, 0, 1);
    Vec3d rotation, translation;
    if (!solvePnP(model, image, K, noArray(), rotation, translation, false, SOLVEPNP_SQPNP) ||
        translation[2] <= 0)
        return;
    Matx33d R;
    Rodrigues(rotation, R);
    g.pitch = atan2(R(2, 1), R(2, 2)) * 180 / CV_PI;
    g.yaw = asin(std::clamp(-R(2, 0), -1., 1.)) * 180 / CV_PI;
    g.roll = atan2(R(1, 0), R(0, 0)) * 180 / CV_PI;
    g.pose = std::abs(g.pitch) < 75 && std::abs(g.roll) < 75;
}
} // namespace

DeepVision::DeepVision(const std::string& dir) {
    const auto name = dir + "/yunet.onnx";
    if (std::filesystem::exists(name))
        try {
            detector_ = FaceDetectorYN::create(name, "", {320, 240}, .76f, .3f, 500,
                                               dnn::DNN_BACKEND_OPENCV, dnn::DNN_TARGET_CPU);
            Mat test;
            detector_->detect(Mat::zeros(240, 320, CV_8UC3), test);
        } catch (const Exception& e) {
            std::cerr << e.what();
            detector_.release();
        }
    pfld_ = loadNet(dir + "/pfld_landmark.onnx", {112, 112});
    eye_ = loadNet(dir + "/ocec_s.onnx", {40, 24});
    phone_ = loadNet(dir + "/yolov8n.onnx", {640, 640});
    body_ = loadNet(dir + "/yolov8n-pose.onnx", {640, 640});
}

GeomFeatures DeepVision::detect(const Mat& frame, Rect& face) {
    face = {};
    GeomFeatures g;
    if (!available() || frame.empty())
        return g;
    Mat input, faces;
    double scale = std::min(1., 320. / frame.cols);
    resize(frame, input, {}, scale, scale, INTER_AREA);
    detector_->setInputSize(input.size());
    detector_->detect(input, faces);
    Rect bounds(0, 0, frame.cols, frame.rows);
    for (int i = 0; i < faces.rows; ++i) {
        const float* r = faces.ptr<float>(i);
        Rect candidate = Rect(cvRound(r[0] / scale), cvRound(r[1] / scale), cvRound(r[2] / scale),
                              cvRound(r[3] / scale)) &
                         bounds;
        if (candidate.area() > face.area())
            face = candidate;
    }
    if (face.empty())
        return g;
    g.faceValid = true;
    g.faceWidthRatio = float(face.width) / frame.cols;
    FaceTracker::locateEyeRegions(frame, face, g);
    if (!landmarks() || face.width < 72)
        return g;
    int side = cvRound(1.1 * std::max(face.width, face.height));
    Rect roi =
        Rect(face.x + (face.width - side) / 2, face.y + (face.height - side) / 2, side, side) & bounds;
    pfld_.setInput(dnn::blobFromImage(frame(roi), 1. / 255, {112, 112}));
    std::vector<Mat> outputs;
    pfld_.forward(outputs, pfld_.getUnconnectedOutLayersNames());
    for (const Mat& out : outputs) {
        if (out.total() != 196 || !checkRange(out))
            continue;
        const float* v = out.ptr<float>();
        for (int i = 0; i < 98; ++i)
            g.points.emplace_back(roi.x + roi.width * v[2 * i], roi.y + roi.height * v[2 * i + 1]);
    }
    if (g.points.size() != 98)
        return g;
    auto& p = g.points;
    auto dist = [&](int a, int b) { return float(norm(p[a] - p[b])); };
    g.eyeRects.clear();
    g.usableEyes = false;
    // 打哈欠时可能眯眼，先独立计算内唇开合度。
    if (dist(88, 92) >= 5)
        g.mar = (dist(89, 95) + dist(90, 94) + dist(91, 93)) / (3 * dist(88, 92));
    if (dist(60, 72) < face.width * .32f)
        return g;
    float sum = 0, prediction = 0;
    for (int i : {60, 68}) {
        float w = dist(i, i + 4);
        if (w < 10)
            return g;
        sum += (dist(i + 1, i + 7) + dist(i + 2, i + 6) + dist(i + 3, i + 5)) / (3 * w);
        auto mid = (p[i] + p[i + 4]) * .5f;
        Rect eye(cvRound(mid.x - .68f * w), cvRound(mid.y - .405f * w), cvRound(1.36f * w),
                 cvRound(.81f * w));
        if ((eye & bounds) != eye)
            return g;
        g.eyeRects.push_back(eye);
    }
    g.ear = sum / 2;
    estimatePose(g, frame.size());
    g.eyesValid = true;
    g.eyeAngleDeg = g.roll;
    if (g.pose && std::abs(g.yaw) > 48)
        return g;
    float first = -1;
    for (auto eye : g.eyeRects) {
        Scalar mean, sd;
        meanStdDev(frame(eye), mean, sd);
        if (sd[1] < 6 || mean[1] < 18 || mean[1] > 242)
            return g;
        if (eyes()) {
            eye_.setInput(dnn::blobFromImage(frame(eye), 1. / 255, {40, 24}, {}, true));
            float prob = eye_.forward().ptr<float>()[0];
            if (first >= 0 && std::abs(prob - first) > .65f)
                prediction = -10;
            first = prob;
            prediction += prob;
        }
    }
    if (eyes() && prediction >= 0)
        g.cnn = prediction / 2;
    g.usableEyes = true;
    return g;
}

// COCO output is channel-major. Select the phone nearest the monitored face
// and associate shoulders by nose position to avoid tracking a bystander.
Scene DeepVision::inspect(const Mat& frame, Rect face, int64_t t, bool phonesOn, bool bodyOn) {
    Scene s;
    s.time = t;
    float k = 640.f / std::max(frame.cols, frame.rows);
    Mat padded(640, 640, CV_8UC3, Scalar::all(114));
    Rect box(0, 0, cvRound(frame.cols * k), cvRound(frame.rows * k));
    box.x = (640 - box.width) / 2;
    box.y = (640 - box.height) / 2;
    resize(frame, padded(box), box.size());
    Mat blob = dnn::blobFromImage(padded, 1. / 255, {}, {}, true);
    auto xy = [&](float x, float y) { return Point2f((x - box.x) / k, (y - box.y) / k); };
    Point2f center(face.x + face.width * .5f, face.y + face.height * .5f);
    if (phonesOn && phones()) {
        phone_.setInput(blob);
        Mat out = phone_.forward().reshape(1, 84);
        s.phoneChecked = true;
        double nearest = 2.3 * face.width;
        for (int i = 0; i < out.cols; ++i) {
            if (out.at<float>(71, i) < .36f)
                continue; // 4 + COCO cell phone (67)
            auto c = xy(out.at<float>(0, i), out.at<float>(1, i));
            double d = norm(c - center);
            if (d >= nearest)
                continue;
            nearest = d;
            float w = out.at<float>(2, i) / k, h = out.at<float>(3, i) / k;
            s.phone = Rect(c.x - w / 2, c.y - h / 2, w, h) & Rect(0, 0, frame.cols, frame.rows);
        }
    }
    if (bodyOn && posture()) {
        body_.setInput(blob);
        Mat out = body_.forward().reshape(1, 56);
        float best = .4f;
        for (int i = 0; i < out.cols; ++i) {
            auto v = [&](int j) { return out.at<float>(j, i); };
            if (v(4) <= best || v(7) < .4f || v(22) < .5f || v(25) < .5f ||
                norm(xy(v(5), v(6)) - center) > face.width * .8f)
                continue;
            auto a = xy(v(20), v(21)), b = xy(v(23), v(24));
            if (norm(a - b) < face.width * .65f)
                continue;
            best = v(4);
            s.left = a;
            s.right = b;
            s.shoulders = true;
            s.tilt = atan2(std::abs(a.y - b.y), std::abs(a.x - b.x)) * 180 / CV_PI;
        }
    }
    return s;
}

void DeepVision::reset() {
    if (job_.valid())
        job_.wait();
    job_ = {};
    recent_ = {};
    lastJob_ = 0;
}

Scene DeepVision::update(const Mat& frame, Rect face, int64_t t, bool phone, bool body) {
    if (job_.valid() && job_.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
        try {
            recent_ = job_.get();
        } catch (const Exception& e) {
            std::cerr << e.what();
            recent_ = {};
        }
    }
    if (face.empty() || (!phone && !body)) {
        recent_ = {};
        return {};
    }
    if (!job_.valid() && t - lastJob_ >= 550) {
        lastJob_ = t;
        job_ = std::async(std::launch::async, [this, frame, face, t, phone, body] {
            return inspect(frame, face, t, phone, body);
        });
    }
    return t - recent_.time < 1400 ? recent_ : Scene{};
}
} // namespace fg

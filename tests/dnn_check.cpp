#include "vision/DeepVision.h"
#include <opencv2/imgcodecs.hpp>
#include <iostream>
int main(int argc, char** argv) {
    cv::setNumThreads(4);
    fg::DeepVision vision("models");
    std::cout << "YuNet PFLD OCEC phone body: " << vision.available() << vision.landmarks()
              << vision.eyes() << vision.phones() << vision.posture() << std::endl;
    if (!vision.available() || !vision.landmarks() || !vision.eyes() || !vision.phones() ||
        !vision.posture())
        return 1;
    if (argc < 2)
        return 0;
    auto photo = cv::imread(argv[1]);
    if (photo.empty())
        return 2;
    cv::Rect face;
    auto g = vision.detect(photo, face);
    auto s = vision.inspect(photo, face, 1, true, true);
    std::cout << "Face " << face << " landmarks " << g.points.size() << " EAR " << g.ear << " MAR "
              << g.mar << " pitch yaw roll " << g.pitch << " " << g.yaw << " " << g.roll << " eye "
              << g.cnn << " phone " << s.phone << " shoulders " << s.shoulders << " tilt " << s.tilt
              << std::endl;
    return g.points.size() == 98 && g.cnn >= 0 && g.cnn <= 1 && g.pose && s.phoneChecked ? 0 : 3;
}

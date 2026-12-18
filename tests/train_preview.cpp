// Offline Qt integration test. Replace the camera with repeated frames from
// one local photo. This tests label routing, not classifier accuracy.
#include <QApplication>
#include <QPushButton>
#include <QTimer>
#include <opencv2/imgcodecs.hpp>
#include "ui/TrainTab.h"

namespace {
cv::Mat photo;
}

// The static linker uses this test double in place of CaptureWorker.cpp.
namespace fg {
CaptureWorker::CaptureWorker(FrameQueue& q, int index, ErrorCallback error)
    : queue_(q), cameraIndex_(index), onError_(std::move(error)) {}
CaptureWorker::~CaptureWorker() { stop(); }
void CaptureWorker::start() {
    thread_ = std::jthread([this](std::stop_token st) {
        while (!st.stop_requested()) {
            queue_.push(std::make_shared<const cv::Mat>(photo));
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    });
}
void CaptureWorker::stop() noexcept {
    if (thread_.joinable()) {
        thread_.request_stop();
        thread_.join();
    }
    queue_.clear();
}
}

int main(int argc, char** argv) {
    qputenv("OPENCV_OPENCL_RUNTIME", "disabled");
    QApplication app(argc, argv);
    if (argc != 2 || (photo = cv::imread(argv[1])).empty()) return 2;
    fg::FocusPipeline pipe("models");
    fg::TrainTab tab(pipe);
    tab.resize(1080, 640);
    tab.show();
    auto find = [&](QString prefix) -> QPushButton* {
        for (auto* b : tab.findChildren<QPushButton*>())
            if (b->text().startsWith(prefix)) return b;
        return nullptr;
    };
    auto* start = find("开启训练预览");
    auto* open = find("采集睁眼");
    auto* closed = find("采集闭眼");
    auto* train = find("训练模型");
    if (!start || !open || !closed || !train || train->isEnabled()) return 3;
    start->click();
    QTimer::singleShot(1500, &tab, [&] {
        if (!open->isEnabled() || pipe.sampleCount(0)) return app.exit(4);
        open->click();
    });
    QTimer::singleShot(2600, &tab, [&] {
        if (pipe.sampleCount(0)) app.exit(5);
    });
    int first = 0;
    QTimer::singleShot(7400, &tab, [&] {
        first = pipe.sampleCount(0);
        if (first < 24 || pipe.sampleCount(1) || !closed->isEnabled()) return app.exit(6);
        closed->click();
    });
    QTimer::singleShot(13400, &tab, [&] {
        tab.closePreview();
        std::printf("open=%d closed=%d train=%d\n", pipe.sampleCount(0),
                    pipe.sampleCount(1), train->isEnabled());
        app.exit(pipe.sampleCount(0) == first && pipe.sampleCount(1) >= 24 &&
                 train->isEnabled() && !pipe.isRunning() && pipe.minuteSeries().empty() ? 0 : 7);
    });
    return app.exec();
}

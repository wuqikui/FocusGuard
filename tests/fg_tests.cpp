// ============================================================
// fg_tests.cpp —— FocusGuard 纯逻辑单元测试
//
// 覆盖范围（不依赖 GUI 与摄像头）：
//   FocusLogic        EMA 收敛 / 离席回座 / 疲劳冷却 / 连续工时
//   FrameQueue        先进先出 / 满时丢旧 / 停机即返回
//   FeatureExtractor  输出维度 / 确定性 / 空输入
//   SampleStore       计数 / 维度校验 / 保存-载入往返
//   FocusClassifier   合成数据训练 / 预测 / 模型持久化往返
//   SampleCollector   采集模式门控与计数（QObject 组件）
//
// 框架：极简断言宏（刻意不引入第三方测试库，
// 与项目“不新增依赖”的原则一致）。
// ============================================================

#include <cstdio>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/core/ocl.hpp>

#include "core/FrameQueue.h"
#include "core/FocusLogic.h"
#include "core/Behavior.h"
#include "core/FocusTypes.h"
#include "core/SampleCollector.h"
#include "vision/FaceTracker.h"
#include <opencv2/imgcodecs.hpp>
#include "hpc/Benchmarker.h"
#include "ml/FeatureExtractor.h"
#include "ml/FocusClassifier.h"
#include "ml/SampleStore.h"

#include <chrono>
#include <thread>

// 被测类型全部位于 fg 命名空间
using namespace fg;

namespace {

int g_checks = 0;
int g_failures = 0;

#define FG_CHECK(cond)                                                                                  \
    do {                                                                                                \
        ++g_checks;                                                                                     \
        if (!(cond)) {                                                                                  \
            ++g_failures;                                                                               \
            std::printf("  FAIL %s:%d  %s\n", __FILE__, __LINE__, #cond);                               \
        }                                                                                               \
    } while (0)

// ---------------- FocusLogic ----------------

void testFocusLogicEmaConverge() {
    std::puts("[case] FocusLogic EMA 收敛");
    FocusLogic l;
    for (int i = 1; i <= 12; ++i) {
        l.onSample(1000 + i * 1000, true, true, 0.0f, 100.0f);
    }
    // 12 次 EMA(α=0.25) 后应接近 100：100*(1-0.75^12) ≈ 96.8
    FG_CHECK(l.focusScore() > 90.0f);
    // 离席样本不更新 EMA：分数严格保持不变
    const float before = l.focusScore();
    l.onSample(14000, false, true, 0.0f, 0.0f);
    FG_CHECK(l.focusScore() == before);
}

void testFocusLogicAwayCycle() {
    std::puts("[case] FocusLogic 离席/回座事件");
    FocusLogic l;
    l.onSample(1000, true, true, 0.0f, 80.0f);
    // 从 1500 起连续无人脸：noFaceSince=1500，t>=5500 触发 Away
    for (int t = 1500; t <= 6000; t += 500) {
        l.onSample(t, false, true, 0.0f, 0.0f);
    }
    auto events = l.drainEvents();
    FG_CHECK(events.size() == 1);
    FG_CHECK(!events.empty() && events[0].type == FocusEvent::Away);
    // 继续离席不重复触发
    for (int t = 6500; t <= 8000; t += 500) {
        l.onSample(t, false, true, 0.0f, 0.0f);
    }
    FG_CHECK(l.drainEvents().empty());
    // 回到座位 -> BackToFocus
    l.onSample(8500, true, true, 0.0f, 80.0f);
    events = l.drainEvents();
    FG_CHECK(events.size() == 1);
    FG_CHECK(!events.empty() && events[0].type == FocusEvent::BackToFocus);
}

void testFocusLogicFatigueCooldown() {
    std::puts("[case] FocusLogic 疲劳事件与冷却");
    FocusLogic l;
    l.onSample(1000, true, true, 0.0f, 80.0f);
    // 从 2000 起持续闭眼：t=3500 触发首次疲劳事件
    for (int t = 2000; t <= 6000; t += 500) {
        l.onSample(t, true, false, 0.0f, 20.0f);
    }
    auto events = l.drainEvents();
    int fatigue = 0;
    for (const auto& e : events) {
        if (e.type == FocusEvent::EyesClosed) {
            ++fatigue;
        }
    }
    FG_CHECK(fatigue == 1);
    // 冷却期（10 秒）内的后续闭眼被抑制；13500 处冷却结束再触发
    for (int t = 6500; t <= 14000; t += 500) {
        l.onSample(t, true, false, 0.0f, 20.0f);
    }
    events = l.drainEvents();
    fatigue = 0;
    for (const auto& e : events) {
        if (e.type == FocusEvent::EyesClosed) {
            ++fatigue;
        }
    }
    FG_CHECK(fatigue == 1);
}

void testFocusLogicContinuousWork() {
    std::puts("[case] FocusLogic 连续工时（扣除离席）");
    FocusLogic l;
    l.onSample(1000, true, true, 0.0f, 80.0f);  // 会话起点 1000
    for (int t = 2000; t <= 11000; t += 1000) { // 离席 10 秒
        l.onSample(t, false, true, 0.0f, 0.0f);
    }
    l.onSample(12000, true, true, 0.0f, 80.0f); // 回座
    // 连续工时 = 12000 - 1000 - 离席累计 6000 = 5000
    FG_CHECK(l.continuousWorkMs(12000) == 5000);
}

// ---------------- FrameQueue ----------------

FrameQueue::FramePtr makeFrame(uchar value) {
    auto f = std::make_shared<cv::Mat>(2, 2, CV_8UC1);
    f->setTo(cv::Scalar(value));
    return f;
}

void testFrameQueueOrderAndBackpressure() {
    std::puts("[case] FrameQueue 顺序与满时丢旧");
    FrameQueue q(4);
    // push 返回值 = 是否发生了丢帧：容量内为 false，超容后为 true
    for (int v = 1; v <= 4; ++v) {
        FG_CHECK(!q.push(makeFrame(static_cast<uchar>(v))));
    }
    for (int v = 5; v <= 6; ++v) {
        FG_CHECK(q.push(makeFrame(static_cast<uchar>(v)))); // 丢最旧
    }
    // 存活的是 3、4、5、6
    for (int v = 3; v <= 6; ++v) {
        auto f = q.pop(std::stop_token()); // 未停止的空 token
        FG_CHECK(f && f->at<uchar>(0, 0) == v);
    }
}

void testInterruptedObservation() {
    FocusLogic logic;
    logic.onSample(1000, true, false, .8f, 0);
    logic.onSample(2000, true, false, .8f, 0);
    logic.onSample(2100, false, true, 0, -1);
    logic.onSample(3000, true, false, .8f, 0);
    logic.onSample(4000, true, false, .8f, 0);
    logic.onSample(7000, true, false, .8f, 0);
    FG_CHECK(logic.drainEvents().empty());
    logic.reset();
    for (int t = 1000; t <= 5000; t += 250)
        logic.onSample(t, true, true, .8f, -1);
    auto events = logic.drainEvents();
    FG_CHECK(events.size() == 1 && events.front().type == FocusEvent::Distracted);
    for (int t = 5250; t <= 70000; t += 250)
        logic.onSample(t, false, true, 0, -1);
    logic.onSample(70250, true, true, 0, -1);
    FG_CHECK(logic.continuousWorkMs(70250) == 0);
    logic.reset();
    logic.onSample(8000, true, true, 0, -1);
    FG_CHECK(logic.minuteSeries().empty());
}

void testFrameQueueStoppedPop() {
    std::puts("[case] FrameQueue 停机即返回");
    FrameQueue q(0);
    FG_CHECK(!q.push(makeFrame(1)));
    FG_CHECK(q.push(makeFrame(2)));
    std::stop_source ss;
    ss.request_stop();
    FG_CHECK(q.pop(ss.get_token()) == nullptr);
}

// ---------------- FeatureExtractor ----------------

void testFeatureExtractorBasic() {
    std::puts("[case] FeatureExtractor 维度/确定性/空输入");
    FeatureExtractor ex;
    FG_CHECK(ex.extract(cv::Mat()).empty());

    cv::Mat roi(24, 48, CV_8UC1); // 注意：行x列 -> 高24 宽48
    cv::randu(roi, 0, 255);
    const cv::Mat f = ex.extract(roi);
    FG_CHECK(f.rows == 1);
    FG_CHECK(f.cols == FeatureExtractor::kDim);
    FG_CHECK(f.type() == CV_32F);
    FG_CHECK(cv::checkRange(f)); // 无 NaN/Inf

    const cv::Mat f2 = ex.extract(roi);
    FG_CHECK(cv::countNonZero(f != f2) == 0); // 纯函数：两次输出一致
}

// ---------------- SampleStore ----------------

void testSampleStoreRoundtrip() {
    std::puts("[case] SampleStore 计数/维度校验/持久化往返");
    SampleStore s;
    const std::string path = "fg_test_samples.yml";
    for (int i = 0; i < 3; ++i) {
        s.add(cv::Mat::ones(1, 8, CV_32F), 0);
    }
    for (int i = 0; i < 2; ++i) {
        s.add(cv::Mat::zeros(1, 8, CV_32F), 1);
    }
    s.add(cv::Mat::ones(2, 8, CV_32F), 0);
    s.add(cv::Mat::ones(1, 8, CV_32F), 2);
    FG_CHECK(s.count() == 5);
    FG_CHECK(s.countOf(0) == 3);
    FG_CHECK(s.countOf(1) == 2);
    FG_CHECK(s.featureDim() == 8);
    FG_CHECK(!s.readyToTrain()); // 未达每类 24 条

    // 维度不一致的样本被拒收
    s.add(cv::Mat::ones(1, 16, CV_32F), 0);
    FG_CHECK(s.count() == 5);

    FG_CHECK(s.save(path));
    SampleStore loaded;
    FG_CHECK(loaded.load(path));
    FG_CHECK(loaded.countOf(0) == 3);
    FG_CHECK(loaded.countOf(1) == 2);
    FG_CHECK(cv::countNonZero(loaded.samples() != s.samples()) == 0);
    std::remove(path.c_str());
}

// ---------------- FocusClassifier ----------------

void testFocusClassifierSynthetic() {
    std::puts("[case] FocusClassifier 合成数据训练/预测/持久化");
    // 构造线性可分的两组三维高斯簇（324 维与真实特征同维）
    constexpr int kN = 120;
    constexpr int kD = FeatureExtractor::kDim;
    cv::RNG rng(7);
    cv::Mat X(kN, kD, CV_32F);
    cv::Mat y(kN, 1, CV_16S);
    for (int i = 0; i < kN; ++i) {
        if (i < kN / 2) {
            rng.fill(X.row(i), cv::RNG::NORMAL, 0.0, 0.25);
            y.at<short>(i, 0) = 0;
        } else {
            rng.fill(X.row(i), cv::RNG::NORMAL, 1.5, 0.25);
            y.at<short>(i, 0) = 1;
        }
    }

    FocusClassifier cls;
    FG_CHECK(!cls.train(X, cv::Mat::zeros(kN, 1, CV_16S)).ok);
    const auto rep = cls.train(X, y);
    FG_CHECK(rep.ok);
    if (rep.ok) {
        FG_CHECK(rep.accuracy >= 0.85);
        FG_CHECK(rep.pcaDims >= 1 && rep.pcaDims <= 32);
    }
    FG_CHECK(cls.isTrained());

    // 未训练实例不可预测
    FocusClassifier untrained;
    int label = -1;
    FG_CHECK(!untrained.predict(X.row(0), label));

    // 两类探针样本预测正确
    cv::Mat probe0 = cv::Mat::zeros(1, kD, CV_32F);
    cv::Mat probe1(1, kD, CV_32F, cv::Scalar(1.5f));
    FG_CHECK(cls.predict(probe0, label) && label == 0);
    FG_CHECK(cls.predict(probe1, label) && label == 1);

    // 持久化往返：保存后载入新实例，预测结果一致
    const std::string path = "fg_test_model.yml";
    FG_CHECK(cls.save(path));
    FocusClassifier restored;
    FG_CHECK(restored.load(path));
    int label2 = -1;
    FG_CHECK(restored.predict(probe0, label2) && label2 == 0);
    FG_CHECK(restored.predict(probe1, label2) && label2 == 1);
    std::remove(path.c_str());
}

// ---------------- SampleCollector ----------------

void testSampleCollectorGating() {
    std::puts("[case] SampleCollector 模式门控与计数");
    SampleCollector c;
    FeatureExtractor ex;

    cv::Mat frame(100, 100, CV_8UC1, cv::Scalar(128));
    GeomFeatures valid;
    valid.faceValid = true;
    const cv::Rect face(0, 0, 100, 100);
    FaceTracker::locateEyeRegions(frame, face, valid);
    FG_CHECK(!valid.usableEyes); // 纯色/遮挡
    cv::randu(frame, 0, 255);
    FaceTracker::locateEyeRegions(frame, face, valid);
    FG_CHECK(valid.usableEyes && !valid.eyesValid); // Haar 未检出双眼仍可采集

    // 模式 0：不采集
    c.setMode(0);
    c.collect(valid, frame, ex);
    FG_CHECK(c.countOf(0) == 0 && c.countOf(1) == 0);

    // 睁眼模式：每次采 2 条（双眼）
    c.setMode(1);
    c.collect(valid, frame, ex);
    c.collect(valid, frame, ex);
    FG_CHECK(c.countOf(0) == 4);

    // 无眼几何：跳过
    GeomFeatures noEyes;
    noEyes.eyesValid = false;
    c.collect(noEyes, frame, ex);
    FG_CHECK(c.countOf(0) == 4);

    // 闭眼模式计入另一类
    c.setMode(2);
    c.collect(valid, frame, ex);
    FG_CHECK(c.countOf(0) == 4 && c.countOf(1) == 2);

    // 快照与计数一致
    auto [features, labels] = c.snapshot();
    c.clear();
    FG_CHECK(features.rows == 6 && labels.rows == 6);
    FG_CHECK(c.snapshot().first.empty());
    valid.eyeRects[0].x = -1;
    c.collect(valid, frame, ex);
    FG_CHECK(c.countOf(1) == 0);
}

// ---------------- Benchmarker ----------------

void testYawn() {
    Behavior b;
    GeomFeatures g;
    g.faceValid = true;
    auto sample = [&](int ms, float mar) {
        g.mar = mar;
        return b.step(ms, {}, g, {}, {});
    };
    for (int t = 100; t <= 1500; t += 100)
        FG_CHECK(sample(t, .33f).yawns == 0);
    sample(1600, .41f);
    for (int t = 1700; t <= 2900; t += 100)
        FG_CHECK(sample(t, t == 2100 ? -1.f : .32f).yawns == 0);
    FG_CHECK(sample(3000, .42f).yawns == 1);
    for (int t = 3100; t <= 4700; t += 100)
        FG_CHECK(sample(t, .5f).yawns == 1);
    FG_CHECK(sample(5000, .05f).mouthMs == 0);
    for (int t = 5100; t <= 5700; t += 100)
        sample(t, .42f);
    FG_CHECK(sample(6100, .42f).mouthMs == 0);
    for (int t = 6200; t <= 7300; t += 100)
        sample(t, .42f);
    auto second = sample(7400, .42f);
    FG_CHECK(second.yawns == 2 && second.events.empty());
}

void testBehavior() {
    Preferences p;
    GeomFeatures g;
    g.faceValid = g.usableEyes = g.pose = true;
    g.ear = .3f;
    g.cnn = .97f;
    g.pitch = 22;
    auto o = Behavior::fuse(g, p, -1);
    FG_CHECK(o.eye == 1 && o.lookingDown && o.distract >= .5f);
    p.mode = 1;
    FG_CHECK(Behavior::fuse(g, p, -1).distract == 0);
    g.ear = .12f;
    g.cnn = .02f;
    FG_CHECK(Behavior::fuse(g, p, 0).eye == 0);
    g.usableEyes = false;
    FG_CHECK(Behavior::fuse(g, p, 0).eye < 0);
    Behavior behavior;
    Scene scene;
    scene.phone = {20, 20, 30, 50};
    scene.shoulders = true;
    scene.tilt = 18;
    Trends t;
    std::array<int, 9> count{};
    for (int ms = 100; ms <= 21000; ms += 100) {
        g.mar = ms < 2300 ? .6f : .04f;
        o.eye = (ms < 6000 || ms == 8500 || ms == 8600) ? 0 : 1;
        t = behavior.step(ms, o, g, scene, p);
        for (auto e : t.events)
            ++count[int(e.type)];
    }
    FG_CHECK(t.tired && t.perclos > 27 && t.perclos < 31);
    FG_CHECK(t.blinks == 1 && t.blinkMs == 200);
    FG_CHECK(t.yawns == 1 && count[5] == 1);
    FG_CHECK(count[6] == 1 && count[7] == 1 && count[8] == 1);
    t = behavior.step(90000, {}, GeomFeatures{}, Scene{}, p);
    FG_CHECK(t.perclos < 0 && t.blinks == 0 && t.yawns == 0 && !t.tired);
}

void testBenchmarkerSmokeAllSuites() {
    std::puts("[case] Benchmarker 全套件冒烟（防原地参数等运行时断言回归）");
    Benchmarker bench;
    bench.runAll();
    int waitedMs = 0;
    while (bench.isRunning() && waitedMs < 60000) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        waitedMs += 100;
    }
    // 四个套件（GEMM/Parallel/MatVsUMat/DFT）完整跑完且未触发
    // OpenCV 运行时断言（如 Canny 原地参数禁令）即视为通过
    FG_CHECK(!bench.isRunning());
}

struct TestCase {
    const char* name;
    void (*fn)();
};

} // namespace

int main(int argc, char** argv) {
    qputenv("OPENCV_OPENCL_RUNTIME", "disabled");
    if (argc == 2) {
        FaceTracker tracker("models/haarcascade_frontalface_alt2.xml", "models/haarcascade_eye.xml");
        auto frame = cv::imread(argv[1]);
        cv::Rect face;
        auto geom = tracker.process(frame, face);
        SampleCollector c;
        FeatureExtractor ex;
        c.setMode(1);
        c.collect(geom, frame, ex);
        std::printf("face=%d pair=%d usable=%d samples=%d\n", geom.faceValid, geom.eyesValid,
                    geom.usableEyes, c.countOf(0));
        return c.countOf(0) == 2 ? 0 : 1;
    }
    const TestCase cases[] = {
        {"FocusLogic", testFocusLogicEmaConverge},
        {"FocusLogic", testFocusLogicAwayCycle},
        {"FocusLogic", testInterruptedObservation},
        {"FocusLogic", testFocusLogicFatigueCooldown},
        {"FocusLogic", testFocusLogicContinuousWork},
        {"FrameQueue", testFrameQueueOrderAndBackpressure},
        {"FrameQueue", testFrameQueueStoppedPop},
        {"FeatureExtractor", testFeatureExtractorBasic},
        {"SampleStore", testSampleStoreRoundtrip},
        {"FocusClassifier", testFocusClassifierSynthetic},
        {"SampleCollector", testSampleCollectorGating},
        {"Behavior", testBehavior},
        {"Yawn", testYawn},
        {"Benchmarker", testBenchmarkerSmokeAllSuites},
    };
    for (const TestCase& c : cases) {
        c.fn();
    }
    FG_CHECK(!cv::ocl::useOpenCL());
    std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}

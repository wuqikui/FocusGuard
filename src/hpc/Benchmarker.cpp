// ============================================================
// Benchmarker.cpp —— 性能基准实现
// ============================================================

#include "hpc/Benchmarker.h"

#include <chrono>
#include <random>

#include <opencv2/core.hpp>
#include <opencv2/core/ocl.hpp>
#include <opencv2/imgproc.hpp>

using namespace std::chrono_literals;

namespace fg {

namespace {

// 简易计时器：多次重复取平均，重复次数按目标时长自适应
template <typename Fn>
double measureMs(Fn&& fn, int minIters, int maxIters, double targetMs,
                 std::stop_token st) {
    // 预热一次，排除首次分配/初始化的干扰
    fn();
    int iters = 0;
    const auto t0 = std::chrono::steady_clock::now();
    double elapsed = 0.0;
    while (iters < maxIters) {
        if (st.stop_requested()) {
            break;
        }
        fn();
        ++iters;
        elapsed = std::chrono::duration<double, std::milli>(
                      std::chrono::steady_clock::now() - t0)
                      .count();
        if (iters >= minIters && elapsed >= targetMs) {
            break; // 已达目标时长，保证测量稳定又不过度耗时
        }
    }
    return elapsed / std::max(1, iters);
}

std::string threadInfo() {
    return "线程=" + std::to_string(cv::getNumThreads());
}

} // namespace

Benchmarker::Benchmarker(QObject* parent) : QObject(parent) {}

Benchmarker::~Benchmarker() {
    cancel();
    if (thread_.joinable()) {
        thread_.join();
    }
}

void Benchmarker::runAll() {
    if (running_.exchange(true)) {
        return;
    }
    cancel_.store(false);
    if (thread_.joinable()) {
        thread_.join();
    }
    thread_ = std::jthread([this](std::stop_token st) { run(std::move(st)); });
}

void Benchmarker::cancel() {
    cancel_.store(true);
    if (thread_.joinable()) {
        thread_.request_stop();
    }
}

void Benchmarker::run(std::stop_token st) {
    cv::ocl::setUseOpenCL(false);
    // 套件总数与进度计数
    const int total = 4;
    std::atomic<int> counter{0};

    struct Suite {
        const char* name;
        std::vector<BenchResult> (Benchmarker::*fn)(std::stop_token) const;
    };
    const Suite suites[total] = {
        {"GEMM",      &Benchmarker::suiteGemm},
        {"Parallel",  &Benchmarker::suiteParallel},
        {"MatVsUMat", &Benchmarker::suiteMatVsUMat},
        {"DFT",       &Benchmarker::suiteDft},
    };

    for (const Suite& s : suites) {
        if (st.stop_requested()) {
            break;
        }
        emit progress(counter.load() + 1, total);
        const auto results = (this->*s.fn)(st);
        counter.fetch_add(1);
        emitResults(results, counter, total);
    }

    QString summary = cancel_.load()
        ? QStringLiteral("基准已取消")
        : QStringLiteral("全部套件完成（OpenCL %1）")
              .arg(cv::ocl::useOpenCL() ? QStringLiteral("可用")
                                        : QStringLiteral("不可用（已回退 CPU）"));
    emit finished(summary);
    running_.store(false);
}

void Benchmarker::emitResults(const std::vector<BenchResult>& results,
                              std::atomic<int>& counter, int total) {
    emit progress(counter.load(), total);
    for (const BenchResult& r : results) {
        emit resultReady(QString::fromStdString(r.suite),
                         QString::fromStdString(r.config),
                         r.ms, QString::fromStdString(r.extra));
    }
}

// ------------------------- 1. GEMM -------------------------

std::vector<BenchResult> Benchmarker::suiteGemm(std::stop_token st) const {
    std::vector<BenchResult> out;
    // 随机初始化一次输入矩阵（所有尺寸复用同一 RNG 序列，可复现）
    std::mt19937 rng(42);
    for (int n : {256, 512, 1024}) {
        if (st.stop_requested()) {
            break;
        }
        cv::Mat a(n, n, CV_32F), b(n, n, CV_32F), c;
        rng.seed(n);
        cv::randu(a, -1.f, 1.f);
        cv::randu(b, -1.f, 1.f);

        const double ms = measureMs(
            [&] { cv::gemm(a, b, 1.0, cv::noArray(), 0.0, c); },
            3, 50, 200.0, st);
        if (st.stop_requested()) {
            break;
        }
        // GFLOPS = 2*n^3 / (ms*1e-3) / 1e9
        const double gflops = 2.0 * n * n * n / (ms * 1e6);
        BenchResult r;
        r.suite  = "GEMM";
        r.config = "n=" + std::to_string(n) + ", " + threadInfo();
        r.ms     = ms;
        r.extra  = std::to_string(gflops).substr(0, 6) + " GFLOPS";
        out.push_back(std::move(r));
    }
    return out;
}

// ------------------------- 2. 并行缩放 -------------------------

std::vector<BenchResult> Benchmarker::suiteParallel(std::stop_token st) const {
    std::vector<BenchResult> out;
    // 1080p 灰度图的逐行变换：反转 + 二值化混合操作
    cv::Mat src(1080, 1920, CV_8UC1);
    cv::randu(src, 0, 255);
    cv::Mat dst(src.size(), CV_8UC1);

    // 行处理算子：单行像素的逐点变换（足以反映内存带宽上限）
    auto rowOp = [](const cv::Range& range, cv::Mat& d, const cv::Mat& s) {
        for (int y = range.start; y < range.end; ++y) {
            const uchar* sp = s.ptr<uchar>(y);
            uchar* dp = d.ptr<uchar>(y);
            for (int x = 0; x < s.cols; ++x) {
                // 反转后压到高/低两档，模拟常见点运算组合
                dp[x] = (255 - sp[x]) > 128 ? 255 : 30;
            }
        }
    };

    // —— 串行基线：直接单线程遍历 ——
    const int savedThreads = cv::getNumThreads();
    const double serialMs = measureMs(
        [&] { rowOp(cv::Range(0, src.rows), dst, src); }, 5, 200, 300.0, st);

    // —— parallel_for_：行区间自动切分到 OpenCV 内部线程池 ——
    const double parMs = measureMs(
        [&] { cv::parallel_for_(cv::Range(0, src.rows),
                                [&](const cv::Range& r) { rowOp(r, dst, src); }); },
        5, 200, 300.0, st);

    BenchResult r1;
    r1.suite = "Parallel";
    r1.config = "1080p 逐行点运算, 线程=1";
    r1.ms = serialMs;
    BenchResult r2;
    r2.suite = "Parallel";
    r2.config = "parallel_for_, 线程=" + std::to_string(savedThreads);
    r2.ms = parMs;
    const double speedup = serialMs / std::max(parMs, 1e-9);
    r2.extra = "加速比 " + std::to_string(speedup).substr(0, 5) + "x";
    out.push_back(std::move(r1));
    out.push_back(std::move(r2));
    return out;
}

// ------------------------- 3. Mat vs UMat -------------------------

std::vector<BenchResult> Benchmarker::suiteMatVsUMat(std::stop_token st) const {
    cv::ocl::setUseOpenCL(false);
    std::vector<BenchResult> out;
    // 典型预处理管线：高斯模糊 -> 缩放 -> Canny 边缘
    // 注意：Canny 明确禁止原地参数（src 与 dst 不得为同一对象），
    // 必须使用独立的 edges 输出，否则触发 OpenCV 断言
    auto pipelineMat = [](cv::Mat& img) {
        cv::Mat tmp, small, edges;
        cv::GaussianBlur(img, tmp, {15, 15}, 0);
        cv::resize(tmp, small, cv::Size(), 0.5, 0.5);
        cv::Canny(small, edges, 60, 160);
    };
    auto pipelineUMat = [](cv::UMat& img) {
        cv::UMat tmp, small, edges;
        cv::GaussianBlur(img, tmp, {15, 15}, 0);
        cv::resize(tmp, small, cv::Size(), 0.5, 0.5);
        cv::Canny(small, edges, 60, 160);
    };

    // —— CPU Mat 路径 ——
    cv::Mat matSrc(1080, 1920, CV_8UC3);
    cv::randu(matSrc, 0, 255);
    const double matMs = measureMs(
        [&] { pipelineMat(matSrc); }, 3, 60, 300.0, st);

    // —— UMat 路径：无 OpenCL 时透明回退 CPU（结果一致，行为正确）——
    cv::Mat umatHost = matSrc.clone();
    cv::UMat umatSrc = umatHost.getUMat(cv::ACCESS_READ);
    const double umatMs = measureMs(
        [&] { pipelineUMat(umatSrc); }, 3, 60, 300.0, st);

    BenchResult r1;
    r1.suite = "MatVsUMat";
    r1.config = "Mat(CPU) 模糊+缩放+Canny 1080p";
    r1.ms = matMs;
    BenchResult r2;
    r2.suite = "MatVsUMat";
    r2.config = std::string("UMat(") +
                (cv::ocl::useOpenCL() ? "OpenCL" : "CPU回退") + ") 同管线";
    r2.ms = umatMs;
    const double ratio = matMs / std::max(umatMs, 1e-9);
    r2.extra = "相对加速 " + std::to_string(ratio).substr(0, 5) + "x";
    out.push_back(std::move(r1));
    out.push_back(std::move(r2));
    return out;
}

// ------------------------- 4. DFT -------------------------

std::vector<BenchResult> Benchmarker::suiteDft(std::stop_token st) const {
    std::vector<BenchResult> out;
    // 实信号最优 DFT 尺寸（2/3/5 的幂次乘积）与非最优尺寸对比
    for (int n : {1024, 1000, 4096}) {
        if (st.stop_requested()) {
            break;
        }
        cv::Mat src(1, n, CV_32F), dst;
        cv::randu(src, -1.f, 1.f);
        const double ms = measureMs([&] { cv::dft(src, dst); },
                                    5, 500, 150.0, st);
        BenchResult r;
        r.suite = "DFT";
        r.config = "n=" + std::to_string(n) +
                   (n == 1000 ? "（非2的幂）" : "（快速尺寸）");
        r.ms = ms;
        out.push_back(std::move(r));
    }
    return out;
}

} // namespace fg

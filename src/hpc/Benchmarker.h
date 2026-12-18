// ============================================================
// Benchmarker.h —— OpenCV 高性能计算能力基准套件
//
// 四个套件，全面展示 cv::Mat 底层的 SIMD/并行基础设施：
//   1. GEMM       cv::gemm 矩阵乘（SIMD/多核加速），输出 GFLOPS
//   2. Parallel   逐行像素变换的 串行 vs cv::parallel_for_ 对比
//   3. MatVsUMat  图像管线 cv::Mat(CPU) vs cv::UMat(OpenCL/CPU 回退)
//   4. DFT        cv::dft 频谱变换吞吐
//
// 执行模型：runAll() 在独立 jthread 中逐套件运行，
// 每条结果通过信号即时送达 UI（不需要等全部结束）。
// 无 GPU/OpenCL 环境下 UMat 自动回退 CPU 实现，结果依然正确——
// 本项目不依赖 GPU，仅“条件允许时透明加速”。
// ============================================================

#pragma once

#include <atomic>
#include <string>
#include <thread>

#include <QObject>

#include "core/FocusTypes.h"

namespace fg {

class Benchmarker : public QObject {
    Q_OBJECT
public:
    explicit Benchmarker(QObject* parent = nullptr);
    ~Benchmarker() override;

    void runAll();   // 启动基准（幂等：运行中重复调用被忽略）
    void cancel();   // 请求取消（当前套件结束后停止）
    bool isRunning() const noexcept { return running_.load(); }

signals:
    // 每产生一条结果即发（工作线程发出，UI 线程接收）
    void resultReady(const QString& suite, const QString& config,
                     double ms, const QString& extra);
    void progress(int current, int total);
    void finished(const QString& summary);

private:
    void run(std::stop_token st);
    // 各套件返回结果列表；参数 st 用于取消检查
    std::vector<BenchResult> suiteGemm(std::stop_token st) const;
    std::vector<BenchResult> suiteParallel(std::stop_token st) const;
    std::vector<BenchResult> suiteMatVsUMat(std::stop_token st) const;
    std::vector<BenchResult> suiteDft(std::stop_token st) const;

    void emitResults(const std::vector<BenchResult>& results,
                     std::atomic<int>& counter, int total);

    std::jthread     thread_;
    std::atomic_bool running_{false};
    std::atomic_bool cancel_{false};
};

} // namespace fg

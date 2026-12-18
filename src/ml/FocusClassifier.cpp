// ============================================================
// FocusClassifier.cpp —— PCA+SVM 训练与推理实现
// ============================================================

#include "ml/FocusClassifier.h"

#include <algorithm>
#include "ml/FeatureExtractor.h"
#include "ml/SampleStore.h"

#include <opencv2/ml.hpp>

namespace fg {

namespace {
constexpr int kMaxPcaDims = 32;
constexpr float kPcaVarKeep = 0.95f; // 保留 95% 方差，与维度上限取更小者
} // namespace

int FocusClassifier::pcaDims() const noexcept {
    auto m = snapshot();
    return m ? m->dims : 0;
}

FocusClassifier::TrainReport FocusClassifier::train(const cv::Mat& features, const cv::Mat& labels) {
    TrainReport rep;
    if (features.empty() || features.rows != labels.rows || features.cols != FeatureExtractor::kDim ||
        features.type() != CV_32F || labels.type() != CV_16S || labels.cols != 1 ||
        !cv::checkRange(features) || !cv::checkRange(labels, true, nullptr, 0, 2)) {
        rep.message = "样本不足（每类至少 24 条，当前样本总数过少）";
        return rep;
    }

    // ---- 1. 划分训练/验证集（SampleStore 已提供交错洗牌逻辑的
    //         索引方案；此处按标签分层抽 20%，保证两类都有代表）----
    std::vector<int> trainIdx, testIdx;
    {
        // 简单分层：正/负样本各自交错取样
        std::vector<int> pos, neg;
        for (int i = 0; i < labels.rows; ++i) {
            (labels.at<short>(i, 0) == 1 ? pos : neg).push_back(i);
        }
        if (pos.size() < SampleStore::kMinPerClass || neg.size() < SampleStore::kMinPerClass) {
            rep.message = "两类样本各需至少 24 条";
            return rep;
        }
        const int posTest = std::max(1, static_cast<int>(pos.size() / 5));
        const int negTest = std::max(1, static_cast<int>(neg.size() / 5));
        for (int k = 0; k < posTest; ++k)
            testIdx.push_back(pos[k]);
        for (int k = 0; k < negTest; ++k)
            testIdx.push_back(neg[k]);
        for (std::size_t k = posTest; k < pos.size(); ++k)
            trainIdx.push_back(pos[k]);
        for (std::size_t k = negTest; k < neg.size(); ++k)
            trainIdx.push_back(neg[k]);
    }
    if (trainIdx.size() < 16 || testIdx.empty()) {
        rep.message = "有效样本过少，无法划分训练/验证集";
        return rep;
    }

    cv::Mat trainData, trainLab, testData, testLab;
    for (int i : trainIdx) {
        trainData.push_back(features.row(i));
        trainLab.push_back(labels.row(i));
    }
    for (int i : testIdx) {
        testData.push_back(features.row(i));
        testLab.push_back(labels.row(i));
    }

    // ---- 2. PCA 降维（仅在训练集上拟合，避免验证集信息泄漏）----
    auto model = std::make_shared<Model>();
    model->pca = cv::PCA(trainData, cv::Mat(), cv::PCA::DATA_AS_ROW, kPcaVarKeep);
    // cv::PCA 未提供“方差比+上限”的直接组合，这里在保留方差的基础上
    // 手工截断到 kMaxPcaDims，控制推理开销
    if (model->pca.eigenvectors.rows > kMaxPcaDims) {
        model->pca.eigenvectors = model->pca.eigenvectors.rowRange(0, kMaxPcaDims);
    }
    model->dims = model->pca.eigenvectors.rows;
    rep.pcaDims = model->dims;

    cv::Mat trainProj = model->pca.project(trainData);
    cv::Mat testProj = model->pca.project(testData);
    // OpenCV ML 要求标签为 CV_32S
    cv::Mat trainLab32, testLab32;
    trainLab.convertTo(trainLab32, CV_32S);
    testLab.convertTo(testLab32, CV_32S);

    // ---- 3. SVM(RBF) 训练：参数按小样本经验值固定，训练快且稳 ----
    model->svm = cv::ml::SVM::create();
    model->svm->setType(cv::ml::SVM::C_SVC);
    model->svm->setKernel(cv::ml::SVM::RBF);
    model->svm->setC(8.0);
    // 根据投影的实际尺度选择核宽度，防止梯度特征令 RBF 接近零。
    const double variance = cv::norm(trainProj, cv::NORM_L2SQR) / trainProj.rows;
    if (variance < 1e-8) {
        rep.message = "样本没有有效差异，请重新采集";
        return rep;
    }
    model->svm->setGamma(1.0 / variance);
    model->svm->setTermCriteria({cv::TermCriteria::MAX_ITER, 5000, 1e-6});
    model->svm->train(trainProj, cv::ml::ROW_SAMPLE, trainLab32);

    // ---- 4. 留出集评估 ----
    cv::Mat predicted;
    model->svm->predict(testProj, predicted);
    int hits = 0, hitsByLabel[2]{};
    for (int i = 0; i < predicted.rows; ++i) {
        if (static_cast<int>(predicted.at<float>(i, 0)) == static_cast<int>(testLab32.at<int>(i, 0))) {
            ++hitsByLabel[testLab32.at<int>(i, 0)];
            ++hits;
        }
    }
    rep.accuracy = static_cast<double>(hits) / std::max(1, predicted.rows);
    rep.trainSamples = static_cast<int>(trainIdx.size());
    rep.testSamples = static_cast<int>(testIdx.size());

    // ---- 5. 原子发布新模型 ----
    const int closed = cv::countNonZero(testLab32);
    if (2 * hitsByLabel[1] <= closed || 2 * hitsByLabel[0] <= testLab32.rows - closed) {
        rep.message = "验证未通过，模型未替换。请检查标签并分批补采两类样本";
        return rep;
    }
    model_.store(std::shared_ptr<const Model>(model), std::memory_order_release);
    rep.ok = true;
    rep.message = "训练完成";
    return rep;
}

bool FocusClassifier::predict(const cv::Mat& feature, int& outLabel) const {
    auto m = snapshot();
    if (!m || feature.type() != CV_32F || feature.rows != 1 || feature.cols != m->pca.mean.cols) {
        return false;
    }
    // PCA 投影 + SVM 判别，两步均为纯矩阵运算，单次耗时微秒级；
    // 默认 predict 直接返回类别标签，避免依赖决策函数的符号约定
    const cv::Mat proj = m->pca.project(feature.reshape(1, 1));
    outLabel = static_cast<int>(m->svm->predict(proj));
    return true;
}

bool FocusClassifier::save(const std::string& yamlPath) const {
    auto m = snapshot();
    if (!m) {
        return false;
    }
    cv::FileStorage fs(yamlPath, cv::FileStorage::WRITE);
    if (!fs.isOpened()) {
        return false;
    }
    fs << "format"
       << "fg-focus-model-v1"
       << "pcaDims" << m->dims << "pcaMean" << m->pca.mean << "pcaEigVecs" << m->pca.eigenvectors
       << "pcaEigVals" << m->pca.eigenvalues;
    m->svm->write(fs, "svmlib"); // SVM 参数由 OpenCV 官方序列化段保存
    return true;
}

bool FocusClassifier::load(const std::string& yamlPath) try {
    cv::FileStorage fs(yamlPath, cv::FileStorage::READ);
    if (!fs.isOpened()) {
        return false;
    }
    std::string format;
    fs["format"] >> format;
    if (format != "fg-focus-model-v1") {
        return false;
    }
    auto m = std::make_shared<Model>();
    fs["pcaDims"] >> m->dims;
    fs["pcaMean"] >> m->pca.mean;
    fs["pcaEigVecs"] >> m->pca.eigenvectors;
    fs["pcaEigVals"] >> m->pca.eigenvalues;
    m->svm = cv::ml::SVM::create();
    m->svm->read(fs["svmlib"]); // 传入 SVM 参数段节点（而非文件根节点）
    if (m->dims <= 0 || m->pca.mean.size() != cv::Size(FeatureExtractor::kDim, 1) ||
        m->pca.eigenvectors.size() != cv::Size(FeatureExtractor::kDim, m->dims) ||
        !cv::checkRange(m->pca.mean) || !cv::checkRange(m->pca.eigenvectors) ||
        m->pca.mean.type() != CV_32F || m->pca.eigenvectors.type() != CV_32F || !m->svm->isTrained() ||
        m->svm->getVarCount() != m->dims) {
        return false;
    }
    model_.store(std::shared_ptr<const Model>(m), std::memory_order_release);
    return true;
} catch (const cv::Exception&) {
    return false;
}

} // namespace fg

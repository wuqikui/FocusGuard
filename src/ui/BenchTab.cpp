// ============================================================
// BenchTab.cpp —— 性能实验室页实现
// ============================================================

#include "ui/BenchTab.h"

#include <QHBoxLayout>
#include <QHeaderView>
#include <QVBoxLayout>

#include <opencv2/core.hpp>
#include <opencv2/core/ocl.hpp>

namespace fg {

BenchTab::BenchTab(Benchmarker& bench, QWidget* parent)
    : QWidget(parent), bench_(bench) {
    // ---------------- 环境信息（运行前就能看到的硬件上下文）----------------
    envLabel_ = new QLabel(QStringLiteral(
        "计算环境：CPU 线程 %1    OpenCL: %2    OpenCV %3")
        .arg(cv::getNumThreads())
        .arg(cv::ocl::useOpenCL() ? QStringLiteral("可用")
                                  : QStringLiteral("已禁用（仅 CPU）"))
        .arg(QLatin1String(CV_VERSION)), this);
    envLabel_->setStyleSheet(QStringLiteral("color: #888;"));

    model_ = new BenchTableModel(this);
    table_ = new QTableView(this);
    table_->setModel(model_);
    table_->horizontalHeader()->setSectionResizeMode(QHeaderView::Stretch);
    table_->setAlternatingRowColors(true);
    table_->setEditTriggers(QAbstractItemView::NoEditTriggers);

    runBtn_    = new QPushButton(QStringLiteral("运行全部基准"), this);
    cancelBtn_ = new QPushButton(QStringLiteral("取消"), this);
    cancelBtn_->setEnabled(false);

    statusLabel_ = new QLabel(QStringLiteral("就绪。运行约需十几秒，结果逐条输出。"), this);

    auto* btnRow = new QHBoxLayout;
    btnRow->addWidget(runBtn_);
    btnRow->addWidget(cancelBtn_);
    btnRow->addStretch(1);

    auto* main = new QVBoxLayout(this);
    main->setContentsMargins(8, 8, 8, 8);
    main->addWidget(envLabel_);
    main->addLayout(btnRow);
    main->addWidget(table_, 1);
    main->addWidget(statusLabel_);

    // ---------------- 信号接线 ----------------
    connect(runBtn_, &QPushButton::clicked, this, &BenchTab::onRunClicked);
    connect(cancelBtn_, &QPushButton::clicked, this, &BenchTab::onCancelClicked);
    connect(&bench_, &Benchmarker::resultReady, this, &BenchTab::onRow);
    connect(&bench_, &Benchmarker::progress, this, &BenchTab::onProgress);
    connect(&bench_, &Benchmarker::finished, this, &BenchTab::onFinished);
}

void BenchTab::onRunClicked() {
    model_->resetTable();
    bench_.runAll();
    runBtn_->setEnabled(false);
    cancelBtn_->setEnabled(true);
    statusLabel_->setText(QStringLiteral("运行中…"));
}

void BenchTab::onCancelClicked() {
    bench_.cancel();
    cancelBtn_->setEnabled(false);
}

void BenchTab::onRow(const QString& suite, const QString& config, double ms,
                     const QString& extra) {
    model_->appendRow(suite, config, ms, extra);
}

void BenchTab::onProgress(int current, int total) {
    statusLabel_->setText(QStringLiteral("运行中… 套件 %1/%2").arg(current).arg(total));
}

void BenchTab::onFinished(const QString& summary) {
    runBtn_->setEnabled(true);
    cancelBtn_->setEnabled(false);
    statusLabel_->setText(summary);
}

} // namespace fg

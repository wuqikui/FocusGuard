// ============================================================
// BenchTab.h —— 性能实验室页
//
// 展示 OpenCV 高性能计算基准（GEMM/并行/DFT/MatVsUMat），
// 结果逐条流入 Model/View 表格，可中途取消。
// ============================================================

#pragma once

#include <QLabel>
#include <QPushButton>
#include <QTableView>
#include <QWidget>

#include "hpc/Benchmarker.h"
#include "ui/BenchTableModel.h"

namespace fg {

class BenchTab : public QWidget {
    Q_OBJECT
public:
    explicit BenchTab(Benchmarker& bench, QWidget* parent = nullptr);

private slots:
    void onRunClicked();
    void onCancelClicked();
    void onRow(const QString& suite, const QString& config, double ms,
               const QString& extra);
    void onProgress(int current, int total);
    void onFinished(const QString& summary);

private:
    Benchmarker& bench_;
    BenchTableModel* model_;
    QTableView* table_;
    QPushButton* runBtn_;
    QPushButton* cancelBtn_;
    QLabel* envLabel_;
    QLabel* statusLabel_;
};

} // namespace fg

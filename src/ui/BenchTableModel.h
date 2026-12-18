// ============================================================
// BenchTableModel.h —— 性能基准结果的表格模型
//
// 标准 Qt Model/View：QTableView + QAbstractTableModel，
// 而非 QTableWidget——数据在后台线程逐条产生，
// 通过 beginInsertRows/endInsertRows 安全追加并自动刷新视图。
// ============================================================

#pragma once

#include <QAbstractTableModel>
#include <QString>
#include <QVector>

namespace fg {

struct BenchRow {
    QString suite;    // 套件
    QString config;   // 配置
    QString ms;       // 平均耗时
    QString extra;    // 附加指标
};

class BenchTableModel : public QAbstractTableModel {
    Q_OBJECT
public:
    enum Column { ColSuite = 0, ColConfig, ColMs, ColExtra, ColCount };

    explicit BenchTableModel(QObject* parent = nullptr);

    int rowCount(const QModelIndex& parent = {}) const override;
    int columnCount(const QModelIndex& parent = {}) const override;
    QVariant data(const QModelIndex& index, int role) const override;
    QVariant headerData(int section, Qt::Orientation o, int role) const override;

    // 后台结果到达（UI 线程槽）——追加一行
    void appendRow(const QString& suite, const QString& config, double ms,
                   const QString& extra);
    void resetTable();

private:
    QVector<BenchRow> rows_;
};

} // namespace fg

// ============================================================
// BenchTableModel.cpp —— 基准结果模型实现
// ============================================================

#include "ui/BenchTableModel.h"

namespace fg {

BenchTableModel::BenchTableModel(QObject* parent)
    : QAbstractTableModel(parent) {}

int BenchTableModel::rowCount(const QModelIndex& parent) const {
    return parent.isValid() ? 0 : rows_.size();
}

int BenchTableModel::columnCount(const QModelIndex& parent) const {
    return parent.isValid() ? 0 : ColCount;
}

QVariant BenchTableModel::data(const QModelIndex& index, int role) const {
    if (!index.isValid() || index.row() >= rows_.size()) {
        return {};
    }
    if (role != Qt::DisplayRole) {
        return {};
    }
    const BenchRow& r = rows_[index.row()];
    switch (index.column()) {
        case ColSuite:  return r.suite;
        case ColConfig: return r.config;
        case ColMs:     return r.ms;
        case ColExtra:  return r.extra;
        default:        return {};
    }
}

QVariant BenchTableModel::headerData(int section, Qt::Orientation o,
                                     int role) const {
    if (role != Qt::DisplayRole || o != Qt::Horizontal) {
        return {};
    }
    switch (section) {
        case ColSuite:  return QStringLiteral("套件");
        case ColConfig: return QStringLiteral("配置");
        case ColMs:     return QStringLiteral("平均耗时 (ms)");
        case ColExtra:  return QStringLiteral("附加指标");
        default:        return {};
    }
}

void BenchTableModel::appendRow(const QString& suite, const QString& config,
                                double ms, const QString& extra) {
    // 模型重置通知：插入前 begin / 插入后 end，视图自动刷新
    beginInsertRows({}, rows_.size(), rows_.size());
    rows_.push_back({suite, config, QString::number(ms, 'f', 2), extra});
    endInsertRows();
}

void BenchTableModel::resetTable() {
    beginResetModel();
    rows_.clear();
    endResetModel();
}

} // namespace fg

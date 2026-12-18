// ============================================================
// MainWindow.h —— 主窗口：页签容器 + 状态栏 + 托盘提醒
// ============================================================

#pragma once

#include <QLabel>
#include <QMainWindow>
#include <QSystemTrayIcon>

#include "core/FocusPipeline.h"
#include "hpc/Benchmarker.h"

class QTabWidget;
class QTimer;

namespace fg {

class MainWindow : public QMainWindow {
    Q_OBJECT
public:
    explicit MainWindow(QWidget* parent = nullptr);
    ~MainWindow() override;

private slots:
    void onEventOccurred(int type, const QString& text); // 托盘气泡提醒
    void refreshStatusBar();                             // 1s 刷新指标
    void exportSession();                                // 导出会话统计

private:
    void buildTray();

    FocusPipeline pipeline_;
    Benchmarker   bench_;

    QTabWidget* tabs_;
    QLabel*     statusLabel_;
    QTimer*     statusTimer_;
    QSystemTrayIcon* tray_ = nullptr;
    bool        trayEnabled_ = true;
};

} // namespace fg

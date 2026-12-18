// ============================================================
// MainWindow.cpp —— 主窗口实现
// ============================================================

#include "ui/MainWindow.h"

#include <QApplication>
#include <QCheckBox>
#include <QFileDialog>
#include <QMenu>
#include <QMenuBar>
#include <QMessageBox>
#include <QStatusBar>
#include <QStyle>
#include <QTabWidget>
#include <QTimer>
#include <QVBoxLayout>

#include <filesystem>

#include "store/StatsStore.h"
#include "ui/BenchTab.h"
#include "ui/MonitorTab.h"
#include "ui/TrainTab.h"

namespace fg {

MainWindow::MainWindow(QWidget* parent)
    : QMainWindow(parent),
      // 级联/模型目录：可执行文件同级 models/（由构建脚本部署）
      pipeline_((std::filesystem::path(QCoreApplication::applicationDirPath()
                                          .toStdString()) / "models")
                    .string()),
      bench_(this) {
    setWindowTitle(QStringLiteral("FocusGuard —— 实时专注度监测工作台"));
    resize(1180, 720);

    // ---------------- 页签 ----------------
    tabs_ = new QTabWidget(this);
    auto* monitor = new MonitorTab(pipeline_, this);
    auto* train   = new TrainTab(pipeline_, this);
    auto* bench   = new BenchTab(bench_, this);
    tabs_->addTab(monitor, QStringLiteral("实时监测"));
    tabs_->addTab(train, QStringLiteral("样本与训练"));
    tabs_->addTab(bench, QStringLiteral("性能实验室"));
    setCentralWidget(tabs_);
    setStyleSheet("QTabBar::tab {padding:10px 22px;} QTabBar::tab:selected {border-bottom:3px solid #159782; font-weight:bold;}"
                  "QPushButton {min-height:30px; padding:2px 10px;}"
                  "QPushButton:checked {background:#11645c; color:white; border-radius:5px;}"
                  "QListWidget {padding:6px;} QListWidget::item {padding:5px;}");
    connect(train, &TrainTab::stopMonitoring, monitor, &MonitorTab::stop);
    connect(tabs_, &QTabWidget::currentChanged, this, [train](int i) {
        if (i != 1) train->closePreview();
    });

    // ---------------- 菜单 ----------------
    QMenu* fileMenu = menuBar()->addMenu(QStringLiteral("文件(&F)"));
    QAction* exportAct =
        fileMenu->addAction(QStringLiteral("导出会话统计(&E)"));
    connect(exportAct, &QAction::triggered, this, &MainWindow::exportSession);
    fileMenu->addSeparator();
    QAction* quitAct = fileMenu->addAction(QStringLiteral("退出(&Q)"));
    connect(quitAct, &QAction::triggered, qApp, &QApplication::quit);

    // ---------------- 状态栏 ----------------
    statusLabel_ = new QLabel(QStringLiteral("摄像头未启动"), this);
    statusBar()->addWidget(statusLabel_, 1);
    statusTimer_ = new QTimer(this);
    connect(statusTimer_, &QTimer::timeout, this,
            &MainWindow::refreshStatusBar);

    // ---------------- 事件 -> 托盘提醒 ----------------
    connect(monitor, &MonitorTab::eventOccurred, this,
            &MainWindow::onEventOccurred);

    buildTray();
    statusTimer_->start(1000);
}

MainWindow::~MainWindow() {
    pipeline_.stop(); // 兜底：确保工作线程在对象析构前全部join
}

void MainWindow::buildTray() {
    auto* alerts = new QCheckBox("桌面通知 · 持续闭眼 / 久坐", this);
    statusBar()->addPermanentWidget(alerts);
    if (!QSystemTrayIcon::isSystemTrayAvailable() || !QSystemTrayIcon::supportsMessages()) {
        alerts->setText("桌面通知不可用 · 仅记录事件");
        alerts->setEnabled(false);
        trayEnabled_ = false;
        return;
    }
    tray_ = new QSystemTrayIcon(this);
    tray_->setIcon(QIcon::fromTheme(QStringLiteral("eye"),
                                    style()->standardIcon(QStyle::SP_ComputerIcon)));
    auto* menu = new QMenu(this);
    QAction* toggleAct =
        menu->addAction(QStringLiteral("启用桌面提醒"));
    toggleAct->setCheckable(true);
    toggleAct->setChecked(true);
    alerts->setChecked(true);
    connect(alerts, &QCheckBox::toggled, toggleAct, &QAction::setChecked);
    connect(toggleAct, &QAction::toggled, alerts, &QCheckBox::setChecked);
    connect(toggleAct, &QAction::toggled, this,
            [this](bool on) { trayEnabled_ = on; });
    menu->addSeparator();
    QAction* quitAct = menu->addAction(QStringLiteral("退出"));
    connect(quitAct, &QAction::triggered, qApp, &QApplication::quit);
    tray_->setContextMenu(menu);
    tray_->show();
}

void MainWindow::onEventOccurred(int type, const QString& text) {
    if (!trayEnabled_ || !tray_) {
        return;
    }
    const bool important = type == static_cast<int>(FocusEvent::EyesClosed) ||
                           type == static_cast<int>(FocusEvent::BreakDue);
    if (important) {
        tray_->showMessage(QStringLiteral("FocusGuard"), text,
                           QSystemTrayIcon::Information, 4000);
    }
}

void MainWindow::refreshStatusBar() {
    if (!pipeline_.isRunning()) {
        statusLabel_->setText(pipeline_.isTraining() ? "CPU · 正在训练" :
            pipeline_.modelTrained() ? "摄像头已关闭 · 个人模型已就绪" : "摄像头已关闭 · 尚未训练");
        return;
    }
    if (pipeline_.previewOnly()) {
        statusLabel_->setText("CPU · 训练预览中 · 不记录会话或提醒");
        return;
    }
    const double workMin =
        static_cast<double>(pipeline_.continuousWorkMs(nowMs())) / 60000.0;
    statusLabel_->setText(QStringLiteral(
        "CPU · %1    采集 %2 fps    推理 %3 fps    连续工作 %4 分钟%5")
        .arg(pipeline_.modelTrained() ? "个人模型" : "基础监测")
        .arg(pipeline_.captureFps(), 0, 'f', 1)
        .arg(pipeline_.inferFps(), 0, 'f', 1)
        .arg(workMin, 0, 'f', 0)
        .arg(pipeline_.isAway() ? QStringLiteral("    [离席]") : QString()));
}

void MainWindow::exportSession() {
    const std::string outDir =
        (std::filesystem::path(QCoreApplication::applicationDirPath()
                                   .toStdString()) / "data" / "sessions")
            .string();
    auto* monitor = qobject_cast<MonitorTab*>(tabs_->widget(0));
    const auto summary = StatsStore::summarize(
        pipeline_.minuteSeries(), monitor ? monitor->awayCount() : 0,
        monitor ? monitor->fatigueCount() : 0,
        monitor ? monitor->distractCount() : 0);
    if (summary.minutes.empty()) {
        QMessageBox::information(this, QStringLiteral("导出"),
            QStringLiteral("还没有可导出的数据，请先运行监测。"));
        return;
    }
    const std::string path = StatsStore::save(summary, outDir);
    if (path.empty()) {
        QMessageBox::warning(this, QStringLiteral("导出"),
            QStringLiteral("导出失败：无法写入目录 %1")
                .arg(QString::fromStdString(outDir)));
        return;
    }
    QMessageBox::information(this, QStringLiteral("导出"),
        QStringLiteral("会话统计已保存：\n%1\n\n平均专注 %2 分，"
                       "专注占比 %3%，离席 %4 次")
            .arg(QString::fromStdString(path))
            .arg(summary.avgFocus, 0, 'f', 1)
            .arg(summary.focusRatio * 100, 0, 'f', 0)
            .arg(summary.awayCount));
}

} // namespace fg

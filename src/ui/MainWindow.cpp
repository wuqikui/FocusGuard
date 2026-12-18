// ============================================================
// MainWindow.cpp —— 主窗口实现
// ============================================================

#include "ui/MainWindow.h"

#include <QApplication>
#include <QDialog>
#include "ui/Settings.h"
#include <QCheckBox>
#include <QFileDialog>
#include <QMenu>
#include <QMenuBar>
#include <QMessageBox>
#include <QStatusBar>
#include <QStyle>
#include <QSettings>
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
      pipeline_((std::filesystem::path(QCoreApplication::applicationDirPath().toStdString()) / "models")
                    .string()),
      bench_(this) {
    setWindowTitle(QStringLiteral("FocusGuard —— 实时专注度监测工作台"));
    resize(1180, 720);

    // ---------------- 页签 ----------------
    tabs_ = new QTabWidget(this);
    auto* monitor = new MonitorTab(pipeline_, this);
    auto* train = new TrainTab(pipeline_, this);
    auto* tools = new QDialog(this);
    tools->setWindowTitle("性能实验室 · CPU 基准测试");
    tools->resize(930, 540);
    auto* layout = new QVBoxLayout(tools);
    layout->addWidget(new BenchTab(bench_, tools));
    menuBar()->addMenu("工具")->addAction("性能实验室", tools, &QDialog::show);
    tabs_->addTab(monitor, QStringLiteral("实时监测"));
    tabs_->addTab(train, QStringLiteral("校准与训练"));
    tabs_->addTab(new Settings(pipeline_, this), "提醒设置");
    setCentralWidget(tabs_);
    setStyleSheet(R"(
        QWidget {font-family:"Microsoft YaHei UI"; font-size:14px;}
        QTabBar::tab {padding:12px 24px;}
        QTabBar::tab:selected {border-bottom:3px solid #16a592; font-weight:bold;}
        QTabWidget::pane {border:0;}
        QGroupBox {font-weight:bold; border:1px solid #8d9fa6; border-radius:8px;
                   margin-top:12px; padding:20px 12px 10px;}
        QGroupBox::title {subcontrol-origin:margin; left:12px; padding:0 6px;}
        QPushButton {min-height:32px; padding:2px 10px;}
        QPushButton#primary, QPushButton:checked {background:#08776f; color:white;
                   border-radius:6px; font-weight:bold; min-height:38px;}
        QPushButton#primary:hover {background:#00655d;}
        QPushButton#primary:checked {background:#a03e37;}
        QComboBox,QDoubleSpinBox {padding:5px 10px;}
        QListWidget {padding:4px; border:0; background:#152333; color:#dae7f4; border-radius:6px;}
        QListWidget::item {padding:4px;}
    )");
    connect(train, &TrainTab::stopMonitoring, monitor, &MonitorTab::stop);
    connect(tabs_, &QTabWidget::currentChanged, this, [train](int i) {
        if (i != 1)
            train->closePreview();
    });

    // ---------------- 菜单 ----------------
    QMenu* fileMenu = menuBar()->addMenu(QStringLiteral("文件(&F)"));
    QAction* exportAct = fileMenu->addAction(QStringLiteral("导出会话统计(&E)"));
    connect(exportAct, &QAction::triggered, this, &MainWindow::exportSession);
    fileMenu->addSeparator();
    QAction* quitAct = fileMenu->addAction(QStringLiteral("退出(&Q)"));
    connect(quitAct, &QAction::triggered, qApp, &QApplication::quit);

    // ---------------- 状态栏 ----------------
    statusLabel_ = new QLabel(QStringLiteral("摄像头未启动"), this);
    statusBar()->addWidget(statusLabel_, 1);
    statusTimer_ = new QTimer(this);
    connect(statusTimer_, &QTimer::timeout, this, &MainWindow::refreshStatusBar);

    // ---------------- 事件 -> 托盘提醒 ----------------
    connect(monitor, &MonitorTab::eventOccurred, this, &MainWindow::onEventOccurred);

    buildTray();
    refreshStatusBar();
    statusTimer_->start(1000);
}

MainWindow::~MainWindow() {
    pipeline_.stop(); // 兜底：确保工作线程在对象析构前全部join
}

void MainWindow::buildTray() {
    auto* alerts = new QCheckBox("桌面通知总开关", this);
    statusBar()->addPermanentWidget(alerts);
    if (!QSystemTrayIcon::isSystemTrayAvailable() || !QSystemTrayIcon::supportsMessages()) {
        alerts->setText("桌面通知不可用 · 仅记录事件");
        alerts->setEnabled(false);
        trayEnabled_ = false;
        return;
    }
    tray_ = new QSystemTrayIcon(this);
    tray_->setIcon(
        QIcon::fromTheme(QStringLiteral("eye"), style()->standardIcon(QStyle::SP_ComputerIcon)));
    auto* menu = new QMenu(this);
    QAction* toggleAct = menu->addAction(QStringLiteral("启用桌面提醒"));
    toggleAct->setCheckable(true);
    trayEnabled_ = QSettings("FocusGuard", "Monitor3").value("desktop", true).toBool();
    toggleAct->setChecked(trayEnabled_);
    alerts->setChecked(trayEnabled_);
    connect(alerts, &QCheckBox::toggled, toggleAct, &QAction::setChecked);
    connect(toggleAct, &QAction::toggled, alerts, &QCheckBox::setChecked);
    connect(toggleAct, &QAction::toggled, this, [this](bool on) {
        trayEnabled_ = on;
        QSettings("FocusGuard", "Monitor3").setValue("desktop", on);
    });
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
    if (type >= 0 && type < 9 && pipeline_.options().alerts[type]) {
        tray_->showMessage(QStringLiteral("FocusGuard"), text, QSystemTrayIcon::Information, 4000);
    }
}

void MainWindow::refreshStatusBar() {
    if (!pipeline_.isRunning()) {
        statusLabel_->setText(pipeline_.isTraining()     ? "CPU · 正在训练"
                              : pipeline_.modelTrained() ? "摄像头已关闭 · 个人模型已就绪"
                                                         : "摄像头已关闭 · 可直接开始监测");
        return;
    }
    if (pipeline_.previewOnly()) {
        statusLabel_->setText("CPU · 训练预览中 · 不记录会话或提醒");
        return;
    }
    const double workMin = static_cast<double>(pipeline_.continuousWorkMs(nowMs())) / 60000.0;
    statusLabel_->setText(QStringLiteral("CPU · %1    采集 %2 fps    推理 %3 fps    连续工作 %4 分钟%5")
                              .arg(pipeline_.modelTrained() ? "个人模型可用" : "自动监测")
                              .arg(pipeline_.captureFps(), 0, 'f', 1)
                              .arg(pipeline_.inferFps(), 0, 'f', 1)
                              .arg(workMin, 0, 'f', 0)
                              .arg(pipeline_.isAway() ? QStringLiteral("    [离席]") : QString()));
}

void MainWindow::exportSession() {
    const std::string outDir =
        (std::filesystem::path(QCoreApplication::applicationDirPath().toStdString()) / "data" /
         "sessions")
            .string();
    auto* monitor = qobject_cast<MonitorTab*>(tabs_->widget(0));
    const auto summary = StatsStore::summarize(
        pipeline_.minuteSeries(), monitor ? monitor->awayCount() : 0,
        monitor ? monitor->fatigueCount() : 0, monitor ? monitor->distractCount() : 0);
    if (summary.minutes.empty()) {
        QMessageBox::information(this, QStringLiteral("导出"),
                                 QStringLiteral("还没有可导出的数据，请先运行监测。"));
        return;
    }
    const std::string path = StatsStore::save(summary, outDir);
    if (path.empty()) {
        QMessageBox::warning(
            this, QStringLiteral("导出"),
            QStringLiteral("导出失败：无法写入目录 %1").arg(QString::fromStdString(outDir)));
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

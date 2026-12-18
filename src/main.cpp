// ============================================================
// main.cpp —— FocusGuard 应用入口
// ============================================================

#include <QApplication>
#include <opencv2/core.hpp>

#include "ui/MainWindow.h"

int main(int argc, char* argv[]) {
    qputenv("OPENCV_OPENCL_RUNTIME", "disabled");
    cv::setNumThreads(4);
    QApplication app(argc, argv);
    QApplication::setApplicationName(QStringLiteral("FocusGuard"));
    QApplication::setOrganizationName(QStringLiteral("fg"));

    // Qt6 默认启用高分屏自动缩放，无需额外设置
    fg::MainWindow window;
    window.show();
    return app.exec();
}

// ============================================================
// main.cpp —— FocusGuard 应用入口
// ============================================================

#include <QApplication>

#include "ui/MainWindow.h"

int main(int argc, char* argv[]) {
    qputenv("OPENCV_OPENCL_RUNTIME", "disabled");
    QApplication app(argc, argv);
    QApplication::setApplicationName(QStringLiteral("FocusGuard"));
    QApplication::setOrganizationName(QStringLiteral("fg"));

    // Qt6 默认启用高分屏自动缩放，无需额外设置
    fg::MainWindow window;
    window.show();
    return app.exec();
}

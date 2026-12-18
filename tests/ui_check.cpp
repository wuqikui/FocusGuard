#include "ui/MainWindow.h"
#include <QApplication>
#include <QTabWidget>
#include <opencv2/core.hpp>

int main(int argc, char** argv) {
    cv::setNumThreads(4);
    QApplication app(argc, argv);
    fg::MainWindow window;
    window.setAttribute(Qt::WA_DontShowOnScreen);
    window.show();
    auto* tabs = window.findChild<QTabWidget*>();
    if (!tabs || tabs->count() != 3)
        return 1;
    for (int i = 0; i < 3; ++i) {
        tabs->setCurrentIndex(i);
        app.processEvents();
        if (argc > 1)
            window.grab().save(QString("screen%1.png").arg(i));
    }
    return 0;
}

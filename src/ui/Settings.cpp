#include "ui/Settings.h"
#include <QCheckBox>
#include <QDoubleSpinBox>
#include <QGroupBox>
#include <QLabel>
#include <QPushButton>
#include <QFormLayout>
#include <QVBoxLayout>

namespace fg {
Settings::Settings(FocusPipeline& pipe, QWidget* parent) : QWidget(parent) {
    auto* columns = new QHBoxLayout(this);
    columns->setContentsMargins(26, 20, 26, 22);
    columns->setSpacing(24);
    auto* left = new QVBoxLayout;
    auto* right = new QVBoxLayout;
    columns->addLayout(left, 1);
    columns->addLayout(right, 1);
    auto* detection = new QGroupBox("画面与检测", this);
    auto* toggles = new QVBoxLayout(detection);
    const auto p = pipe.options();
    auto toggle = [&](QString name, bool Preferences::*field, bool available = true) {
        auto* check = new QCheckBox(name + (available ? "" : "（模型不可用）"), this);
        check->setChecked(available && p.*field);
        check->setEnabled(available);
        toggles->addWidget(check);
        connect(check, &QCheckBox::toggled, this, [&pipe, field](bool on) {
            auto cfg = pipe.options();
            cfg.*field = on;
            pipe.configure(cfg);
        });
    };
    toggle("叠加面部关键点、手机框与肩线", &Preferences::marks);
    toggle("检测近处手机 · 结合低头判断", &Preferences::phone, pipe.models().phones());
    toggle("检测坐姿 · 双肩需同时入镜", &Preferences::posture, pipe.models().posture());
    toggle("已训练时结合个人眼态模型", &Preferences::personal);
    left->addWidget(detection);
    auto* time = new QGroupBox("触发条件", this);
    auto* form = new QFormLayout(time);
    form->setVerticalSpacing(12);
    auto add = [&](QString label, int Preferences::*field, double min, double max, int unit,
                   QString suffix) {
        auto* box = new QDoubleSpinBox(this);
        box->setRange(min, max);
        box->setDecimals(unit == 1000 ? 1 : 0);
        box->setSingleStep(unit == 1000 ? .5 : 1.);
        box->setValue(double(p.*field) / unit);
        box->setSuffix(suffix);
        box->setKeyboardTracking(false);
        form->addRow(label, box);
        connect(box, &QDoubleSpinBox::valueChanged, this, [&pipe, field, unit](double value) {
            auto cfg = pipe.options();
            cfg.*field = qRound(value * unit);
            pipe.configure(cfg);
        });
    };
    add("持续闭眼", &Preferences::eyesMs, .5, 8, 1000, " 秒");
    add("未检测到人脸", &Preferences::awayMs, 1, 60, 1000, " 秒");
    add("头姿偏移", &Preferences::distractMs, 1, 60, 1000, " 秒");
    add("连续工作", &Preferences::breakMin, 1, 180, 1, " 分钟");
    add("同类行为提醒间隔", &Preferences::cooldown, 5, 300, 1, " 秒");
    left->addWidget(time);
    left->addStretch();
    auto* notifications = new QGroupBox("选择桌面通知", this);
    auto* list = new QVBoxLayout(notifications);
    list->setSpacing(10);
    const QStringList names{"疑似离席",
                            "重新入座",
                            "持续闭眼",
                            "头姿偏移",
                            "久坐休息 · 离席满 1 分钟重置",
                            "疑似哈欠 · 有效张口 1.2 秒",
                            "疲劳趋势升高",
                            "低头且附近有手机 · 自习 2 秒，其他 4 秒",
                            "肩线倾斜超过 14° 持续 6 秒"};
    for (int i = 0; i < names.size(); ++i) {
        auto* check = new QCheckBox(names[i], this);
        check->setChecked(p.alerts[i]);
        list->addWidget(check);
        connect(check, &QCheckBox::toggled, this, [&pipe, i](bool enabled) {
            auto cfg = pipe.options();
            cfg.alerts[i] = enabled;
            pipe.configure(cfg);
        });
    }
    right->addWidget(notifications);
    auto* note = new QLabel("设置自动保存。关闭桌面通知后，事件仍会显示在监测页。离席与回座仅在状态改变"
                            "时记录，久坐每隔 30 分钟再提醒。",
                            this);
    note->setWordWrap(true);
    right->addWidget(note);
    const auto& models = pipe.models();
    auto* status = new QLabel(QString("CPU 模型自检    %1   /   %2   /   %3")
                                  .arg(models.available() ? "YuNet" : "Haar 备用")
                                  .arg(models.landmarks() ? "98 点定位" : "关键点不可用")
                                  .arg(models.eyes() ? "眼态 CNN" : "眼态 CNN 不可用"),
                              this);
    status->setWordWrap(true);
    right->addWidget(status);
    right->addStretch();
}
} // namespace fg

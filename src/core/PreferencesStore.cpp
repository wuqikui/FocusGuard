#include "core/PreferencesStore.h"
#include <QSettings>
#include <type_traits>

namespace fg {
namespace {
// 持久化键只维护一份，读写使用相同的字段和类型。
template <class Config, class Visit> void fields(Config& p, Visit visit) {
    visit("mode", p.mode);
    visit("phone", p.phone);
    visit("posture", p.posture);
    visit("marks", p.marks);
    visit("personal", p.personal);
    visit("eyesMs", p.eyesMs);
    visit("awayMs", p.awayMs);
    visit("distractMs", p.distractMs);
    visit("breakMin", p.breakMin);
    visit("cooldown", p.cooldown);
    visit("open", p.open);
    visit("closed", p.closed);
    visit("pitch", p.pitch);
    visit("yaw", p.yaw);
    visit("roll", p.roll);
    visit("width", p.width);
    visit("turn", p.turn);
    visit("down", p.down);
    for (size_t i = 0; i < p.alerts.size(); ++i)
        visit(QString("notify%1").arg(i), p.alerts[i]);
}
} // namespace
Preferences loadPreferences() {
    QSettings store("FocusGuard", "Monitor3");
    Preferences p;
    fields(p, [&](const QString& key, auto& value) {
        using T = std::decay_t<decltype(value)>;
        value = store.value(key, value).template value<T>();
    });
    return p;
}
void savePreferences(const Preferences& p) {
    QSettings store("FocusGuard", "Monitor3");
    fields(p, [&](const QString& key, const auto& value) { store.setValue(key, value); });
}
} // namespace fg

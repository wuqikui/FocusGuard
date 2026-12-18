#pragma once
#include "core/FocusPipeline.h"
#include <QWidget>

namespace fg {
class Settings : public QWidget {
  public:
    explicit Settings(FocusPipeline& pipe, QWidget* parent = nullptr);
};
} // namespace fg

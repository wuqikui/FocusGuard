#pragma once
#include "core/Behavior.h"
namespace fg {
Preferences loadPreferences();
void savePreferences(const Preferences& p);
} // namespace fg

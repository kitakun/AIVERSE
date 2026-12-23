// The content folder before platform::run() resolves it: hosts that read game.json to decide what to run.
#pragma once
#include <string>

namespace aiverse::platform {
void setContentRoot(const std::string& dir);
}

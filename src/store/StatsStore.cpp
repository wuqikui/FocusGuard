// ============================================================
// StatsStore.cpp —— 会话统计汇总与 YAML 导出实现
// ============================================================

#include "store/StatsStore.h"

#include <chrono>
#include <ctime>
#include <filesystem>
#include <fstream>

#include <opencv2/core.hpp>

namespace fg {
namespace {
std::string timestampName(std::int64_t startEpochSec) {
    // 文件名形如 focus_20261217_143005.yml，按开始时间命名
    const std::time_t t = static_cast<std::time_t>(startEpochSec);
    std::tm tmBuf{};
    localtime_s(&tmBuf, &t);
    char buf[64];
    std::strftime(buf, sizeof(buf), "focus_%Y%m%d_%H%M%S.yml", &tmBuf);
    return buf;
}
} // namespace

SessionSummary StatsStore::summarize(
    const std::vector<FocusLogic::MinuteStat>& minutes,
    int awayCount, int fatigueCount, int distractCount) {
    SessionSummary s;
    s.awayCount = awayCount;
    s.fatigueCount = fatigueCount;
    s.distractCount = distractCount;
    s.minutes = minutes;

    if (!minutes.empty()) {
        s.startEpochSec = minutes.front().minuteEpochSec;
        double sum = 0.0;
        int focused = 0;
        for (const auto& m : minutes) {
            sum += m.avgScore;
            if (m.avgScore >= 70.0f) {
                ++focused;
            }
        }
        s.avgFocus = sum / minutes.size();
        s.focusRatio = static_cast<double>(focused) / minutes.size();
        s.durationMin = static_cast<double>(minutes.size());
    }
    return s;
}

std::string StatsStore::save(const SessionSummary& s,
                             const std::string& directory) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(directory, ec);
    if (ec) {
        return {};
    }
    const std::string path = (fs::path(directory) / timestampName(s.startEpochSec))
                                 .string();

    cv::FileStorage storage(path, cv::FileStorage::WRITE);
    if (!storage.isOpened()) {
        return {};
    }
    storage << "format"       << "fg-session-v1"
       << "startEpoch"   << s.startEpochSec
       << "durationMin"  << s.durationMin
       << "avgFocus"     << s.avgFocus
       << "focusRatio"   << s.focusRatio
       << "awayCount"    << s.awayCount
       << "fatigueCount" << s.fatigueCount
       << "distractCount"<< s.distractCount;

    // 分钟序列写成两列等长矩阵，便于外部工具直接读取
    cv::Mat minuteMat(static_cast<int>(s.minutes.size()), 2, CV_64F);
    for (std::size_t i = 0; i < s.minutes.size(); ++i) {
        minuteMat.at<double>(static_cast<int>(i), 0) =
            static_cast<double>(s.minutes[i].minuteEpochSec);
        minuteMat.at<double>(static_cast<int>(i), 1) = s.minutes[i].avgScore;
    }
    storage << "minutes" << minuteMat;
    return path;
}

} // namespace fg

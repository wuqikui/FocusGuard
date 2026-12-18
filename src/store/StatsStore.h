// ============================================================
// StatsStore.h —— 会话统计持久化（cv::FileStorage / YAML）
//
// 记录一次监测会话的汇总指标与分钟级专注度序列，
// 保存到用户文档目录，可供纵向回顾或导出对比。
// ============================================================

#pragma once

#include <string>
#include <vector>

#include "core/FocusLogic.h"
#include "core/FocusTypes.h"

namespace fg {

struct SessionSummary {
    std::int64_t startEpochSec = 0;              // 会话开始时间
    double durationMin = 0.0;                    // 会话时长（分钟）
    double avgFocus = 0.0;                       // 平均专注分
    double focusRatio = 0.0;                     // 专注分 >= 70 的时间占比 [0,1]
    int awayCount = 0;                           // 离席次数
    int fatigueCount = 0;                        // 疲劳事件次数
    int distractCount = 0;                       // 分心事件次数
    std::vector<FocusLogic::MinuteStat> minutes; // 分钟级序列
};

class StatsStore {
  public:
    // 汇总当前会话：分钟序列来自管线快照，事件计数由 UI 层累积传入
    static SessionSummary summarize(const std::vector<FocusLogic::MinuteStat>& minutes, int awayCount,
                                    int fatigueCount, int distractCount);

    // 保存为 YAML；返回目标路径（失败返回空串）
    static std::string save(const SessionSummary& s, const std::string& directory);
};

} // namespace fg

# 释放后保持张开指令的对照

精确回放发现，缺列seed0的第二批在OPEN末期倾角仍小于1°；RELEASE_LIFT后退出阶段倾斜并导致四块不计分。控制器遇松爪受阻时会退回实际开度，退出时继续持有这条开度指令。

候选保留源锚点R2全部行为，只在已开始释放后的RELEASE_LIFT/RETRACT/TARGET_RETREAT/观察阶段维持原有release_goal作为最小张开指令。OPEN正常渐进开爪、抓取、源盒恢复和修复阶段保持原行为。所有信号来自控制器和公开机器人状态，不使用环境GT。

该补丁已取得一例新增原生通过，等待广泛验证。`2026-11-26-release-opening-native-r1`预注册八局：缺列0、已通过缺列seed、新缺列seed、标准basic各一对。八局完成：缺列0由6/10失败变为10/10通过；三个控制配对均通过。完整原生评测与无渲染物理干预分别存档，后者不计任务通过率。

R1动作记录位于最后guard之前，成功case的455、496步夹爪命令需使用`2026-11-26-release-final-action-reconstruction-r2`中精确回放验证的最终动作。原文件保留。后续记录采用`release-opening-course-r2`与`final-action-recording-r1`，控制动作保持R1定义。

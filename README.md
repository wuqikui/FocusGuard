# FocusGuard CPU

Windows 本地摄像头工作台，使用 Qt 6、OpenCV 和 C++20。通过人脸定位、双眼几何和个人 PCA + SVM 分类器估计眼态与头姿。实时分析、训练、基准测试均在 CPU 上运行，不需要 CUDA。应用不上传画面。

## 首次使用

1. 进入 **样本与训练**，点击 **开启训练预览**。这会结束当前监测。请保持单人正面入镜，确认两个小框覆盖眼睛。若按钮不可用，查看预览下方的光线、距离和人脸提示。
2. 点击 **采集睁眼样本**，保持睁眼。准备 2 秒后采集 3 秒，自动停止。再点 **采集闭眼样本**，立即自然闭眼，保持约 5 秒，结束时有系统提示音。随时可以再次点击停止。每个有效帧贡献两条，帧间隔至少 150 毫秒。闭眼标签由你的操作指定。
3. 每类至少 24 条后点击 **训练模型**。建议两类各录几轮，在相同光线下略微调整距离，保持数量接近。验证集按类别留出前约 20% 的样本，两类各自的命中率均须高于一半才能替换模型。相邻帧高度相关，页面准确率不能代表跨场景表现。
4. 回到 **实时监测**，开启监测。先自然眨眼，再持续闭眼约 2 秒后查看记录。若经常判断错误，检查取景、眼镜反光与标签，清空内存样本后重新采集。监测不会自动给画面打标签。

## 状态和提醒

| 检测项 | 条件 | 显示位置 |
| --- | --- | --- |
| 疑似离席、回座 | 连续 4 秒未见人脸、再次检出人脸 | 事件记录 |
| 头姿偏移 | 双眼连线滚转或位置明显偏移持续 3 秒 | 事件记录 |
| 持续闭眼 | 已训练且双眼一致判闭持续 1.5 秒 | 事件记录、可选桌面通知 |
| 久坐 | 连续工作 45 分钟，离席满 1 分钟后回座重置 | 事件记录、可选桌面通知 |

桌面通知开关在状态栏和托盘菜单中。系统可能屏蔽通知。重新开始监测会重置本次会话，需保留统计时请先从文件菜单导出。专注趋势需要有效的模型评分，未知帧不计入平均分。

人脸检测取最大人脸。眼区按人脸比例裁剪，闭眼时即使 Haar 没找到两个眼睛也能采集。裁剪位置只适合近正脸，明显侧脸、低头、遮挡、反光会影响结果。头姿和眼态不能直接测出视线方向、注意力或疲劳程度。

## 文件和隐私

以程序所在目录为准。训练成功时写入 `models/focus_model_v2.yml`。眼区特征和标签默认只保存在内存，手动保存才写入样本文件。旧版眼框尺寸规则不同，请重新采集并训练。导出的统计位于 `data/sessions`。请将程序放在可写目录，妥善保管样本、个人模型和会话数据。

## 编译与测试

本机验证环境为 Windows、Qt 6.8.3 Widgets、MinGW 13.1、OpenCV 4.13、CMake 和 Ninja。Qt 和 OpenCV 必须使用兼容的编译器和架构。仓库不含 Qt、OpenCV 或第三方级联文件。

在 Qt MinGW 环境中，将 Ninja、CMake、MinGW 和 Qt 的 bin 目录加入 PATH。以下示例需替换为自己的路径。OpenCV_DIR 指向含 OpenCVConfig.cmake 的目录，FG_CASCADE_SRC_DIR 指向 OpenCV 源码中的 data/haarcascades。

```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=C:/Qt/6.8.3/mingw_64 -DOpenCV_DIR=C:/opencv-build -DFG_CASCADE_SRC_DIR=C:/opencv/sources/data/haarcascades
cmake --build build -j 4
ctest --test-dir build --output-on-failure
windeployqt --release build/FocusGuard.exe
./build/FocusGuard.exe
```

运行时需要可找到 OpenCV DLL。CMake 从级联目录复制 haarcascade_frontalface_alt2.xml 和 haarcascade_eye.xml 到 build/models。若未复制，请检查配置和文件名。摄像头默认索引 0，优先 DirectShow，失败时尝试自动后端。摄像头报错请检查系统权限、其他程序占用和 OpenCV 视频后端。

可在配置时追加 `-DFG_TEST_PHOTO=C:/opencv/sources/samples/data/lena.jpg`，启用离线 Qt 训练页测试。它使用一张本地照片代替摄像头，验证准备时间、两个标签的计数、训练解锁及关闭预览。它不验证真人眼态分类精度，也不生成个人模型。

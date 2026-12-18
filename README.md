# FocusGuard 3 · 本地视觉监测

Qt 6 Widgets、C++20 与 OpenCV 4.13。推理在 CPU 上完成，不需要 Python、CUDA 或其他推理框架。摄像头画面只在内存中处理，应用不联网。

## 直接使用

本机从 `build-smart/FocusGuard.exe` 启动。请保留同目录的 DLL、platforms 和 models。旧版 build-cpu 使用旧算法。

1. **实时监测**  选择编程、阅读、网课或自习，点击「开始监测」。以最大人脸为目标，建议单人正面入镜，让双肩也出现在画面内。切换工作场景无需重启。阅读允许低头，网课对转头更敏感，自习允许适当低头并缩短手机提醒时间。
2. **校准与训练**  内置模型可以直接使用。若经常误判，开启训练预览，按 5 个步骤各保持约 5 秒。自然睁眼、向两侧转头、低头和闭眼的中位数用于设置个人眼态与头姿基准。与校准时相比，人脸明显变大时还会提示调整距离。校准失败不会覆盖原值。预览会结束当前监测，切出页面时自动停采。
3. **可选训练**  点击相应标签后保持睁眼或闭眼 5 秒，前 2 秒用于准备，随后每帧最多增加两条，采样间隔至少 150 毫秒。结束时系统提示音响起。两类各满 24 条可训练 PCA + SVM，建议在相近光照下各采多轮。每类前约 20% 用于验证，任何一类命中率不超过一半时不更新模型。连续帧相关度高，验证准确率不能代表跨场景精度。
4. **提醒设置**  可关闭手机和坐姿分析以降低 CPU 负载，或显示关键点及肩线。可调整提醒时间和各项桌面通知，状态栏有总开关。关闭通知仍会记录事件。系统可能屏蔽通知。
5. 如需保留本次会话统计，在下一次监测前从文件菜单导出，目录为 `data/sessions`。工具菜单保留独立的 CPU 基准测试，运行时会占用算力。

## 各个模型做什么

### 预训练深度模型

五个 ONNX 模型均通过 OpenCV 在本机 CPU 上推理。首次使用只需准备好权重，无需采集个人样本。

| 模型 | 在项目中的作用 |
| --- | --- |
| YuNet | 检测人脸位置。画面中有多人时，选取最大的人脸进行后续分析。 |
| PFLD | 定位 98 个面部关键点。程序根据眼睑、内唇等位置计算眼睛和嘴巴的开合度，并用关键点估计转头、低头和歪头角度。 |
| OCEC-S | 分别分析左右眼的小幅图像，估计每只眼睛睁开的概率，辅助判断眨眼和持续闭眼。 |
| YOLOv8n | 从画面中找出靠近人脸的手机。只有同时检测到持续低头，才触发疑似使用手机的提醒。 |
| YOLOv8n-Pose | 定位鼻尖和双肩，用鼻尖匹配当前人脸，再根据双肩连线的倾斜角度判断坐姿。 |

### 传统机器学习与个人训练

- **Haar 级联分类器**：当 YuNet 无法加载时，作为备用方案检测人脸和眼区。此时无法提供依赖 98 个关键点的哈欠检测。
- **PCA（主成分分析）**：从个人眼部样本中学习主要变化方向，把 324 维灰度和梯度特征压缩到最多 32 维，供分类器使用。
- **SVM（支持向量机）**：使用径向基核学习个人睁眼与闭眼样本的区别。训练通过后，监测时会综合个人分类结果、OCEC-S 输出和眼睑开合度判断眼态。

个人校准只调整判断基准。点击「训练模型」会重新拟合 PCA 和 SVM，五个预训练模型的权重保持不变。

## 如何理解结果

- 眼态综合眼睑开合度、双眼 CNN 输出和可选个人模型。未知帧暂停评分。闭眼持续 1.5 秒、头姿偏移 3 秒、未见人脸 4 秒、连续工作 45 分钟为默认触发条件，离席满 1 分钟后回座重置工时。
- 最近 60 秒中累计至少 15 秒有效眼态后显示闭眼时间占比。70 至 500 毫秒的闭眼后睁开计作一次眨眼。嘴部开合比达到 0.38 开始计时，达到 0.28 即可维持。累计有效张口 1.2 秒记一次疑似哈欠，短暂丢点暂停计时，超过 250 毫秒未达维持条件则重置。闭眼占比达到 25% 或近期疑似哈欠至少 3 次，趋势升高持续 3 秒后提醒。所有阈值均为启发式规则。
- 手机和人体姿态在独立任务中低频检测，旧结果最多保留 1.4 秒。持续低头且手机靠近脸部才触发手机提醒。肩线倾斜超过 14° 持续 6 秒会提醒。双肩不在取景范围时无法判断坐姿。
- 头部朝向不能直接代表视线或注意力。说话、眼镜反光、遮挡、多人切换、镜头倾斜等会影响判断。专注评分只反映眼态与头姿，疲劳趋势供日常休息参考。
- 个人设置和校准值通过 QSettings 保存在当前用户下。训练成功后写入 `models/focus_model_v3.yml`。样本仅手动保存。v3 按关键点重新裁剪，旧样本及模型请重新采集训练。清空样本不删除个人模型，可在提醒设置关闭个人模型参与判定。

## 编译

本机环境为 Windows、Qt 6.8.3、MinGW 13.1、CMake 与 Ninja。Qt 与 OpenCV 的架构和编译器必须兼容。使用 Qt MinGW 命令行，确保编译器、Qt、CMake、Ninja 已加入 PATH。

保留原 opencv-build。项目优先识别同级 build-opencv-dnn 中带有 dnn、calib3d 的 4.13 库。若需重建该库，可从项目根目录使用本机的完整 OpenCV 源码包。

```powershell
cmake -S ../3rdparty/opencv-4.13.0/sources -B build-opencv-dnn -G Ninja -DCMAKE_BUILD_TYPE=Release "-DBUILD_LIST=core,imgproc,imgcodecs,videoio,highgui,objdetect,ml,calib3d,dnn" -DBUILD_opencv_world=ON -DBUILD_EXAMPLES=OFF -DBUILD_TESTS=OFF -DBUILD_PERF_TESTS=OFF -DBUILD_opencv_apps=OFF -DWITH_OPENCL=OFF -DWITH_MSMF=OFF -DWITH_FFMPEG=OFF -DWITH_IPP=OFF -DWITH_ITT=OFF -DWITH_ADE=OFF -DWITH_DIRECTML=OFF -DWITH_DIRECTX=OFF -DWITH_OPENEXR=OFF -DWITH_OPENJPEG=OFF -DWITH_TIFF=OFF -DWITH_WEBP=OFF -DWITH_JASPER=OFF -DCPU_DISPATCH=AVX2 -DENABLE_PRECOMPILED_HEADERS=ON "-DCMAKE_CXX_FLAGS_RELEASE=-O2 -DNDEBUG"
cmake --build build-opencv-dnn --target opencv_world -j 6
```

模型不随源码入库。在项目根目录运行 `./tools/Get-Weights.ps1` 下载缺失的公开权重并校验已有文件。加 `-VerifyOnly` 仅做离线校验。也可以手动准备模型。将 [权重清单](tools/weights.tsv) 的五个文件放入根目录 models，保持清单中的本地文件名，先核对 SHA-256，再配置应用。下载来源与网络结构见 [YuNet](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet)、[PFLD](https://github.com/yakhyo/face-landmark-detection)、[OCEC](https://github.com/PINTO0309/OCEC) 和 [YOLOv8 导出文件](https://github.com/CVHub520/X-AnyLabeling/releases)。如需公开分发请分别核对上游权重及代码授权。

```powershell
cmake -S . -B build-smart -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=C:/Qt/6.8.3/mingw_64 -DFG_TEST_PHOTO=../3rdparty/opencv-4.13.0/sources/samples/data/lena.jpg
cmake --build build-smart -j 6
ctest --test-dir build-smart --output-on-failure
windeployqt --release build-smart/FocusGuard.exe
```

按本机环境替换 Qt 路径。可用 OpenCV_DIR 指向其他兼容构建，FG_CASCADE_SRC_DIR 指向 OpenCV 源码的 data/haarcascades。Qt Creator 建议使用独立构建目录，以免旧版 DLL 遮蔽新版。

FG_TEST_PHOTO 为可选的单人测试图。测试覆盖模型实际前向、逻辑与持久化、三个页面和离线模拟采集。两类采集使用同一张照片测试标签分流，不对真人准确率作出结论。

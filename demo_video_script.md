# Demo Video Script (演示视频脚本)

目标时长 2–3 分钟,屏幕录制,展示推理应用的完整流程。
建议按以下顺序录制:

## 1. 项目结构概览 (~20 秒)
- 打开终端,`ls` 展示项目结构(src/ data/ models/ figures/ outputs/)
- 一句话说明:从零实现的 Transformer EN→ZH 翻译系统

## 2. 启动推理应用 (~20 秒)
- 运行 `conda run -n nlp_project python src/app.py`
- 展示加载 checkpoint 的日志输出,浏览器打开 http://127.0.0.1:7860

## 3. 实时翻译演示 (~60 秒)
- 输入一个示例句(界面自带示例):"I like to read books."
- 展示输出三栏对照:
  1. 模型翻译(中文)
  2. **第三方回译(Google / MyMemory)**——观众直接对比往返结果和原文
  3. 推理耗时(毫秒)
- 再输入 2–3 个自定义句子,例如:
  - "The weather is nice today."
  - "He doesn't know what to do."
  - 一个较长的句子,展示长句翻译效果
- 展示响应是实时的(无需训练)

## 4. 评估与错误分析 (~40 秒)
- 快速打开 `outputs/error_analysis.md` 滚动浏览
- 打开 `figures/04_training_curves.png` 和 `05_error_analysis.png`
- 口述 1–2 个具体 bad case 和原因(从报告中挑)

## 5. 结尾 (~10 秒)
- 一句话总结:完整 pipeline(数据 → 预处理 → 模型 → 训练 → 评估 → 应用)

## 录制建议
- macOS 自带录屏:Shift+Cmd+5 即可
- 导出 MP4,随源码一起提交

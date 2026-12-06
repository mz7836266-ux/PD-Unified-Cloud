# PD Unified Cloud V0.1.1-cloud.1

瞬目 V0.3.1 + 语音 V0.3.2，基于 PD_Unified_Local_011.zip。仅开发测试，不是诊断工具。

## 上传 GitHub
1. 创建独立仓库 `PD-Unified-Cloud`（仅代码，无患者资料）。不修改现有 PD-ET-Digital-Lab 及其 YAML。
2. 解压本 ZIP。进入解压后包含 `app`、`pdmm`、`pdvoice`、`vendor`、`requirements.txt`、`packages.txt` 的目录。
3. 在新仓库根目录上传上述全部文件及文件夹，保留目录层级，尤其是 `.streamlit/config.toml`。不要仅上传 ZIP。提交到 `main`。
4. GitHub 仓库应存在 `app/unified_app.py`、`app/pages/`、`vendor/blink_core/models/face_landmarker.task`、`cloud_session.py`、`requirements.txt`、`packages.txt`。

## Streamlit Community Cloud
1. 打开 https://share.streamlit.io/ 并登录，授权访问该 GitHub 仓库。
2. Create app / Deploy a public app from GitHub（仅非患者开发演示）。Repository：`mz7836266-ux/PD-Unified-Cloud`；Branch：`main`；Main file path：`app/unified_app.py`。
3. Advanced settings：Python 3.11；建议自定义可用子域名 `pd-unified-cloud`（若已被占用，换一个）。点击 Deploy。
4. 以实际生成的 streamlit.app 地址为准。打开后确认页中显示 Blink V0.3.1、Voice V0.3.2。首次先使用语音页内置合成音频，再用不含真实患者信息的授权测试视频确认模型加载和复核。云端在美国，国内访问仍可能不稳定。
5. 如果失败，查看 Manage app / Logs。不要随意更换算法版本。已有本地程序继续保留。若需要限制访问，优先配置 private app 并授权测试者。

## 云端改动
- 去除本地 127.0.0.1 绑定；单文件上传上限 100 MB；提供 ffmpeg/ffprobe、libGL 等 Linux 系统依赖配置。
- 保留原 Python 依赖版本及 Face Landmarker 模型。三个页面统一使用同一会话独立临时目录；不同会话不共用语音数据库及瞬目文件。支持主动清空当前会话文件和状态；会话结束的自动清理依赖进程生命周期，不保证即时或彻底删除所有服务器缓存。
- 仅使用合成或非患者授权测试素材；不得上传真实患者数据。云端分析会将媒体发送到服务器。及时导出，服务器重启或连接中断可能丢失结果。
- 不改变核心瞬目识别阈值、语音 DSP、测试流程、原有导出格式。修改 unified_core 的可选数据目录参数及页面存储路径。

## 本地回归检查
`PYTHONPATH=. python tests/test_blink_v031.py`（11项通过）
`PYTHONPATH=. python tests/test_cloud_storage.py`（1项综合测试通过：120 Hz 合成音频、会话隔离、模拟瞬目导出、主动删除）。
Python compileall 通过。当前环境缺少 Streamlit 和 MediaPipe，未实测完整云端 UI、真实模型推理、远程设备兼容性、并发压力或完整依赖安装。

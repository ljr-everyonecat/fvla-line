# FVLA Line · 假人腹部直线扫查

这套程序从 RealBot01 的 MCAP 录制中学习右臂扫查动作，使用 OpenPI π0.5。所有命令都要手动运行。离线评测只输出预测和统计，不向机器人发送指令。

## 团队开发入口

[组员上手和提交规范](CONTRIBUTING.md) · 从 `develop` 创建个人分支，提交 Pull Request 时选 `develop` 为目标。原版对照固定在 `v1.0.0`，力反馈实验快照固定在 `1ed5a85`。

## 力反馈实验分支

[先看力反馈验证和对照实验](FORCE_LOOP.md)。原版保留在 A6000 的 `~/fvla-line`，本分支在 `~/fvla-line-loop`。模型架构不变。新增的执行层已经过仿真，实机运动驱动尚未对接。

## 在已配置好的 A6000 上开始

在 VS Code 远程终端中进入项目根目录，先做自检。新机器请先看下方的「首次安装」。

```bash
# 在自己克隆的项目根目录运行
bash scripts/verify.sh
```

看到 34 项测试通过、三个画面名称和 `actions 10 x 7`，说明代码、数据格式和模型接口可以衔接。自检用模拟录制和 CPU，不启动训练。权重只检查关键文件是否存在。

| 输入 | 用途 |
|---|---|
| 胸部深度相机自带的彩色图 | 看假人和扫查区域 |
| 同一相机的原始 16 位深度图 | 表示表面远近及无效像素 |
| 右腕彩色图 | 看探头附近的细节 |
| 七个关节实测角度、三个力、三个力矩 | 描述右臂现在的位置和受力，共 13 个数 |
| 任务文字 | 指定要完成的扫查动作 |

示教答案取自 `/robot_master/cmd` 右臂目标。每个样本学习未来 10 步的关节变化，预测结果还原成每步 7 个关节的绝对角度，单位为弧度。评测时不把答案传给模型。当前版本不使用左腕、头部画面或超声影像。

## 1 · 选一条录制，检查画面和力

把原始录制放在 `datasets/时间戳目录/` 下，或用下面第一行指定已存在的录制根目录。每条应有一个完整 MCAP 与 metadata.yaml。输入文件夹名后按回车。更换终端需要重新设置变量。

```bash
export FVLA_INBOX="$HOME/VLA_Realbot01/datasets/realbot01/mcap_inbox"
ls -1 "$FVLA_INBOX" | tail -15
read -r -p '录制文件夹名 ' ep
bash rgbd3/run.sh qc --details "$FVLA_INBOX/${ep:?}"
```

出现「不通过」或「检查未完成」先排查。出现「需复核」要回放对应时间。下面示例假设录制开始后第 1–2 秒悬空静止，第 4–14 秒完整扫查。请按本条回放修改这四个秒数。

```bash
bash rgbd3/run.sh force "${ep:?}" --hover 1 2 --sweep 4 14 --out "qc/$ep.json"
```

用悬空读数扣除偏差，检查沿探头轴的压紧力在 3–8 N 内的时间是否至少占完整扫查的 80%。不要裁掉中途掉压、停顿或按重的片段。还要人工确认方向、区域、抬离及复核项。力评分返回码 0 表示占比达标且没有提示，1 表示达标但需复核，2 表示未达标，3 表示未完成。该指标衡量示教，不能代替实机控力验证。

## 2 · 对齐、分组和打包

程序每隔 0.1 秒取当时可用的右臂反馈，匹配已经收到的三路画面，再取从反馈记录时刻起的第一条有效目标。这里按记录时间和消息头匹配，无法据此证明硬件同步。每条生成一个 NPZ，无需先导出 Excel 或视频。

```bash
task='使用右臂探头沿假人腹部指定方向完成一次直线扫查，保持稳定接触，随后抬离。'
bash rgbd3/run.sh pack --split pilot --prompt "$task" --out aligned/pilot "$FVLA_INBOX/${ep:?}"
bash rgbd3/run.sh inspect aligned/pilot
```

看到 PACKED 后复查。REVIEW 表示需要排查。试采目录不参加正式训练。请在本机的 `episodes.csv` 登记分组。首次安装会从空模板创建此表，程序不会从表格自动选数据。同一次复位的近似录制放同一组。全组录满 200 条后统一筛选，合格数据至少 80 条，不足时补录。固定分组后再开始对照实验。

逐条修改 ep，每次只把 group 设为 train、val 或 test 其中之一。正式数据放在同一个版本目录。相同来源不要跨组，原有文件不会被覆盖。

```bash
read -r -p '已通过质检的录制文件夹名 ' ep
group=train
bash rgbd3/run.sh pack --split "$group" --prompt "${task:?}" --out aligned/v1 "$FVLA_INBOX/${ep:?}"
bash rgbd3/run.sh inspect aligned/v1
```

## 3 · 手动试训和离线评测

先确认 train 和 val 两组都有数据，显卡空闲，检查点有足够磁盘空间。以下命令会使用 GPU。结果目录必须是新名字。

```bash
nvidia-smi
bash rgbd3/run.sh train aligned/v1 runs/check01 --steps 5
cat runs/check01/checkpoint.txt
bash rgbd3/run.sh eval aligned/v1 runs/check01 --split val
```

五步只检查能否训练、保存、重载。正式训练用新的运行名，从 π0.5 基础权重开始。语言主权重冻结，更新语言侧 LoRA、视觉编码器和动作专家。模型只使用训练组计算归一化统计。

```bash
read -r -p '正式训练步数 ' steps
bash rgbd3/run.sh train aligned/v1 runs/line01 --steps "${steps:?}"
bash rgbd3/run.sh eval aligned/v1 runs/line01 --split val
```

在运行目录看 `eval_val.json`。先比较预测误差 mae_deg 和保持不动的误差 hold_mae_deg。再看错配深度后的误差 wrong_depth_mae_deg。版本选定后才用测试组执行一次终测。

```bash
bash rgbd3/run.sh eval aligned/v1 runs/line01 --split test
```

## 文件在哪里

| 路径 | 用处 |
|---|---|
| [rgbd3/run.sh](rgbd3/run.sh) 和 [env.sh](rgbd3/env.sh) | 统一入口，使用项目自己的 .venv 与源码 |
| [check_mcap.py](rgbd3/check_mcap.py) 和 [force_qc.py](force_qc.py) | 检查数据完整性和示教力占比 |
| [pack.py](rgbd3/pack.py) 和 [recording.py](rgbd3/recording.py) | 解析反馈与指令，打包对齐结果 |
| [rgbd.py](rgbd3/rgbd.py) 和 [wrist.py](rgbd3/wrist.py) | 深度编码、右腕 H.265 解码和逐帧核对 |
| [depth_policy.py](rgbd3/depth_policy.py) 和 [openpi_fvla.py](rgbd3/openpi_fvla.py) | 三路图像、七轴与力输入，模型配置及动作还原 |
| [train_depth.py](rgbd3/train_depth.py) 和 [evaluate_depth.py](rgbd3/evaluate_depth.py) | 训练、保存、重载、离线评估 |
| [vendor/openpi](vendor/openpi) | 随项目保存的模型源码、训练入口、依赖锁和许可证 |
| [readonly_rgbd.py](rgbd3/readonly_rgbd.py) 和 [predict_snapshot.py](rgbd3/predict_snapshot.py) | 可选的只读快照及预测。采样端另需 ROS 2、rm_robot_interfaces 和 sensor_msgs，未验证现场运行 |

## 首次安装

推荐 Linux x86_64、Python 3.11、uv、FFmpeg（含 ffprobe、libx265）和支持 CUDA 12 的 NVIDIA 驱动。进入仓库根目录执行：

```bash
bash scripts/setup.sh
bash rgbd3/run.sh test
```

setup.sh 会在项目内创建 .venv。若需指定解释器，可先设置 FVLA_PYTHON。OpenPI 的 Python 依赖由 vendor/openpi/uv.lock 固定，MCAP 相关版本见 requirements.txt。首次安装需要网络或已有的 uv 缓存与本地 .wheels 目录。

模型文件由使用方单独准备，不随仓库上传。默认在 `~/.cache/openpi` 下查找 `big_vision/paligemma_tokenizer.model` 和 `openpi-assets/checkpoints/pi05_base/params/`。可通过 OPENPI_DATA_HOME 指定缓存根目录，或用 FVLA_PARAMS 指定完整的基础权重目录。参见 [OpenPI 上游说明](https://github.com/Physical-Intelligence/openpi/tree/215abfb217dbac7d5f1273282331b9b1866c0479)。准备好后运行 `bash scripts/verify.sh`。

## 怎样保存代码版本

每次实验前用 `git status` 检查改动，按文件名添加需要保存的源码，核对后再提交。例子：

```bash
git status --short
git add rgbd3/depth_policy.py
git diff --cached
git commit -m "调整三路视觉输入"
git log --oneline -5
```

每次训练把代码提交号和是否有未提交改动写入运行目录的 `version.json`。dirty 为 true 时，提交号无法单独还原当次改动。请保留本地数据划分、完整运行目录和检查点。不要将账号、原始录制、训练数据和模型权重加入 Git。

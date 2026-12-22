# 组员从这里开始

本项目研究右臂在教学假人腹部的直线扫查。平扫期间轴向力在 3–8 N 的时间占比目标为至少 80%。模型已具备训练接口，力调节已完成仿真和只读采样验证。尚未完成直线模型的正式训练、真实运动驱动接线或实机闭环验收。

| 版本 | 用途 |
|---|---|
| `main`，标签 `v1.0.0`，提交 `d2c11e7` | 原版 FVLA 基线，复现实验请固定标签 |
| `feature/line-force-loop`，提交 `1ed5a85` | 已在机器人测试的闭环算法和只读接口快照，复现时固定提交 |
| `develop` | 团队集成分支，新功能从这里开个人分支，评审后合回这里 |

## 第一次改代码

用自己的 GitHub 账号接受邀请。以下命令在个人开发电脑或自己的独立目录中运行。不要多人共用服务器的同一工作目录，不要共用账号令牌。没有 GitHub CLI 可在仓库主页的 Code 菜单复制 HTTPS 地址，用 git clone -b develop 克隆。

```bash
gh repo clone ljr-everyonecat/fvla-line -- -b develop
cd fvla-line
git status -sb
git switch -c feat/improve-force-check
```

上面最后一行是示例，请为每项任务取不同分支名。先在 Issue 确认任务、负责人、接口与验收方法。新同学可从下列工作中认领一项。

| 方向 | 代码入口 | 交付内容 |
|---|---|---|
| 数据质检与对齐 | force_qc.py、rgbd3/pack.py、inspect_packs.py | 用匿名或合成样例复现输入异常，给出失败或复核原因 |
| 三路视觉与训练 | rgbd3/depth_policy.py、train_depth.py、evaluate_depth.py | 固定按复位组划分的数据，保存归一化、版本和验证集误差 |
| 力反馈与对照 | rgbd3/force_scan.py、line_demo.py、policy_shadow.py | 对同一权重报告原始预测和反馈建议，区分仿真与真实执行 |
| 观测与部署 | rgbd3/ros_feedback.py、readonly_rgbd.py、force_preflight.py | 检查数据新鲜度、异常中止和只读边界，无需发出运动指令 |

原始录制留在实验室受控存储。上传节点启动时可能清理未关联的个人目录，不要用录制工作区保存唯一副本。训练前核对独立归档、元数据与哈希。历史录制要复查同姿态悬空基线及目标指令空档。不要把软件时间匹配当成硬件同步。

## 怎么验证

有 Python 3.10+ 和 NumPy 时可先跑下面的控制算法测试，不需要 GPU、机器人或模型权重。完整项目环境按 [README](README.md) 配置。

```bash
(cd rgbd3 && python3 -B -m unittest test_line_loop test_scan_bridge)
```

配置好独立训练环境后运行 `bash scripts/verify.sh`。具体仿真和评测流程见 [闭环对照说明](FORCE_LOOP.md)。两组共享同一检查点和归一化数据。原版也读六维力，闭环版多了执行阶段的力调节。固定深度仿真不能替代两组实测。

## 怎么提交

只暂存自己核对过的文件。示例路径请按改动替换。

```bash
git status --short
git add rgbd3/test_line_loop.py
git diff --cached --check
git diff --cached
git commit -m "补充反馈数据异常测试"
git push -u origin HEAD
```

在 GitHub 提交 Pull Request 时手动选 **base = develop**，compare 选个人分支。请另一名同学检查改动和测试记录，合并后再开下一条分支。以上是协作约定，未开启强制分支保护。不要提交凭据、设备网络配置、原始数据、模型权重、现场影像、工作区或内部交接压缩包。

## 只读部署包

在已提交的干净 Linux 克隆中运行 `bash scripts/package_readonly.sh`。输出为本机新临时目录，里面有版本记录 REVISION、力检查目录和 snapshot- 开头的观测目录。打包过程不连接设备。脚本从本次提交提取依赖，修改依赖关系时要同步更新清单并在隔离目录复测。每个目录里的 SHA256SUMS 供完整性检查。

设备端仅在获授权的独立目录按 [现场检查说明](FORCE_LOOP.md) 复测。力检查目录内的 `bash check.sh test` 为自检，`bash check.sh sim` 为虚拟接触。悬空检查须先确认现场状态。快照需使用训练时相同的提示词。两份启动器都没有机器人运动入口。示例和脚本运行需要对应环境，不要将服务器虚拟环境复制到机器人。

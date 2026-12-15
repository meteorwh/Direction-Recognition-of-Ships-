# 光学遥感舰船艏向识别（YOLOv5s + K-means++ + PCA + 端点角描述子）

本仓库是论文 **“A Hierarchical Framework for Recognition of Ship Orientation in
Optical Remote Sensing Images Based on YOLO and Multi-Layer Geometric Features”**
（Sensors 投稿，稿号 sensors-4695227，major revision）的公开参考实现
（public reference implementation）。方法为 coarse-to-fine 三阶段流水线：

```
原始影像
  └─ 阶段 1  YOLOv5(n/s/m/l) 检测 HBB ──► NMS(conf .3 / IoU .5) ──► 裁剪 ROI
        └─ 阶段 2  K-means++(k=3, 特征 [λX, λY, I]) ──► 最大连通域 = 船体掩膜
              └─ 阶段 2.5  形态学 + 最大外轮廓 + σ≈2px 高斯平滑 + 等弧长重采样
                    └─ 阶段 3  PCA 主轴 u1 ──► 两端点 P1/P2 ──► 端点角描述子 D=|tanθ|
                          └─ D 较大的端点为艏；ΔD 作为置信度（互补角同分，见 §5.1）
```

评测口径与论文一致：**A_OA = N_correct / 1228 × 100%**，测试集官方划分的全部实例
都进分母；漏检、缺失候选区域、主轴不定、退化端点与并列（tie）一律计错（修订稿
§2.3.4）。几何阶段仍可返回回退端点，但评测不把它算作正确。

---

## 1. 目录结构

```
configs/default.yaml       所有超参数的唯一来源（每项标注来源 [P]/[S]/[E]）
data/prepare_hrsc.py       官方 XML → YOLO HBB 标签 + 艏向 GT + gt_issues.csv
detect/train_yolo.py       调用官方 YOLOv5 训练（n/s/m/l × seed 0/1/2）
detect/infer_yolo.py       推理 + NMS，导出逐图检测框 JSON
geometry/segment.py        K-means++ 分割、最大连通域、可疑掩膜标记
geometry/contour.py        掩膜清理、轮廓提取、周期高斯平滑、等弧长重采样
geometry/orientation.py    PCA 主轴、端点、D=|tanθ|（字段名 kappa）、艏艉判定、退化回退
eval/evaluate.py           A_OA / mAP50 / FPS / ΔD 分层 / 形态分层 / 种子聚合
eval/ablation.py           表 3 阶段输出与吞吐（Baseline / Model A / Model B）
eval/backbone_study.py     表 4 骨干对比（另附辅助标准误列）
eval/sensitivity.py        邻域偏移 s × 空间权重 λ 敏感性网格
eval/visualize.py          论文图 3–6、图 8 的 300 dpi PNG
common/                    配置加载/校验、日志、失败报告、JSON/CSV I/O
tests/                     单元测试（合成椭圆、尖头船体、已知角三角形等）
scripts/run_all.sh|ps1     一条命令复现全流程
third_party/yolov5/        官方 YOLOv5 v7.0.0（裁剪，未修改，见 NOTICE）
datasets/ weights/ runs/   数据、权重、结果（均 git-ignored）
```

`third_party/yolov5/THIRD_PARTY.md` 记录了上游版本（v7.0.0，commit
`3ed4f0f`）与删除的文件清单；该目录只作为子进程被调用，其 `utils`/`models`
不会与仓库自身模块冲突。

---

## 2. 环境

论文实验环境（也是本仓库的目标环境）：

| 组件 | 版本 |
|---|---|
| OS | Windows 10 |
| GPU | NVIDIA GeForce RTX 3050 Ti, 4 GB |
| PyTorch / CUDA | 1.9.0 / 11.1 |
| Python | 3.9 |

```bash
conda create -n hrsc python=3.9 -y && conda activate hrsc
pip install torch==1.9.0+cu111 torchvision==0.10.0+cu111 \
    -f https://download.pytorch.org/whl/torch_stable.html
pip install -r requirements.txt
```

> 说明：`requirements.txt` 固定了 numpy<2（torch 1.9 兼容）、opencv-python 4.5.5、
> scikit-learn 1.0.2 等版本。`torch`、`cv2` 只在实际跑检测/分割时需要；纯几何与
> 统计单元测试只需 numpy/scipy/scikit-learn/PyYAML/Pillow/matplotlib。

---

## 3. 数据准备

1. 下载 HRSC-2016 官方发布（HUST 图像识别与人工智能实验室），保持原始目录：
   ```
   datasets/HRSC2016/HRSC2016/
     AllImages/*.bmp
     Annotations/*.xml
     ImageSets/Main/{train,val,test}.txt
   ```
   官方划分为 **train 436 图 / 1207 实例、val 181 / 541、test 444 / 1228**；代码会
   在 `data.enforce_expected_counts: true` 时校验这组数字，不一致直接报错，绝不
   “自动修正”划分。
2. 生成检测标签与艏向 GT：
   ```bash
   python data/prepare_hrsc.py --config configs/default.yaml --run-id main
   ```
   产物：
   - `datasets/HRSC2016/yolo/`：`images/{train,val,test}`、`labels/.../*.txt`
     （`0 cx cy w h`，单类 `ship`）、`hrsc2016.yaml`
   - `datasets/HRSC2016/gt/bow_gt.json`：每实例
     `{image_id, instance_id, bbox, center, header_point, bow_end_sign, …}`
   - `datasets/HRSC2016/gt/gt_issues.csv`：异常实例清单
   - `runs/prepare/main/prepare_summary.json`：各划分实例数、异常数、失败分类

### 3.1 艏向 GT 的定义（不含任何形状规则）

- 旋转框 `(mbox_cx, mbox_cy, mbox_w, mbox_h, mbox_ang)` → 长轴单位向量 `u`
  （取 `w/h` 中较长边；`auto` 模式在 `|mbox_ang| > 2.0` 时判定标注为角度制）。
- `g = header − 旋转框中心`，`bow_end_sign = sign(g · u)`。
- **不使用**轮廓宽窄、曲率、对称性等任何几何规则生成 GT，避免与被评方法循环论证。

### 3.2 异常统计（不剔除，仍进分母）

| 异常类型 | 判定规则（`data.gt.issue_rules`） | 处理 |
|---|---|---|
| `header_missing` | XML 无 `header_x/header_y` | `bow_end_sign=0`，计入分母，恒判错 |
| `header_nonfinite` | 解析为非有限值 | 同上 |
| `header_near_center` | `/g·u/ < 0.25 × (L/2)` | `sign=0`，写 issues |
| `header_off_axis` | `angle(g,u) > 60°` | `sign=0`，写 issues |
| `degenerate_rotated_box` | 长边 < 4 px | `sign=0`，写 issues |

具体数量由数据决定，运行 `prepare_hrsc.py --update-readme` 后会自动填进下表（本仓库
不预填数字，避免与真实数据不符）：

<!-- GT_ISSUES_BEGIN -->
| split | 实例数 | 异常实例数 | 异常率 | header_missing | header_near_center | header_off_axis | degenerate_rotated_box |
|---|---|---|---|---|---|---|---|
| train | — | — | — | — | — | — | — |
| val | — | — | — | — | — | — | — |
| test | — | — | — | — | — | — | — |

> 尚未在真实 HRSC-2016 上运行；执行准备脚本并加 `--update-readme` 会替换此表。
<!-- GT_ISSUES_END -->

```bash
python data/prepare_hrsc.py --config configs/default.yaml --run-id main --update-readme
```

---

## 4. 一条命令复现

Windows（论文环境）：

```powershell
.\scripts\run_all.ps1
```

Linux/macOS：

```bash
bash scripts/run_all.sh
```

常用开关：`SKIP_PREPARE=1`、`SKIP_TRAIN=1`（复用已训练权重）、
`BACKBONES="s"`、`SEEDS="0"`。全流程产物：

```
runs/prepare/main/            数据统计与 gt_issues
runs/train/main/yolo/<bb>_seed<k>/   YOLOv5 训练结果（best.pt / last.pt / hyp.yaml）
runs/detect/<bb>_seed<k>/     detections_test.json
runs/evaluate/<bb>_seed<k>/   result_test.json、instances_test.csv、predictions_test.json
runs/ablation/main/           table3_ablation.csv
runs/backbone_study/main/     table4_backbones.csv
runs/sensitivity/main/        sensitivity_grid.csv
runs/figures/main/png/        论文配图
```

分阶段命令：

```bash
python data/prepare_hrsc.py   --config configs/default.yaml --run-id main
python detect/train_yolo.py   --config configs/default.yaml --run-id main --backbones s --seeds 0
python detect/infer_yolo.py   --config configs/default.yaml --run-id s_seed0 \
       --weights runs/train/main/yolo/s_seed0/weights/best.pt --split test
python eval/evaluate.py       --config configs/default.yaml --run-id s_seed0 \
       --detections runs/detect/s_seed0/detections_test.json --split test
```

`--set a.b=value` 可在不改文件的前提下覆盖任一项，例如
`python eval/evaluate.py --set orientation.kappa.formula=sin ...`。

---

## 5. 超参数来源

完整清单见 `configs/default.yaml`，每行末尾的标签含义：

- **[P]** 论文给出（Table 2/3/4、§2.2–§2.4）
- **[S]** 论文未给出、由任务书建议（本仓库照此实现）
- **[E]** 工程选择（固定、可审计；论文未讨论，README 与代码注释均说明）

| 参数 | 值 | 来源 | 位置 |
|---|---|---|---|
| 输入分辨率 / batch / epochs | 640 / 2 / 200 | [P] | `detect.train` |
| 优化器 / lr0 / lrf | SGD / 0.01 / 0.1（余弦退火到 0.001） | [P] | `detect.train` |
| momentum / weight decay | 0.937 / 0.0005 | [P] | `detect.train` |
| 数据增强 | mosaic 1.0、scale 0.5、fliplr 0.5；其余置 0 | [P] | `detect.train.augment` |
| NMS / conf | IoU 0.5 / 0.3 | [P] | `detect.infer` |
| 训练种子 / 骨干 | 0,1,2 / n,s,m,l | [P] | `project.seeds`、`detect.backbones` |
| ROI 边距 | 5% | [S] | `segment.roi.margin_ratio` |
| 空间权重 λ | 0.3 | [P] | `segment.features.spatial_weight` |
| 坐标归一化 | x/M, y/M（M = 较长裁剪边） | [P] | `segment.features.spatial_norm` |
| K-means k / init / n_init | 3 / k-means++ / 10 | [P] / [P] / [E] | `segment.kmeans` |
| 形态学核 | 3×3（失败回退 5×5） | [S] | `contour.morphology` |
| 轮廓平滑 σ | 2 px（周期高斯） | [P] | `contour.smooth.sigma_px` |
| 重采样 | 固定 N=200 点 | [P] | `contour.resample.mode` |
| 邻域偏移 s | s = min(max(5%L, 5 px), P/4) | [P] | `orientation.kappa` |
| 描述子 D（代码 kappa） | \|a×b\|/\|a·b\|（= \|tanθ\|，Eq. 6） | [P] | `orientation.kappa.formula` |
| 退化 / 并列判定 | 弦<1 px、\|a·b\|<1e-6、\|θ−90°\|<2°、ΔD≤1e-9 为 tie | [P] | `orientation.degenerate` |
| 退化 / tie 的评分 | 评测一律计错（几何阶段仍返回回退端点） | [P] | `eval/evaluate.py` |
| 匹配 IoU / 顺序 | 0.5 / 置信度降序贪心 | [P] | `eval.detection` |
| ΔD 分组阈值 | 0.10 | [P] | `eval.strata.delta_kappa` |
| FPS 协议 | 预热 10 次、计时 100 次、cuda 同步、无磁盘 I/O | [E] | `eval.timing` |

### 5.1 与任务书 / 旧稿的差异与符号对照

1. **描述子公式**：任务书写作 `|v1×v2|/(‖v1‖‖v2‖)`（正弦）；修订稿 Eq (6) 明确为
   `D_i = |det(a_i,b_i)| / |a_i^T b_i| = |tanθ_i|`。仓库默认 `tan`，`formula: sin`
   可切回正弦形式；两者 ΔD 尺度不同，不可混用 0.10 分层。
2. **互补角**：修订稿明确指出 60° 与 120° 给同一 D，较大的 D 对应更接近 90° 的
   端弦角，因此 D 不是“越尖锐越大”的曲率代理。仓库按此实现（只把
   `|θ−90°| < 2°` 或 `|a·b| < 1e-6` 判退化）。旧稿“|θ|≥90° 不参与排序”的表述与
   早期 README 的“本仓库修改”说明已过时：新稿采用了可排序的写法。
3. **符号对照**：论文用 `D_i` / `ΔD`；代码、JSON 与 CSV 字段沿用 `kappa` /
   `delta_kappa` 以兼容早期版本。论文中的 D 即代码里的 kappa。
4. **表 3 与评测规则**：修改稿删除了 Table 3 的 50% 机会水平与精度列，并把
   并列/退化计为错误；`eval/ablation.py` 与 `eval/evaluate.py` 已按新稿调整。

---

## 6. 评测协议

- **A_OA**：按修订稿 §2.3.4，检测按置信度降序、IoU≥0.5 与 GT 匹配；比较
  `(预测艏端点 − GT 中心)` 与 `(GT header − GT 中心)` 在 GT 长轴上的非零符号。
  漏检、缺失候选区域、主轴不定、退化端点与 tie 均判错；`n_missed`、`n_degenerate`、
  `n_ties` 分别汇报。可选 `criterion: axis_angle` + 角度阈值（默认关闭）。
- **mAP50**：单类、IoU 0.5、all-point 插值（与 YOLOv5 一致），由低置信度检测
  （`export_conf_thres=0.001`）计算，置信度阈值仅用于艏向统计。
- **种子统计**：3 个种子给均值 ± 样本标准差（ddof=1），与修订稿 Table 4 一致。
  `aggregate_seeds` 另算二项标准误与合并标准误（`se_*` 列），仅作辅助诊断；修订稿
  明确只作描述性比较，未做配对检验。
- **ΔD 分层**：`ΔD<0.10` 组的占比、占全部错误的比例、该组与其余组的错误率。
- **形态分层**：按 PCA 特征值比 λ1/λ2（长宽比代理）分组统计 A_OA。
- **FPS / ms/frame**：端到端（检测+聚类+主轴+端点比较），预热 10 次、计时 100 次、
  `torch.cuda.synchronize`、图像预解码（不含磁盘 I/O），batch=1；与仓库公开示例
  一致，每帧只处理第一个检测。`ms/frame = 1000/FPS` 由未取整吞吐计算。

---

## 7. 结果（论文报告值，待本仓库复现核对）

以下数字摘自论文，**不是本仓库的运行结果**；本机（见 §10）无 GPU/PyTorch，未能
执行训练。复现后以 `runs/` 下的 JSON/CSV 为准。

| 指标 | 论文值 |
|---|---|
| 检测 mAP50（HBB, test） | 89.50 ± 0.31% |
| 艏向准确率 A_OA（1228 实例） | **92.51 ± 0.42%** |
| FPS（RTX 3050 Ti，整条流水线） | 40.1 |
| 参数量 / GFLOPs（YOLOv5s） | 7.23 M / 16.52 |

表 3（阶段输出与吞吐，修订稿已删除 50% 机会水平与精度列）：

| 配置 | 处理内容 | 输出 | FPS | ms/frame |
|---|---|---|---|---|
| Baseline | YOLOv5s detection | Horizontal box | 67.6 | 14.79 |
| Model A | Baseline and clustering | Candidate region | 42.1 | 23.75 |
| Model B | Model A, PCA and endpoint comparison | Predicted bow end | 40.1 | 24.94 |

表 4（骨干）：n 1.9M/4.5G/87.03±0.36/90.17±0.63/55.4；s 7.23M/16.52G/89.50±0.31/
92.51±0.42/40.1；m 21.2M/48.0G/90.61±0.37/93.27±0.42/25.3；l 46.5M/109.1G/
90.99±0.40/93.57±0.42/16.7。

---

## 8. 可视化（论文图 3–6、图 8）

```bash
python eval/visualize.py --config configs/default.yaml \
    --predictions runs/evaluate/s_seed0/predictions_test.json --run-id main
```

每个样本导出四联图 `(a) 裁剪 → (b) 聚类掩膜 → (c) 主轴与端点 → (d) 艏向箭头`，
并按 `ΔD < 0.10` 与 `ΔD > 0.30` 分桶各取若干例（图 8）；0.30 只是仓库为“大差异”
选例所用的分桶，修订稿图 8 只区分 small / large，未给数值阈值。300 dpi PNG 输出到
`runs/figures/main/png/`。轮廓平滑前后的数组同时保存在
`runs/evaluate/<run>/contours/*.npz`，供论文作图与复核。

---

## 9. 测试

```bash
python -m pytest -q          # 或 python -m pytest tests/test_orientation.py -v
```

覆盖的关键几何事实：

- 合成椭圆：PCA 主轴 = 长轴、λ1/λ2 ≈ (a/b)²、圆形判为退化；
- 尖头船体（圆艉 + 收缩尖艏）：尖端的 D 显著大于圆端（端弦角更接近 90°），艏端判定正确，镜像后结论随之翻转；
- 已知 60° 端角：`D = |tan60°|`（或 `sin60°`）；互补的 120° 给相同 D；90° 判为病态退化；
- 退化 / tie：几何阶段按固定规则回退到投影最小端并标记 `degenerate=True`，评测计错；
- 弧长重采样：相邻样本沿原折线的弧长严格等距；高斯平滑显著降低数字化锯齿；
- 评测：漏检计入分母、退化/tie 计错、匹配/mAP50/ΔD 分层/种子 SE（辅助）均与手算一致。

其中依赖 `cv2` 的用例（形态学、连通域、`findContours`）在无 OpenCV 环境下
`pytest.importorskip` 跳过；本机即属于该情况（见 §10）。

---

## 10. 本机验证状态与限制

- 本仓库开发机为 Python 3.14（Anaconda），有 numpy/scipy/scikit-learn/PyYAML/
  matplotlib/pytest，但**没有 torch、没有 OpenCV、没有 GPU、且外网不可达**，也没有
  HRSC-2016 数据。因此：`data/` 全流程已在合成 HRSC 目录上端到端跑通并测试；
  `geometry/orientation.py`、`contour.py` 的平滑/重采样、`eval/` 的评分核心均已
  单测通过；`detect/`、`geometry/segment.py` 与 `eval/run_geometry` 的 OpenCV
  路径需在论文环境（§2）中执行。
- 训练脚本调用的是**未修改的官方 YOLOv5 v7.0.0**；本仓库只做参数映射（learning
  rate/augmentation 写入生成的 `hyp.yaml`），不修改第三方代码。
- 论文的“propeller 几何统计”与本文方法无关，本仓库不实现（论文亦声明未验证）。

---

## 11. 复现性与日志

- 每个阶段运行目录写入 `config.yaml` 快照与 `run_meta.json`（git commit、argv、
  Python 版本、时间戳）；YOLOv5 训练另存 `hyp.yaml`。
- K-means 的 `random_state`、`n_init`、训练 seed 全部固定；`project.deterministic`
  关闭 cuDNN 自动调优。
- 任何失败（含 GT 异常、分割失败、轮廓过短、PCA 退化、D 病态）都写入
  `failure_report.json` 与 `failure_report.csv`（按 `stage/reason` 计数），并在日志
  中逐条出现；评测分母不受影响。
- 修订稿 Data Availability 引用 commit `2144d01c389e`（上一版仓库）。本次修订后的
  代码是一个新提交：push 之后请用 `git rev-parse HEAD` 的输出替换论文中的 commit
  号，并重新生成投稿 PDF。
- 本机沙箱曾修复过一次仓库目录的 Windows 文件权限（恢复文件移动/删除能力），
  不影响仓库内容。

## 12. 许可证与引用

- `third_party/yolov5/` 为 GPL-3.0（见其 `LICENSE`），本仓库其余代码用于论文复现。
- 数据集引用：Liu et al., *Ship Rotated Bounding Box Space for Ship Extraction from
  High-Resolution Optical Satellite Images with Complex Backgrounds*, IEEE GRSL 2016。
- 方法引用：见论文参考文献 [20]（YOLOv5）、[25]–[27]（K-means/PCA）、[33]–[35]。

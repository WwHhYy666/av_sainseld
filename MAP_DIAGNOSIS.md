# DCASE2026 Task3 Baseline: Low mAP Diagnosis

日期: 2026-04-20

实验对象:
- `experiments/formal_full_ddp2_tunedbs48_20260416_194610`
- 对应评估结果: `Mask mAP = 0.0002`, `Mask AP50 = 0.0007`, `Pearson r = 0.6436`, `Distance MAPE = 18.70%`

## 一句话结论

当前 baseline 的主问题不是 `loss_distance`、`loss_fullmap` 或 `loss_energy_mask`，而是检测分支的 `loss_classifier` 和 `loss_objectness` 明显占主导，导致大量错类和过量检测。  
换句话说，现在更像是“检测语义分支学偏了”，而不是“能量图完全画不出来”。

## 结论摘要

1. 最差的 loss 是 `loss_classifier` 和 `loss_objectness`。
2. 最优验证 loss 出现在第 `2` 个 epoch，之后不是没训够，而是很早就开始往错误方向过拟合。
3. 自定义头 `loss_energy_mask`、`loss_fullmap`、`loss_distance` 数值都不高，说明能量图形状和距离回归已经学到了一些稳定信号。
4. 预测结果存在明显的类别塌缩和过预测:
   - 预测总 annotation 数约为 GT 的 `2.70x`
   - 预测大量集中到少数几类
   - GT 中占比很高的 `Music`、`Musical instr.` 等类被严重漏检或错分
5. `Pearson r` 和 `Distance MAPE` 还可以，但 `Mask mAP` 极低，说明“匹配上的少量样本”质量还行，但全体检测结果的 precision / class correctness 很差。

## 训练 Loss 分析

Loss 组成定义见:
- `model.py`
- `train.py`

训练时返回的 loss 包括:
- Torchvision detection branch:
  - `loss_objectness`
  - `loss_rpn_box_reg`
  - `loss_classifier`
  - `loss_box_reg`
- 自定义任务分支:
  - `loss_energy_mask`
  - `loss_fullmap`
  - `loss_distance`

### 最优 epoch

从 `train.log` 提取的结果显示:
- 最优验证总 loss: `epoch 2`
- `val_total = 0.4056`

当时各项验证 loss 为:

| Loss | 数值 |
| --- | ---: |
| `loss_classifier` | `0.1351` |
| `loss_objectness` | `0.1248` |
| `loss_box_reg` | `0.0570` |
| `loss_energy_mask` | `0.0384` |
| `loss_rpn_box_reg` | `0.0353` |
| `loss_fullmap` | `0.0090` |
| `loss_distance` | `0.0060` |

其中:
- `loss_classifier + loss_objectness = 0.2599`
- 占 `val_total` 的约 `64%`

这已经很明确地说明: 主要瓶颈在 detection 语义分支。

### 早停时的状态

第 `26` 个 epoch 触发 early stopping:
- `val_total = 0.4600`

此时各项验证 loss:

| Loss | 数值 |
| --- | ---: |
| `loss_classifier` | `0.1752` |
| `loss_objectness` | `0.1391` |
| `loss_box_reg` | `0.0567` |
| `loss_energy_mask` | `0.0379` |
| `loss_rpn_box_reg` | `0.0356` |
| `loss_fullmap` | `0.0088` |
| `loss_distance` | `0.0067` |

观察:
- `loss_classifier` 从 `0.1351` 上升到 `0.1752`
- `loss_objectness` 从 `0.1248` 上升到 `0.1391`
- 自定义头基本没有明显恶化:
  - `loss_energy_mask`: `0.0384 -> 0.0379`
  - `loss_fullmap`: `0.0090 -> 0.0088`
  - `loss_distance`: `0.0060 -> 0.0067`

这说明:
- 训练后期变差，主要是 detection 分支继续过拟合或继续学偏
- 不是 energy / distance 分支拖垮了整体

### 验证集平均量级

对全部验证 epoch 汇总后，平均量级大致如下:

| Loss | 验证均值 |
| --- | ---: |
| `loss_classifier` | `0.1640` |
| `loss_objectness` | `0.1364` |
| `loss_box_reg` | `0.0568` |
| `loss_energy_mask` | `0.0373` |
| `loss_rpn_box_reg` | `0.0352` |
| `loss_fullmap` | `0.0087` |
| `loss_distance` | `0.0066` |

排序非常稳定:
1. `loss_classifier`
2. `loss_objectness`
3. `loss_box_reg`
4. `loss_energy_mask`
5. `loss_rpn_box_reg`
6. `loss_fullmap`
7. `loss_distance`

## 预测结果分析

### 总体过预测

对 `inference_outputs/` 与 `labels_dev/dev-test-*` 的类别统计结果:

- 预测总 annotation 数: `414,591`
- GT 总 annotation 数: `153,660`
- 预测 / GT 比例: `2.70x`

这意味着:
- 当前模型不是“太保守”
- 而是“输出太多，假阳性偏高”

### 类别分布严重偏移

类别名定义见 `evaluate.py`:

| 类别 id | 类别名 |
| --- | --- |
| 0 | Female speech |
| 1 | Male speech |
| 2 | Clapping |
| 3 | Telephone |
| 4 | Laughter |
| 5 | Domestic sounds |
| 6 | Walk/footsteps |
| 7 | Door open/close |
| 8 | Music |
| 9 | Musical instr. |
| 10 | Water tap/shower |
| 11 | Bell |
| 12 | Knock |

全量计数结果:

| 类别 id | 预测数 | GT 数 | 比例 |
| --- | ---: | ---: | ---: |
| 0 | 139,576 | 27,070 | `5.16x` |
| 1 | 169,217 | 38,297 | `4.42x` |
| 2 | 0 | 693 | `0.00x` |
| 3 | 137 | 865 | `0.16x` |
| 4 | 15 | 3,852 | `0.00x` |
| 5 | 65,974 | 16,159 | `4.08x` |
| 6 | 27,395 | 4,315 | `6.35x` |
| 7 | 34 | 501 | `0.07x` |
| 8 | 3,096 | 31,921 | `0.10x` |
| 9 | 7,509 | 25,382 | `0.30x` |
| 10 | 1,638 | 3,485 | `0.47x` |
| 11 | 0 | 1,026 | `0.00x` |
| 12 | 0 | 94 | `0.00x` |

关键现象:
- 预测几乎塌缩到 `0 / 1 / 5 / 6`
- `Music (8)` 和 `Musical instr. (9)` 明显被严重低估
- `Clapping / Laughter / Door open/close / Bell / Knock` 基本不出

这说明模型不是“定位到了但 mask 不好”，而是更早一层的“语义分类已经错了”。

### 具体序列样例

以下是几个实际序列中，预测类别分布与 GT 的对比:

#### `fold4_room10_mix001`

- Pred: `849`
- GT: `1785`

分布:
- Pred:
  - `1: 556`
  - `0: 167`
  - `5: 63`
  - `9: 63`
- GT:
  - `8: 1218`
  - `1: 533`
  - `2: 14`
  - `4: 20`

含义:
- GT 里大量是 `Music (8)`
- 预测却主要落在 `Male speech (1)` 和 `Female speech (0)`

#### `fold4_room10_mix002`

- Pred: `2476`
- GT: `2003`

分布:
- Pred:
  - `1: 1144`
  - `6: 749`
  - `0: 307`
  - `9: 276`
- GT:
  - `8: 1335`
  - `1: 606`
  - `4: 62`

含义:
- GT 主类仍然是 `Music (8)`
- 预测主要被打到了 `Male speech (1)` 和 `Walk/footsteps (6)`

#### `fold4_room10_mix004`

- Pred: `1900`
- GT: `751`

分布:
- Pred:
  - `1: 1303`
  - `6: 448`
  - `9: 106`
- GT:
  - `1: 405`
  - `8: 230`
  - `7: 61`
  - `6: 35`

含义:
- 同样存在明显过预测
- 而且主类分布仍然偏向少数几个预测类

## 为什么 Pearson 和 Distance 还可以，但 mAP 极低

评估逻辑见 `evaluate.py`。

### Pearson / Distance 的计算方式

`Pearson r` 和 `Distance MAPE` 只在 Hungarian 匹配成功的样本上计算:
- 也就是只看“已经有一个相对合理的 GT-Pred 配对”的那些对象

这意味着:
- 只要有一小部分预测对上了
- 这些指标就可能看起来不差

### Mask mAP 的计算方式

`Mask mAP` 用 COCO 风格评估，纳入全部 GT 和全部预测:
- 漏检会掉分
- 错类会掉分
- 假阳性会掉分
- mask IoU 不够也会掉分

在当前状态下:
- 假阳性很多
- 类别分布明显错位
- 因此 mAP 会非常低

这正好解释了现在这组结果:
- `Pearson r = 0.6436`
- `Distance MAPE = 18.70%`
- `Mask mAP = 0.0002`

也就是说:
- “匹配上的少量样本”不算太差
- 但“全体预测集合”质量很差

## 机制层面的结构问题

### 1. Detection 训练目标和最终评估目标存在脱节

GT target 的构造在 `model.py` 中:
- 从稀疏 triplets 直接生成点集 mask
- 再取 `min/max` 得到外接框

对应代码逻辑:
- `energy_mask[ys, xs] = True`
- `boxes.append([x0, y0, x1, y1])`

这意味着:
- detection branch 学的是“由稀疏能量点外接出来的框”
- 这类框并不像标准视觉检测框那样稳定

但最终评估:
- 主要看的是 energy-field segmentation mask 的 IoU / AP

于是会出现一个结构性矛盾:
- 训练时 detector 学得不好，后面的 energy head 即使不差，最终导出的 mask 仍会受前面框和类别错误的影响

### 2. 训练时 energy head 用 GT box，推理时用预测 box

训练:
- `energy_flat, dist_flat = self._roi_energy(..., gt_boxes_t, ...)`

推理:
- `e_flat, d_flat = self._roi_energy(..., all_boxes, ...)`

这意味着:
- 训练时 energy mask head 看到的是 GT 框
- 推理时它必须依赖 detector 自己的框

因此只要 detector 的 `class / objectness / box` 出问题:
- energy head 的效果就无法稳定落地到最终输出

### 3. Tracker 会进一步放大假阳性

跟踪器定义在 `model.py` 的 `InstanceTracker` 中:
- `max_age = 5`
- coasting track 会在几帧内继续保留

这会放大两个现象:
- 几乎每帧都有 active objects
- 错误检测会被追踪成更长的错误轨迹

### 4. 后处理没有真正把 energy map 稀疏下来

抽样统计前 20 个预测文件:
- annotation 数: `87,862`
- 每个 annotation 的 triplet 数:
  - 均值 `20`
  - 中位数 `20`
  - 最小值 `20`
  - 最大值 `20`

这说明在当前导出设置:
- `energy_top_k = 20`
- `energy_export_thr = 0.1`

几乎所有实例都会导出满 `20` 个点，说明所谓“sparsify”并没有明显起到收缩 mask 的作用。  
结果就是导出的预测 energy blob 往往偏厚，对 mask AP 不利。

### 5. 检测器学习率相对保守，自定义头学习率更高

在 `train.py` 里:
- `rpn`, `box_head`, `fpn` 用的是 `0.05 * LR`
- `box_pred`, `custom` 用的是 `LR`

这会带来一种很符合当前现象的情况:
- 自定义头较快学到 energy / distance / fullmap
- detection branch 对新任务的适配速度更慢，甚至学偏

## 支撑证据: 导出结果的额外统计

### 导出分数分布

抽样前 20 个预测文件:
- score 均值: `0.5013`
- score 中位数: `0.4714`
- score 最小值: `0.2067`
- score 最大值: `0.9888`

即使 inference 过滤阈值设为 `0.35`，导出结果中仍有一部分低分对象，原因是:
- 先过滤，再做 tracking
- coasting 过程中分数还会继续衰减

抽样统计:
- score `< 0.35` 的导出 annotation 占约 `17.35%`

这对 AP 排序是不利的。

### 粗略位置误差并不是完全失控

对前 5 个序列做了一个粗检查:
- 只在“同帧 + 同类”条件下
- 用每个实例最强 peak 点去匹配 GT 最强 peak 点

得到的像素距离:
- 均值约 `7.08 px`
- 中位数约 `4.29 px`
- 90 分位约 `11.65 px`

这说明:
- 并不是完全“定位乱飞”
- 真正的大问题还是类别和检测密度

## 最终判断

### 主因

当前 `mAP` 极低的主因是:
- `loss_classifier` 和 `loss_objectness` 主导验证误差
- 预测类别分布严重塌缩
- 假阳性显著过多

因此:
- 第一优先级不是继续盯 `loss_distance`
- 也不是优先怀疑 `loss_fullmap`
- 而是先解决 detection branch 的分类与前景性问题

### 次因

次要但会放大问题的因素:
- detection 框来自稀疏 triplets 的外接框，训练目标天然不稳定
- energy head 训练看 GT box，推理看预测 box，存在 train-test gap
- tracker 的 coasting 会放大错误轨迹
- 导出阶段 `top_k=20` 让 prediction mask 偏厚

## 建议的下一步

建议优先按下面顺序推进:

1. 先把验证指标从 `val_total` 扩展到真实 `Mask mAP`
   - 每个 epoch 或每隔若干 epoch 跑一次 dev-test inference + evaluate
   - checkpoint 不再只按 `val_total` 保存，而要同时看 `mAP`

2. 做一组纯后处理 ablation
   - 提高 `score_thr`
   - 提高 `min_hits`
   - 关闭或减弱 coasting
   - 降低 `energy_top_k`
   - 看 mAP 能否立刻显著回升

3. 单独修 detection branch
   - 重新审视类别不平衡
   - 检查是否需要 class reweight / focal-like 改造
   - 检查 box target 是否应从稀疏点框换成更稳定的监督形式

4. 再考虑 energy 导出形式
   - 后续 seed=20260428 ablation 显示 `energy_top_k=20` 过稀疏而不是过厚
   - 默认导出已调整为 `energy_top_k=100`
   - 更彻底的方向是导出 dense/RLE mask，减少 top-K 截断对 IoU 的上限损失

## 2026-05-06 补充结论

在 3 个 train samples 上做 oracle / ablation 后，结论更新为:

- GT-copy full oracle: `mAP=1.0000`
- GT-copy top20 oracle: `mAP=0.0369`
- GT-copy top100 oracle: `mAP=0.0752`
- GT proposal + GT class + model top20: `mAP=0.0344`
- GT proposal + GT class + model top100: `mAP=0.0930`
- end-to-end top100: `mAP=0.0023`，比默认 top20 的 `0.0005` 明显更好

因此当前第一优先级调整为:

1. 默认推理 / dev-test 导出使用 `energy_top_k=100`。
2. 训练 RoI energy head 增加 soft-IoU mask loss，降低 MSE 与 mAP 之间的不一致。
3. 在此基础上继续修 detection proposal、fg/bg calibration 和类别混淆。

## 当前最重要的回答

如果问题是“哪个 loss 比较差”，答案是:

- 第一差: `loss_classifier`
- 第二差: `loss_objectness`

如果问题是“为什么 mAP 这么低”，答案是:

- 主要因为检测分支在语义分类和前景判断上学偏了，造成大量错类和过预测
- 而不是因为 energy map 或 distance 分支完全失败

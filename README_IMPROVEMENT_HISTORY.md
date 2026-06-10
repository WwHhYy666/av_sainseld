# DCASE2026 Task3 Baseline: Improvement History and Analysis

更新时间: 2026-04-22

本文档记录了 `DCASE2026_Task3_SAISELD_baseline` 从原始复现 baseline 到当前改进版的完整迭代过程，重点回答三个问题:

1. 最初的问题到底是什么
2. 每一轮改动解决了什么, 又引入了什么新问题
3. 目前代码已经走到哪一步, 下一步最值得继续做什么

---

## 1. 当前结论

一句话总结:

- 最初的 baseline 主要坏在 **ROI 检测语义分支**, 尤其是 `loss_classifier` 和 `loss_objectness`
- 后续改动里, 真正第一次把语义坍缩往回掰开的, 是 **GT-box auxiliary classification loss**
- 现在的主瓶颈已经不再是“完全不会分类”, 而是 **导出阶段如何在保住 `Music` / `Domestic sounds` 的前提下继续压过检**

当前最有价值的版本不是“某一个绝对最优实验”, 而是三种取向不同的候选:

1. **几何质量优先**  
   `subset8_eval_p040_thr045_cap2_tgate_m035_p050_max2`
   - `Pearson r = 0.6246`
   - `Distance MAPE = 12.61%`
   - 但 `Music` 基本被压没了

2. **语义保留优先**  
   `subset8_eval_classaware_a_m025_p040_capclass`
   - `Mask mAP = 0.0001`
   - `Music = 1363`
   - `pred/gt = 1.67`
   - 但 `Pearson / MAPE` 比 hard gate 稍差

3. **无 gate 的语义恢复上限参考**  
   `subset8_eval_p040_thr045_cap2`
   - `Music = 17970`
   - 但 `num_dt_anns = 101347`, 密度严重爆炸

因此, 当前代码状态可以概括为:

- **ROI 语义学习问题已经部分解决**
- **导出与排序问题还没有彻底解决**

---

## 2. 评估口径说明

本项目里出现了三种评估口径, 不能混在一起直接比较:

### 2.1 全量 dev-test 评估

代表实验:

- `experiments/formal_full_ddp2_tunedbs48_20260416_194610`

特点:

- 覆盖完整 dev-test split
- 用于诊断原始 baseline 的真实问题
- 指标最接近“正式结果”

### 2.2 固定 8 序列子集评估

代表实验:

- `v1_probe_short_20260420_v1probe`
- `v2_probe_short_20260421_v2probe`
- `v2_roi_cmaf_tuned_probe_20260421_v2tune1`
- `v2_roi_cmaf_gtaux_probe_20260421_v2aux1/subset8_eval_*`

特点:

- 固定 8 条序列
- 用于快速比较改动方向
- 是后续大部分对比的主口径

本口径下 GT 总数固定为:

- `num_gt_anns = 16345`

### 2.3 quick eval

代表实验:

- `v2_roi_cmaf_gtaux_probe_20260421_v2aux1/quick_eval_all8.json`

特点:

- 仍然是 8 条序列
- 但每条只看前 `128` 帧
- 不跑完整 tracker/export 评估流程
- 主要用来看“语义分布有没有开始恢复”

因此:

- `formal_full` 和后面大部分 `subset8` probe 不能直接横向看绝对数值
- `quick eval` 只能看方向, 不能当最终成绩

---

## 3. 冻结版本

为了避免后续改动污染阶段性结果, 当前有两个冻结快照:

### 3.1 `baseline_0420`

路径:

- `../baseline_0420`

含义:

- 早期 baseline 改造快照
- 保留了初始诊断和基础训练/推理改造前后的状态

### 3.2 `baseline_0421`

路径:

- `../baseline_0421`

含义:

- 在 `GT-box auxiliary classification loss` 已经接入并表现出“语义恢复信号”之后冻结
- 后续的 track gate / class-aware gate 都是在原工作目录继续推进, 没有修改这份快照

---

## 4. 起点: 原始 baseline 的问题

### 4.1 代表实验

- `experiments/formal_full_ddp2_tunedbs48_20260416_194610`
- 详细诊断文档: [MAP_DIAGNOSIS.md](./MAP_DIAGNOSIS.md)

### 4.2 原始结果

- `Mask mAP = 0.0002`
- `Mask AP50 = 0.0007`
- `Pearson r = 0.6436`
- `Distance MAPE = 18.70%`

### 4.3 诊断结论

最重要的结论不是“能量图完全没学会”, 而是:

- `loss_classifier` 和 `loss_objectness` 明显占主导
- 预测总数约为 GT 的 `2.70x`
- 类别分布大量塌到:
  - `Female speech`
  - `Male speech`
  - `Domestic sounds`
  - `Walk/footsteps`
- GT 中占比很高的 `Music` / `Musical instr.` 被严重漏检或错分

也就是说, 起点的主问题是:

- **语义分类错**
- **objectness 太松**
- **假阳性太多**

而不是:

- `loss_distance` 太差
- `loss_fullmap` 太差
- `energy_mask` 完全画不出来

---

## 5. 改进时间线总览

| 阶段 | 主要改动 | 代表实验 | 主要结果 | 结论 |
| --- | --- | --- | --- | --- |
| A | 增加每 epoch dev-test mAP, 按 mAP 选 checkpoint | 训练主线改造 | 训练流程更可比 | 先把诊断和选择标准改对 |
| B | `V1` 双流 FPN 融合 | `v1_probe_short_20260420_v1probe` | 过检收住, 但类塌缩更明显 | FPN 级融合不够解决语义 |
| C | `V1` 小修: visual-only / hybrid / bias init | `v1fix1`, `v1fix2` | 可调密度, 但救不回 `Music` | FPN 级别继续调收益有限 |
| D | prior-aware ROI 分类修正 | `v1fix3`, `v1fix4` | 分数整体被压塌 | 单纯 loss reweight 不对路 |
| E | `V2` ROI-level CMAF | `v2_probe_short_20260421_v2probe` | 默认全空, rescue 后只剩 speech | ROI 融合方向对, 但分数校准差 |
| F | ROI score calibration | `v2tune1`, `cal_p040` | 从“全空/爆炸”拉回中间 | 只修了分数分布, 没修语义 |
| G | GT-box auxiliary classification loss | `v2aux1 quick_eval_all8` | 第一次稳定出现 `Music` | 首次真正修复一部分语义坍缩 |
| H | track-level export gate | `subset8_eval_p040_thr045_cap2_tgate_*` | 密度下降, 几何变好, 但会压没 `Music` | gate 有用, 但太硬会伤语义 |
| I | class-aware gate | `subset8_eval_classaware_a_m025_p040_capclass` | 保住 `Music`, mAP 回到 `0.0001` | 当前最均衡版本, 但仍未最终收敛 |

---

## 6. 详细迭代记录

### 6.1 阶段 A: 先把评估闭环打通

### 改动

- 在 `train.py` 里加入每个 epoch 结束后自动跑 dev-test 推理与评估
- checkpoint 不再只按 `val_total` 选, 而是按 dev-test `Mask mAP` 选
- 训练和评估配置被统一写入 `model_config.json`

### 目的

原始 baseline 的 scheduler 看的是 `val_total`, 但我们关心的是 `Mask mAP`。  
如果训练中不顺手跑 dev-test mAP, 后续很多判断会失真。

### 结果

- 训练流程变得可比较
- 之后所有结构改动都能在同一口径下验证

### 结论

这是必要但不直接提分的改动。  
它没有直接修好模型, 但它让后面的每一次试验都可被可信地比较。

---

### 6.2 阶段 B: `V1` 双流 FPN 融合

### 设计动机

原始 baseline 把 `RGB + acoustic map` 直接做 12 通道早融合。  
这会破坏 RGB 检测 backbone 的预训练语义先验。

因此 `V1` 的思路是:

- 视觉 backbone 继续走 RGB 预训练
- acoustic map 单独走一条轻量分支
- 在 FPN 层做跨模态融合

复用来源:

- `AV-SELD` 中的模态分开编码思想
- `fusion_blocks.py` 中 CMAF 和相关融合模块

### 代表实验

- `experiments/v1_probe_short_20260420_v1probe`

### 结果

- `Mask mAP = 0.0001`
- `AP50 = 0.0010`
- `Pearson r = 0.3975`
- `Distance MAPE = 16.00%`
- `num_dt_anns = 16557`
- `pred/gt ≈ 1.01`

和最开始相比, 最重要的变化是:

- 过量检测明显被收住了
- 但类别进一步塌缩

当时的典型现象:

- 主要只剩 `Female speech` 和 `Domestic sounds`
- `Music` 基本消失

### 结论

`V1` 说明 FPN 级双流融合 **确实能调密度**, 但 **不够修复 ROI 级语义判别**。

---

### 6.3 阶段 C: `V1` 小修, 尝试先救坍缩

### 尝试 1: visual-only detection

代表实验:

- `experiments/v1_probe_collapsefix_20260420_v1fix1`

结果:

- `Mask mAP = 0.0000`
- `AP50 = 0.0000`
- `Pearson r = 0.2042`
- `Distance MAPE = 27.96%`
- `num_dt_anns = 5019`
- `pred/gt ≈ 0.31`

结论:

- 过度修正
- 检测变得太保守
- 基本把模型推成了“female-only”

### 尝试 2: hybrid detection + 分类 bias 初始化

代表实验:

- `experiments/v1_probe_hybridfix_20260420_v1fix2`

结果:

- `Mask mAP = 0.0000`
- `AP50 = 0.0000`
- `Pearson r = 0.4696`
- `Distance MAPE = 9.71%`
- `num_dt_anns = 10166`
- `pred/gt ≈ 0.62`

结论:

- 几何质量好了
- 密度也比原始 baseline 健康
- 但类别仍主要塌在 `Female speech + Domestic sounds`

### 这一阶段的总判断

`V1` 路线告诉我们:

- **FPN 级改动可以影响“报多少”**
- **但很难真正修复“报成什么类”**

因此下一步必须往 ROI 分类路径动。

---

### 6.4 阶段 D: prior-aware ROI 分类修正

### 设计

尝试把 ROI 分类头做成 prior-aware:

- class bias 初始化
- class-balanced / logit-adjusted 风格的修正

### 代表实验

- `experiments/v1_probe_roifix_20260420_v1fix3`
- `experiments/v1_probe_roifix_soft_20260420_v1fix4`

### 结果

这条路的核心问题不是“数值不够好”, 而是:

- ROI 分类分数整体被压塌
- 默认阈值下几乎没有实例通过

在 `v1fix3` 中, 两条代表序列导出结果直接是:

- `fold4_room10_mix002_inference.json = 0`
- `fold4_room10_mix006_inference.json = 0`

### 结论

这个阶段证明:

- **单纯靠 reweight / prior 调整 loss, 不会自动带来更好的语义**
- 反而很容易把分数校准直接压坏

因此下一步不能继续只拧 loss 权重, 要真正提升实例级音视融合。

---

### 6.5 阶段 E: `V2` ROI-level CMAF

### 设计

把 `V1` 的 FPN 融合升级成实例级融合:

- visual ROI 和 audio ROI 分别池化
- 在 ROI 级使用 CMAF
- 分类头直接吃融合后的 ROI 特征

### 代表实验

- `experiments/v2_probe_short_20260421_v2probe`

### 默认阈值结果

- `num_dt_anns = 0`
- `Mask mAP = N/A`

说明:

- 不是完全没有 raw detection
- 而是最终导出阶段一个实例都没留下来

### rescue 结果

使用:

- `score_thr = 0.05`
- `min_hits = 1`

结果:

- `Mask mAP = 0.0001`
- `AP50 = 0.0004`
- `Pearson r = 0.7472`
- `Distance MAPE = 7.57%`
- `num_dt_anns = 7765`

但类别分布只有:

- `Female speech`
- `Male speech`

### 结论

`ROI-CMAF` 方向没有被否定, 但它刚接入时的首要问题是:

- **分数校准完全不对**

也就是说:

- 语义可能有东西
- 但默认阈值和 tracker 会把它全部杀掉

---

### 6.6 阶段 F: ROI score calibration

### 改动

在推理阶段加入显式分数校准参数:

- `roi_infer_score_temperature`
- `roi_infer_fg_bias`
- `roi_infer_score_power`

### 代表实验

- `experiments/v2_roi_cmaf_tuned_probe_20260421_v2tune1`

### 默认阈值结果

- 仍然 `num_dt_anns = 0`

### rescue 结果

- `Mask mAP = 0.0001`
- `AP50 = 0.0003`
- `Pearson r = 0.6568`
- `Distance MAPE = 14.21%`
- `num_dt_anns = 43281`

现象:

- 从“默认全空”变成“低阈值下爆炸”
- 而且类别仍只剩 `Female / Male speech`

### `score_power=0.4` 校准结果

代表文件:

- `experiments/v2_roi_cmaf_tuned_probe_20260421_v2tune1/eval_summary_bs8_cal_p040_gpu5_bs4.txt`

结果:

- `Mask mAP = 0.0001`
- `AP50 = 0.0003`
- `Pearson r = 0.7138`
- `Distance MAPE = 10.01%`
- `num_dt_anns = 24070`

### 结论

这一步是有价值的, 因为它第一次把问题明确拆成两部分:

1. **分数分布问题**
2. **语义分类问题**

但它也明确说明:

- **只调 score calibration, 不足以修复类坍缩**

---

### 6.7 阶段 G: GT-box auxiliary classification loss

### 设计

为了解决“proposal 有了, 但 ROI 分类学偏了”的问题, 加入 GT-box 辅助分类损失:

- 对 GT box 再走一次 ROI 分类路径
- 额外计算 `loss_cls_gt_aux`
- 让分类头在真实实例框上直接学类别

### 代表实验

- `experiments/v2_roi_cmaf_gtaux_probe_20260421_v2aux1`

### 训练信号

`train.log` 中:

- `train loss_cls_gt_aux: 1.2081 -> 0.8778`
- `val loss_cls_gt_aux = 1.4377`

这是第一次出现明确的“辅助语义监督在收敛”的信号。

### quick eval 结果

文件:

- `experiments/v2_roi_cmaf_gtaux_probe_20260421_v2aux1/quick_eval_all8.json`

结果:

- `total_raw = 102400`
- `total_kept = 7199`
- 类别分布:
  - `0: 1264`
  - `1: 2795`
  - `5: 2494`
  - `8: 646`

这是整个迭代过程中第一次稳定看到:

- `Music`
- `Domestic sounds`

不再只是 `Female/Male speech`

### 结论

这是目前为止最关键的一步。  
它没有立即把 `mAP` 拉高, 但它第一次真正修复了“语义彻底坍缩”的问题。

这也是为什么在这个节点冻结了:

- `../baseline_0421`

---

### 6.8 阶段 H: track-level export gate

### 设计

在导出阶段加入 track 级门槛:

- `track_mean_score_thr`
- `track_peak_score_thr`
- `max_total_dets_per_frame`

目的:

- 压过检
- 改善导出质量
- 在不动训练的前提下先收住 `pred/gt`

### 8 序列无 gate 参考

实验:

- `subset8_eval_p040_thr045_cap2`

结果:

- `Mask mAP = 0.0001`
- `AP50 = 0.0003`
- `Pearson r = 0.5600`
- `Distance MAPE = 23.94%`
- `num_dt_anns = 101347`
- 类别:
  - `0: 27150`
  - `1: 27571`
  - `5: 28656`
  - `8: 17970`

语义恢复了, 但密度完全失控。

### hard gate

实验:

- `subset8_eval_p040_thr045_cap2_tgate_m035_p050_max2`

结果:

- `Mask mAP = 0.0000`
- `AP50 = 0.0002`
- `Pearson r = 0.6246`
- `Distance MAPE = 12.61%`
- `num_dt_anns = 21852`
- 类别:
  - `0: 1401`
  - `1: 15527`
  - `5: 4867`
  - `8: 57`

结论:

- 几何确实变好
- 但 `Music` 被严重压没

### soft gate

实验:

- `subset8_eval_p040_thr045_cap2_tgate_m025_p040_max3`

结果:

- `Mask mAP = 0.0000`
- `AP50 = 0.0002`
- `Pearson r = 0.6131`
- `Distance MAPE = 12.05%`
- `num_dt_anns = 32778`
- `pred/gt ≈ 2.01`
- 类别:
  - `0: 4822`
  - `1: 19045`
  - `5: 8569`
  - `8: 342`

结论:

- 比 hard gate 更能保留 `Music`
- 但 mAP 还是没有真正起来

### 这一阶段的总判断

track gate 是有价值的, 因为它把问题从“完全爆炸”收回到“可平衡的区间”。  
但它也暴露出新的 trade-off:

- gate 太硬 -> 几何更好, 但语义被压坏
- gate 太软 -> 语义保留, 但密度太高

---

### 6.9 阶段 I: class-aware gate

### 设计

在 track gate 上继续细化成“按类别不同处理”:

- `track_mean_score_thr_by_class`
- `track_peak_score_thr_by_class`
- `max_total_dets_per_frame_by_class`

目的:

- `Music` 留更宽松的出口
- `Male/Female speech` 保持更严格的约束

### 代表 sweep

文件:

- `experiments/v2_roi_cmaf_gtaux_probe_20260421_v2aux1/two_seq_trackgate_classaware_sweep.json`

从两条代表序列上选出的更均衡配置:

- `Music mean = 0.18`
- `Music peak = 0.30`
- `Music cap = 2`
- `Female/Male mean = 0.30`
- `Female/Male peak = 0.45`
- `Female/Male cap = 1`

### 完整 8 序列结果

实验:

- `subset8_eval_classaware_a_m025_p040_capclass`

结果:

- `Mask mAP = 0.0001`
- `AP50 = 0.0002`
- `Pearson r = 0.5941`
- `Distance MAPE = 13.83%`
- `num_dt_anns = 27353`
- `pred/gt ≈ 1.67`
- 类别:
  - `0: 6443`
  - `1: 10846`
  - `5: 8701`
  - `8: 1363`

### 结论

这是目前最值得保留的导出策略尝试之一, 因为它同时做到:

- 比无 gate 的 `101347` 少很多
- 比 hard gate 的 `Music = 57` 保留得明显更好
- `Mask mAP` 回到了 `0.0001`

但它还不是终点, 因为:

- `Pearson / MAPE` 比 hard gate 稍差
- `pred/gt` 仍然偏高

因此目前的判断是:

- **class-aware gate 是对的方向**
- **但还需要“保底类名额 + 全局再裁剪”的进一步平衡**

---

## 7. 为什么 `Mask mAP` 还是很难起来

这是整个迭代里最容易误判的地方。

### 7.1 `Mask mAP` 看的是全体预测

`Pearson r` 和 `Distance MAPE` 只在 Hungarian 成功匹配的 pair 上计算。  
`Mask mAP` 用的是所有预测实例, 并按 COCO `segm` AP 计算。

这意味着:

- 只要假阳性多
- 或类别错
- 或 score 排名不对

`Mask mAP` 就会很低。

### 7.2 `GT-aux` 修的是语义, 不是密度

`GT-box auxiliary classification loss` 之后:

- `Music` 开始出现
- `Domestic sounds` 开始恢复

但导出密度仍然偏高, 所以 mAP 仍然被大量 FP 拖住。

### 7.3 gate 修的是密度, 不是训练语义

track gate / class-aware gate 能:

- 压总量
- 调类别保留

但它们本质上还是 inference/export 阶段的再排序和再裁剪。  
它们没有改变训练阶段学到的表示本身。

---

## 8. 当前代码状态

到本文档更新时间为止, 当前工作目录中已经稳定存在的关键改动包括:

### 8.1 训练与评估

- `train.py`
  - 每 epoch 自动跑 dev-test
  - checkpoint 按 `Mask mAP` 选
  - 支持 score calibration / track gate / class-aware gate 的环境变量传入

### 8.2 模型结构

- `fusion_blocks.py`
  - AV-SELD 风格可复用融合模块
  - acoustic feature pyramid
  - CMAF 相关组件

- `model.py`
  - `V1` 双流 FPN 融合
  - `V2` ROI-level CMAF
  - GT-box auxiliary classification loss

### 8.3 推理与导出

- `run_inference.py`
  - ROI score calibration
  - track-level export gate
  - class-aware gate
  - inference summary 与 JSON 导出统一使用同一套 gating 逻辑

---

## 9. 当前最可信的认知

把整个过程浓缩后, 当前最可信的结论是:

1. **原始 baseline 的主病灶是检测语义分支, 不是距离/全图能量分支**
2. **FPN 级融合只能调密度, 很难真正修好 ROI 语义**
3. **ROI-level CMAF 是必要方向, 但必须配合分数校准**
4. **真正第一次修复语义坍缩的是 GT-box auxiliary classification loss**
5. **当前最大的剩余问题已经从“不会分类”转成“怎么在保语义的同时再压导出总量”**

---

## 10. 下一步建议

如果继续沿当前主线推, 我建议优先级如下:

### 10.1 第一优先级: 保底类配额 + 全局再裁剪

目标:

- 先保证 `Music` / `Domestic sounds` 不会被 speech 完全挤掉
- 再控制每帧总导出量

这会比当前单纯 `class cap` 更稳。

### 10.2 第二优先级: 做更系统的 per-class score calibration

当前 calibration 还是全局的。  
如果不同类别的 score 分布本来就不一样, 全局 `score_power` 很难同时兼顾:

- speech
- domestic
- music

### 10.3 第三优先级: 在 class-aware gate 基础上回跑更长训练

当前很多 probe 都是 2-epoch short experiment。  
GT-aux 已经显示出了语义恢复趋势, 后面更值得看的是:

- 更长训练下, 语义恢复是否更稳定
- 是否能减少当前对导出 gate 的依赖

---

## 11. 建议保留的关键实验

为了后续继续追踪, 建议至少保留并重点参考以下目录:

- 原始诊断基线:
  - `experiments/formal_full_ddp2_tunedbs48_20260416_194610`
- 第一版 `V1`:
  - `experiments/v1_probe_short_20260420_v1probe`
- 第一版 `V2`:
  - `experiments/v2_probe_short_20260421_v2probe`
- 分数校准代表:
  - `experiments/v2_roi_cmaf_tuned_probe_20260421_v2tune1`
- GT-aux 主实验:
  - `experiments/v2_roi_cmaf_gtaux_probe_20260421_v2aux1`
- 冻结快照:
  - `../baseline_0420`
  - `../baseline_0421`

---

## 12. 推荐阅读顺序

如果后面重新接手这个项目, 推荐阅读顺序如下:

1. `README.md`
2. `MAP_DIAGNOSIS.md`
3. 本文档
4. `model.py`
5. `run_inference.py`
6. `train.py`

这样会先理解:

- baseline 本来在干什么
- 最初到底坏在哪
- 后面为什么会沿着当前路线演化

# Phase 1 Metric Push

## Phase 1 Audit

Command:

```bash
./run_phase1_metric_audit_20260602.sh
```

Outputs:

- `experiments/phase1_metric_audit_20260602/summary.tsv`
- `experiments/phase1_metric_audit_20260602/report.md`

Decision:

- Treat only rows tagged `fair` as fair dev-test evidence.
- Treat `final-style` rows as submission-route evidence only.
- Current fair full-set winner in this audit is `baseline0420_hull_full`, not the newer old-hull directories.
- The 5-file sweepbest rows are retained as diagnostics only; their tiny file count means they are not full-set evidence.

Summary head:

```tsv
protocol	name	status	macro_mAP	macro_AP50	macro_AP75	micro_mAP	micro_AP50	micro_AP75	macro_pearson_r	micro_pearson_r	num_files	num_annotations	json_mb	non_inference_json_files	schema_errors	oversize_files	constant_scores	pred_dir
fair	baseline0420_hull_full	ok	0.02218261086715453	0.024892893706055474	0.001085528000294289	0.0268246471726646	0.03314132243394852	0.0013938404154032469	0.5199967658706718	0.5371123307557923	78	287692	798.221396	0	0	0	False	/home/yishuoyang/AV-SELD/DCASE2026_Task3_SAISELD_baseline/experiments/postprocess_hull_full_20260522_220318_baseline0420_gpu0_b1_gpuac/preds_test_hull
fair	v5b_hull_full	ok	0.01985864125248499	0.021637723753056805	0.0013028523958796127	0.02464746154146269	0.028171533718705177	0.0009212204604409635	0.38336904478949874	0.6335766891500904	78	99514	277.322603	0	0	0	False	/home/yishuoyang/AV-SELD/DCASE2026_Task3_SAISELD_baseline/experiments/postprocess_hull_full_20260522_183903/v5b/preds_test_hull
fair	v7h_hull_full	ok	0.019979413492282303	0.021872544133988082	0.0017977129477499561	0.025868328016561765	0.030481034889817238	0.0017813771264627576	0.39082463704583903	0.6076217664329057	78	104953	292.931813	0	0	0	False	/home/yishuoyang/AV-SELD/DCASE2026_Task3_SAISELD_baseline/experiments/v7h_full_test_hull_b1_20260522_191101/preds_test_hull
fair	v7m_hull_full	ok	0.019986924162808326	0.022037729100702563	0.0015891800655729392	0.02586283868489166	0.03077869676053524	0.0015006705652922392	0.4035124059806315	0.6052229502870985	78	104992	293.20645	0	0	0	False	/home/yishuoyang/AV-SELD/DCASE2026_Task3_SAISELD_baseline/experiments/postprocess_hull_full_20260529_015259_v7m_continue20_best_roi_rel020_gpu0_b1/preds_test_hull
fair	baseline0420_sweepbest_loose_noclass8	ok	4.57593695399636e-06	8.554510107690779e-07	0.0	4.8806820132085704e-06	1.6111615650515887e-06	0.0	-0.07704314681692088	-0.07704314681692088	5	32477	83.145757	0	0	0	False	/home/yishuoyang/AV-SELD/DCASE2026_Task3_SAISELD_baseline/experiments/postprocess_gatecap_sweep_20260525_1208/baseline0420/hull_k100_rel0p15_pad0_loose_noclass8/preds
fair	v5b_sweepbest_open_tight6	ok	0.0	0.0	0.0	0.0	0.0	0.0	-0.1723687978618974	-0.1723687978618974	5	29347	77.529778	0	0	0	False	/home/yishuoyang/AV-SELD/DCASE2026_Task3_SAISELD_baseline/experiments/postprocess_gatecap_sweep_20260525_1208/v5b/hull_k100_rel0p15_pad0_open_tight6/preds
fair	v7h_sweepbest_open_tight6	ok	0.0	0.0	0.0	0.0	0.0	0.0	-0.19370160687948956	-0.19370160687948956	5	28629	79.044736	0	0	0	False	/home/yishuoyang/AV-SELD/DCASE2026_Task3_SAISELD_baseline/experiments/postprocess_gatecap_sweep_20260525_1208/v7h/hull_k100_rel0p20_pad1_open_tight6/preds
final-style	v10_epoch2_full_nogate	empty_pred_dir									0	0	0.0	0	0	0	False	/home/yishuoyang/AV-SELD/DCASE2026_Task3_SAISELD_baseline/experiments/official_eval_v10_alldev_epoch2_full_20260602_nogate/preds_test_hull
```

Report:

# Author Evaluation Audit

| protocol | name | status | macro_mAP | annotations | json_mb | sidecar_json | schema_errors | pred_dir |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| fair | baseline0420_hull_full | ok | 0.02218261086715453 | 287692 | 798.221396 | 0 | 0 | /home/yishuoyang/AV-SELD/DCASE2026_Task3_SAISELD_baseline/experiments/postprocess_hull_full_20260522_220318_baseline0420_gpu0_b1_gpuac/preds_test_hull |
| fair | v5b_hull_full | ok | 0.01985864125248499 | 99514 | 277.322603 | 0 | 0 | /home/yishuoyang/AV-SELD/DCASE2026_Task3_SAISELD_baseline/experiments/postprocess_hull_full_20260522_183903/v5b/preds_test_hull |
| fair | v7h_hull_full | ok | 0.019979413492282303 | 104953 | 292.931813 | 0 | 0 | /home/yishuoyang/AV-SELD/DCASE2026_Task3_SAISELD_baseline/experiments/v7h_full_test_hull_b1_20260522_191101/preds_test_hull |
| fair | v7m_hull_full | ok | 0.019986924162808326 | 104992 | 293.20645 | 0 | 0 | /home/yishuoyang/AV-SELD/DCASE2026_Task3_SAISELD_baseline/experiments/postprocess_hull_full_20260529_015259_v7m_continue20_best_roi_rel020_gpu0_b1/preds_test_hull |
| fair | baseline0420_sweepbest_loose_noclass8 | ok | 4.57593695399636e-06 | 32477 | 83.145757 | 0 | 0 | /home/yishuoyang/AV-SELD/DCASE2026_Task3_SAISELD_baseline/experiments/postprocess_gatecap_sweep_20260525_1208/baseline0420/hull_k100_rel0p15_pad0_loose_noclass8/preds |
| fair | v5b_sweepbest_open_tight6 | ok | 0.0 | 29347 | 77.529778 | 0 | 0 | /home/yishuoyang/AV-SELD/DCASE2026_Task3_SAISELD_baseline/experiments/postprocess_gatecap_sweep_20260525_1208/v5b/hull_k100_rel0p15_pad0_open_tight6/preds |
| fair | v7h_sweepbest_open_tight6 | ok | 0.0 | 28629 | 79.044736 | 0 | 0 | /home/yishuoyang/AV-SELD/DCASE2026_Task3_SAISELD_baseline/experiments/postprocess_gatecap_sweep_20260525_1208/v7h/hull_k100_rel0p20_pad1_open_tight6/preds |
| final-style | v10_epoch2_full_nogate | empty_pred_dir | None | 0 | 0.0 | 0 | 0 | /home/yishuoyang/AV-SELD/DCASE2026_Task3_SAISELD_baseline/experiments/official_eval_v10_alldev_epoch2_full_20260602_nogate/preds_test_hull |


import json
import pickle
import sys
import tempfile
import unittest
from pathlib import Path

import eval_harness


class EvalHarnessTests(unittest.TestCase):
    def write_prediction(self, root: Path, name: str, payload: dict) -> Path:
        path = root / f"{name}_inference.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def test_validate_prediction_accepts_valid_file(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pred = {
                "annotations": [
                    {
                        "frame_id": 1,
                        "category_id": 8,
                        "score": 0.72,
                        "segmentation": [[[10.0, 20.0, 0.4], [360.0, 180.0, 0.5]]],
                    }
                ]
            }
            self.write_prediction(root, "fold4_room2_mix001", pred)

            stats = eval_harness.collect_prediction_stats(root, max_json_mb=20.0)

            self.assertEqual(stats["num_files"], 1)
            self.assertEqual(stats["num_annotations"], 1)
            self.assertEqual(stats["schema_errors"], 0)
            self.assertEqual(stats["oversize_files"], 0)
            self.assertFalse(stats["constant_scores"])
            self.assertEqual(stats["class_counts"]["8"], 1)

    def test_validate_prediction_accepts_metadata_frame_index(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pred = {
                "annotations": [
                    {
                        "metadata_frame_index": 12,
                        "category_id": 8,
                        "score": 0.72,
                        "segmentation": [[[10.0, 20.0, 0.4]]],
                    }
                ]
            }
            self.write_prediction(root, "fold4_room2_mix010", pred)

            stats = eval_harness.collect_prediction_stats(root, max_json_mb=20.0)

            self.assertEqual(stats["schema_errors"], 0)
            self.assertNotIn("bad_frame_id", stats["error_counts"])

    def test_validate_prediction_reports_missing_score_and_bad_coordinates(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pred = {
                "annotations": [
                    {
                        "frame_id": 1,
                        "category_id": 99,
                        "segmentation": [[[-1.0, 181.0, 2.0]]],
                    }
                ]
            }
            self.write_prediction(root, "fold4_room2_mix002", pred)

            stats = eval_harness.collect_prediction_stats(root, max_json_mb=20.0)

            self.assertEqual(stats["num_files"], 1)
            self.assertEqual(stats["num_annotations"], 1)
            self.assertGreaterEqual(stats["schema_errors"], 4)
            self.assertIn("missing_score", stats["error_counts"])
            self.assertIn("bad_category_id", stats["error_counts"])
            self.assertIn("bad_x", stats["error_counts"])
            self.assertIn("bad_y", stats["error_counts"])
            self.assertIn("bad_intensity", stats["error_counts"])

    def test_constant_scores_are_flagged_when_multiple_annotations_exist(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pred = {
                "annotations": [
                    {
                        "frame_id": 1,
                        "category_id": 0,
                        "score": 1.0,
                        "segmentation": [[[1.0, 2.0, 0.1]]],
                    },
                    {
                        "frame_id": 2,
                        "category_id": 1,
                        "score": 1.0,
                        "segmentation": [[[3.0, 4.0, 0.2]]],
                    },
                ]
            }
            self.write_prediction(root, "fold4_room2_mix003", pred)

            stats = eval_harness.collect_prediction_stats(root, max_json_mb=20.0)

            self.assertTrue(stats["constant_scores"])
            self.assertEqual(stats["score_min"], 1.0)
            self.assertEqual(stats["score_max"], 1.0)

    def test_write_tsv_uses_stable_header(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "summary.tsv"
            rows = [
                {
                    "protocol": "fair",
                    "name": "demo",
                    "status": "ok",
                    "macro_mAP": 0.1,
                    "pred_dir": "/tmp/preds",
                }
            ]

            eval_harness.write_tsv(out, rows, ["protocol", "name", "status", "macro_mAP", "pred_dir"])

            text = out.read_text(encoding="utf-8").splitlines()
            self.assertEqual(text[0], "protocol\tname\tstatus\tmacro_mAP\tpred_dir")
            self.assertEqual(text[1], "fair\tdemo\tok\t0.1\t/tmp/preds")

    def test_main_uses_explicit_evaluator_path(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            pred_dir = root / "preds"
            pred_dir.mkdir()
            self.write_prediction(
                pred_dir,
                "fold4_room2_mix004",
                {
                    "annotations": [
                        {
                            "frame_id": 1,
                            "category_id": 3,
                            "score": 0.5,
                            "segmentation": [[[10.0, 20.0, 0.4]]],
                        }
                    ]
                },
            )
            evaluator = root / "fake_eval.py"
            evaluator.write_text(
                "\n".join(
                    [
                        "from pathlib import Path",
                        "def evaluate_prediction_dir(**kwargs):",
                        "    out = Path(kwargs['output_dir'])",
                        "    out.mkdir(parents=True, exist_ok=True)",
                        "    (out / 'metrics.json').write_text('{}\\n', encoding='utf-8')",
                        "    return {'macro_mAP': 0.4242, 'macro_AP50': 0.5, 'macro_AP75': 0.25}",
                    ]
                ),
                encoding="utf-8",
            )
            registry = root / "registry.json"
            registry.write_text(
                json.dumps({"entries": [{"name": "demo", "protocol": "fair", "pred_dir": str(pred_dir)}]}),
                encoding="utf-8",
            )
            out_dir = root / "audit"

            rc = eval_harness.main(
                [
                    "--registry",
                    str(registry),
                    "--out_dir",
                    str(out_dir),
                    "--gt_dir",
                    str(root),
                    "--frames_base",
                    str(root),
                    "--evaluator",
                    str(evaluator),
                ]
            )

            self.assertEqual(rc, 0)
            summary = (out_dir / "summary.tsv").read_text(encoding="utf-8")
            self.assertIn("0.4242", summary)

    def test_main_keeps_auditing_after_evaluator_error(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bad_pred_dir = root / "bad_preds"
            good_pred_dir = root / "good_preds"
            bad_pred_dir.mkdir()
            good_pred_dir.mkdir()
            for pred_dir, seq in [(bad_pred_dir, "fold4_room2_mix005"), (good_pred_dir, "fold4_room2_mix006")]:
                self.write_prediction(
                    pred_dir,
                    seq,
                    {
                        "annotations": [
                            {
                                "frame_id": 1,
                                "category_id": 4,
                                "score": 0.6,
                                "segmentation": [[[30.0, 40.0, 0.7]]],
                            }
                        ]
                    },
                )
            evaluator = root / "fake_eval_error.py"
            evaluator.write_text(
                "\n".join(
                    [
                        "from pathlib import Path",
                        "def evaluate_prediction_dir(**kwargs):",
                        "    if 'bad_preds' in kwargs['pred_dir']:",
                        "        raise RuntimeError('synthetic evaluator failure')",
                        "    out = Path(kwargs['output_dir'])",
                        "    out.mkdir(parents=True, exist_ok=True)",
                        "    (out / 'metrics.json').write_text('{}\\n', encoding='utf-8')",
                        "    return {'macro_mAP': 0.111, 'macro_AP50': 0.222, 'macro_AP75': 0.333}",
                    ]
                ),
                encoding="utf-8",
            )
            registry = root / "registry.json"
            registry.write_text(
                json.dumps(
                    {
                        "entries": [
                            {"name": "bad", "protocol": "fair", "pred_dir": str(bad_pred_dir)},
                            {"name": "good", "protocol": "fair", "pred_dir": str(good_pred_dir)},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            out_dir = root / "audit"

            rc = eval_harness.main(
                [
                    "--registry",
                    str(registry),
                    "--out_dir",
                    str(out_dir),
                    "--gt_dir",
                    str(root),
                    "--frames_base",
                    str(root),
                    "--evaluator",
                    str(evaluator),
                ]
            )

            self.assertEqual(rc, 0)
            summary = (out_dir / "summary.tsv").read_text(encoding="utf-8")
            self.assertIn("bad\teval_error", summary)
            self.assertIn("good\tok", summary)
            self.assertIn("0.111", summary)
            self.assertIn("synthetic evaluator failure", (out_dir / "bad" / "eval_error.txt").read_text(encoding="utf-8"))

    def test_main_marks_missing_prediction_directory_explicitly(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            evaluator = root / "fake_eval.py"
            evaluator.write_text(
                "\n".join(
                    [
                        "def evaluate_prediction_dir(**kwargs):",
                        "    raise RuntimeError('missing dirs should not be evaluated')",
                    ]
                ),
                encoding="utf-8",
            )
            registry = root / "registry.json"
            registry.write_text(
                json.dumps(
                    {
                        "entries": [
                            {
                                "name": "missing",
                                "protocol": "fair",
                                "pred_dir": str(root / "does_not_exist"),
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            out_dir = root / "audit"

            rc = eval_harness.main(
                [
                    "--registry",
                    str(registry),
                    "--out_dir",
                    str(out_dir),
                    "--gt_dir",
                    str(root),
                    "--frames_base",
                    str(root),
                    "--evaluator",
                    str(evaluator),
                ]
            )

            self.assertEqual(rc, 0)
            summary = (out_dir / "summary.tsv").read_text(encoding="utf-8")
            self.assertIn("fair\tmissing\tmissing_pred_dir", summary)
            stats = json.loads((out_dir / "missing" / "pred_stats.json").read_text(encoding="utf-8"))
            self.assertEqual(stats["error_counts"]["missing_pred_dir"], 1)

    def test_main_marks_empty_prediction_directory_explicitly(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            empty_pred_dir = root / "empty_preds"
            empty_pred_dir.mkdir()
            evaluator = root / "fake_eval.py"
            evaluator.write_text(
                "\n".join(
                    [
                        "def evaluate_prediction_dir(**kwargs):",
                        "    raise RuntimeError('empty dirs should not be evaluated')",
                    ]
                ),
                encoding="utf-8",
            )
            registry = root / "registry.json"
            registry.write_text(
                json.dumps(
                    {
                        "entries": [
                            {
                                "name": "empty",
                                "protocol": "final-style",
                                "pred_dir": str(empty_pred_dir),
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            out_dir = root / "audit"

            rc = eval_harness.main(
                [
                    "--registry",
                    str(registry),
                    "--out_dir",
                    str(out_dir),
                    "--gt_dir",
                    str(root),
                    "--frames_base",
                    str(root),
                    "--evaluator",
                    str(evaluator),
                ]
            )

            self.assertEqual(rc, 0)
            summary = (out_dir / "summary.tsv").read_text(encoding="utf-8")
            self.assertIn("final-style\tempty\tempty_pred_dir", summary)

    def test_stats_report_non_inference_json_sidecars(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            self.write_prediction(
                root,
                "fold4_room2_mix007",
                {
                    "annotations": [
                        {
                            "frame_id": 1,
                            "category_id": 5,
                            "score": 0.4,
                            "segmentation": [[[1.0, 2.0, 0.3]]],
                        }
                    ]
                },
            )
            (root / "metrics.json").write_text("{}", encoding="utf-8")

            stats = eval_harness.collect_prediction_stats(root, max_json_mb=20.0)

            self.assertEqual(stats["num_files"], 1)
            self.assertEqual(stats["non_inference_json_files"], 1)
            self.assertEqual(stats["ignored_json_files"], ["metrics.json"])

    def test_main_keeps_auditing_after_evaluator_system_exit(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            bad_pred_dir = root / "bad_preds"
            good_pred_dir = root / "good_preds"
            bad_pred_dir.mkdir()
            good_pred_dir.mkdir()
            for pred_dir, seq in [(bad_pred_dir, "fold4_room2_mix008"), (good_pred_dir, "fold4_room2_mix009")]:
                self.write_prediction(
                    pred_dir,
                    seq,
                    {
                        "annotations": [
                            {
                                "frame_id": 1,
                                "category_id": 6,
                                "score": 0.7,
                                "segmentation": [[[30.0, 40.0, 0.7]]],
                            }
                        ]
                    },
                )
            evaluator = root / "fake_eval_system_exit.py"
            evaluator.write_text(
                "\n".join(
                    [
                        "from pathlib import Path",
                        "def evaluate_prediction_dir(**kwargs):",
                        "    if 'bad_preds' in kwargs['pred_dir']:",
                        "        raise SystemExit('synthetic system exit')",
                        "    out = Path(kwargs['output_dir'])",
                        "    out.mkdir(parents=True, exist_ok=True)",
                        "    (out / 'metrics.json').write_text('{}\\n', encoding='utf-8')",
                        "    return {'macro_mAP': 0.222}",
                    ]
                ),
                encoding="utf-8",
            )
            registry = root / "registry.json"
            registry.write_text(
                json.dumps(
                    {
                        "entries": [
                            {"name": "bad", "protocol": "fair", "pred_dir": str(bad_pred_dir)},
                            {"name": "good", "protocol": "fair", "pred_dir": str(good_pred_dir)},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            out_dir = root / "audit"

            rc = eval_harness.main(
                [
                    "--registry",
                    str(registry),
                    "--out_dir",
                    str(out_dir),
                    "--gt_dir",
                    str(root),
                    "--frames_base",
                    str(root),
                    "--evaluator",
                    str(evaluator),
                ]
            )

            self.assertEqual(rc, 0)
            summary = (out_dir / "summary.tsv").read_text(encoding="utf-8")
            self.assertIn("bad\teval_error", summary)
            self.assertIn("good\tok", summary)
            self.assertIn("SystemExit: synthetic system exit", (out_dir / "bad" / "eval_error.txt").read_text(encoding="utf-8"))

    def test_evaluator_loader_resolves_sibling_imports(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "helper_module.py").write_text("VALUE = 0.515\n", encoding="utf-8")
            evaluator = root / "fake_eval_sibling.py"
            evaluator.write_text(
                "\n".join(
                    [
                        "from helper_module import VALUE",
                        "def evaluate_prediction_dir(**kwargs):",
                        "    return {'macro_mAP': VALUE}",
                    ]
                ),
                encoding="utf-8",
            )

            loaded = eval_harness.load_evaluator(evaluator)

            self.assertEqual(loaded(), {"macro_mAP": 0.515})
            self.assertIn(loaded.__module__, sys.modules)
            pickle.dumps(loaded)


if __name__ == "__main__":
    unittest.main()

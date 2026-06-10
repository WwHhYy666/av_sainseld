import json
import tempfile
import unittest
from pathlib import Path

from hybridize_prediction_dirs import hybridize_prediction_dirs


def ann(frame, category_id, score, instance_id):
    return {
        "metadata_frame_index": frame,
        "instance_id": instance_id,
        "category_id": category_id,
        "score": score,
        "segmentation": [[[10.0 + category_id, 20.0, 0.5]]],
    }


class HybridizePredictionDirsTests(unittest.TestCase):
    def write_prediction(self, root: Path, seq: str, annotations: list[dict]) -> None:
        root.mkdir(parents=True, exist_ok=True)
        (root / f"{seq}_inference.json").write_text(
            json.dumps({"annotations": annotations}),
            encoding="utf-8",
        )

    def test_replace_mode_only_swaps_selected_classes_and_keeps_highest_per_frame(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            base = root / "base"
            weak = root / "weak"
            out = root / "out"
            seq = "fold4_room1_mix001"

            self.write_prediction(
                base,
                seq,
                [
                    ann(1, 0, 0.90, 100),
                    ann(1, 10, 0.40, 101),
                    ann(1, 11, 0.50, 102),
                    ann(2, 1, 0.80, 103),
                ],
            )
            self.write_prediction(
                weak,
                seq,
                [
                    ann(1, 10, 0.60, 201),
                    ann(1, 10, 0.95, 202),
                    ann(1, 11, 0.70, 203),
                    ann(1, 5, 0.99, 204),
                    ann(2, 11, 0.10, 205),
                ],
            )

            summary = hybridize_prediction_dirs(
                base_pred_dir=base,
                weak_pred_dir=weak,
                out_pred_dir=out / "inference_outputs",
                classes={10, 11},
                mode="replace",
                score_thr_by_class={11: 0.2},
                per_frame_class_cap={10: 1, 11: 1},
                global_frame_cap=None,
            )

            merged = json.loads((out / "inference_outputs" / f"{seq}_inference.json").read_text())
            kept = merged["annotations"]
            kept_keys = [
                (
                    item["metadata_frame_index"],
                    item["category_id"],
                    item["instance_id"],
                    item["score"],
                )
                for item in kept
            ]

            self.assertEqual(
                kept_keys,
                [
                    (1, 0, 100, 0.90),
                    (1, 10, 202, 0.95),
                    (1, 11, 203, 0.70),
                    (2, 1, 103, 0.80),
                ],
            )
            self.assertEqual(summary["input_base_annotations"], 4)
            self.assertEqual(summary["input_weak_annotations"], 5)
            self.assertEqual(summary["output_annotations"], 4)
            self.assertEqual(summary["class_counts"], {"0": 1, "1": 1, "10": 1, "11": 1})


if __name__ == "__main__":
    unittest.main()

import unittest
from argparse import Namespace

from sweep_hull_postprocess import _build_variants


def base_args(**overrides):
    args = {
        "preset": "compact",
        "region_rel_thrs": "0.20",
        "region_pads": "1",
        "energy_top_ks": "100",
        "energy_source": "roi",
        "energy_export_thr": 0.10,
        "max_json_mb": 19.5,
        "include_region": False,
        "include_topk_controls": False,
        "variant_name_regex": "",
    }
    args.update(overrides)
    return Namespace(**args)


class SweepHullPostprocessTests(unittest.TestCase):
    def test_variant_name_regex_filters_compact_sweep_to_one_variant(self):
        variants = _build_variants(
            base_args(variant_name_regex=r"^hull_k100_rel0p20_pad1_open_tight6$")
        )

        self.assertEqual(
            [v["name"] for v in variants],
            ["hull_k100_rel0p20_pad1_open_tight6"],
        )


if __name__ == "__main__":
    unittest.main()

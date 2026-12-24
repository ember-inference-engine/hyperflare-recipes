# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 Flare community contributors
# SPDX-License-Identifier: Apache-2.0

"""CPU replay of the measured elastic K2 allocation on independent traces."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest


SCRIPT = Path(__file__).resolve().parents[2] / "scripts/deepseek41_shadow_profile.py"
K2 = [
    2, 1, 3, 7, 3, 3, 4, 5, 5, 3, 4, 4, 1, 2, 3, 3, 4, 4, 2, 1,
    1, 1, 1, 1, 1, 1, 2, 1, 1, 2, 0, 0, 1, 0, 1, 0, 1, 1, 0, 0,
]


def _trace(path, ids):
    with path.open("w", encoding="utf-8") as stream:
        for layer in range(40):
            for experts in ids:
                print(json.dumps(dict(layer=layer, rank=0, expert_ids=experts, count=10)), file=stream)


class HeldOutReplay(unittest.TestCase):
    def test_cold_layers_and_unseen_peer_members(self):
        with tempfile.TemporaryDirectory() as tmp:
            train, test = Path(tmp) / "train", Path(tmp) / "test"
            seen = [1, 0, 4, 8, 12, 16]
            _trace(train, [seen])
            # 381 shares peer 1. Shadowing 1 alone cannot eliminate this row.
            _trace(test, [seen, [1, 381, 0, 4, 8, 12]])
            result = subprocess.run(
                [sys.executable, str(SCRIPT), str(train), "--ep-shadow-experts", "7",
                 "--ep-shadow-layer-budgets", json.dumps({"shadow_experts": K2}),
                 "--evaluation-trace", str(test)], capture_output=True, text=True, check=True,
            )
        profile = json.loads(result.stdout)
        self.assertEqual(profile["shadow_experts"], K2)
        self.assertEqual([i for i, ids in enumerate(profile["expert_ids"]) if not ids],
                         [30, 31, 33, 35, 38, 39])
        totals = json.loads(result.stderr)
        self.assertEqual(totals["no_shadow_sends"], 400)
        self.assertEqual(totals["frequency_sends"], 60)
        self.assertEqual(totals["optimized_sends"], 60)
        self.assertEqual(totals["evaluation"], {
            "no_shadow_sends": 800, "profile_sends": 460,
            "lossless_wire_bytes_saved": 340 * 15_552,
        })


if __name__ == "__main__":
    unittest.main()

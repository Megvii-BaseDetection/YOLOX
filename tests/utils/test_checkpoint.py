#!/usr/bin/env python3
# -*- coding:utf-8 -*-
# Copyright (c) Megvii, Inc. and its affiliates.

import os
import tempfile
import unittest

import numpy as np

import torch

from yolox.data.datasets.voc import VOCDetection
from yolox.utils import torch_load


class TestCheckpoint(unittest.TestCase):

    def test_torch_load_accepts_numpy_ap(self):
        # checkpoints saved by older versions of YOLOX keep the AP values as numpy scalars
        state = {
            "start_epoch": 3,
            "model": {"weight": torch.ones(2)},
            "best_ap": np.float64(0.25),
            "curr_ap": np.float64(0.2),
        }
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "best_ckpt.pth")
            torch.save(state, path)
            ckpt = torch_load(path, map_location="cpu")
        self.assertEqual(ckpt["best_ap"], 0.25)
        self.assertEqual(ckpt["curr_ap"], 0.2)
        self.assertTrue(torch.equal(ckpt["model"]["weight"], torch.ones(2)))

    def test_torch_load_plain_checkpoint(self):
        state = {"model": {"weight": torch.zeros(3)}, "best_ap": 0.5, "curr_ap": None}
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "latest_ckpt.pth")
            torch.save(state, path)
            ckpt = torch_load(path, map_location="cpu")
        self.assertEqual(ckpt["best_ap"], 0.5)
        self.assertIsNone(ckpt["curr_ap"])


class TestVOCResultsFile(unittest.TestCase):

    def test_write_results_with_detections(self):
        dataset = VOCDetection.__new__(VOCDetection)
        dataset.ids = [("root", "000001"), ("root", "000002")]
        num_classes = 21
        # image 000001 has one "aeroplane" detection, image 000002 has none
        all_boxes = [[[] for _ in dataset.ids] for _ in range(num_classes)]
        all_boxes[0][0] = np.array([[10.0, 20.0, 30.0, 40.0, 0.9]], dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmp_dir:
            template = os.path.join(tmp_dir, "comp4_det_test_{:s}.txt")
            dataset._get_voc_results_file_template = lambda: template
            dataset._write_voc_results_file(all_boxes)
            with open(template.format("aeroplane")) as f:
                lines = f.read().splitlines()
            with open(template.format("bicycle")) as f:
                self.assertEqual(f.read(), "")

        self.assertEqual(lines, ["000001 0.900 11.0 21.0 31.0 41.0"])


if __name__ == "__main__":
    unittest.main()

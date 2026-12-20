#!/usr/bin/env python3
# -*- coding:utf-8 -*-
# Copyright (c) Megvii Inc. All rights reserved.
import os
import pickle
import shutil
from loguru import logger

import torch


def _numpy_scalar_globals():
    import numpy as np

    try:
        from numpy._core.multiarray import scalar
    except ImportError:  # numpy < 2
        from numpy.core.multiarray import scalar
    return [scalar, np.dtype, type(np.dtype(np.float64))]


def torch_load(f, map_location="cpu"):
    """
    Load a checkpoint saved by YOLOX.

    Checkpoints saved by older versions of YOLOX store the AP values as numpy scalars.
    Since PyTorch 2.6, ``torch.load`` uses a weights-only unpickler by default, which refuses
    numpy scalars. If that happens, load the file again and allow only those numpy types.
    """
    try:
        return torch.load(f, map_location=map_location)
    except pickle.UnpicklingError:
        safe_globals = getattr(torch.serialization, "safe_globals", None)
        if safe_globals is None:
            raise
        with safe_globals(_numpy_scalar_globals()):
            return torch.load(f, map_location=map_location)


def load_ckpt(model, ckpt):
    model_state_dict = model.state_dict()
    load_dict = {}
    for key_model, v in model_state_dict.items():
        if key_model not in ckpt:
            logger.warning(
                "{} is not in the ckpt. Please double check and see if this is desired.".format(
                    key_model
                )
            )
            continue
        v_ckpt = ckpt[key_model]
        if v.shape != v_ckpt.shape:
            logger.warning(
                "Shape of {} in checkpoint is {}, while shape of {} in model is {}.".format(
                    key_model, v_ckpt.shape, key_model, v.shape
                )
            )
            continue
        load_dict[key_model] = v_ckpt

    model.load_state_dict(load_dict, strict=False)
    return model


def save_checkpoint(state, is_best, save_dir, model_name=""):
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    filename = os.path.join(save_dir, model_name + "_ckpt.pth")
    torch.save(state, filename)
    if is_best:
        best_filename = os.path.join(save_dir, "best_ckpt.pth")
        shutil.copyfile(filename, best_filename)

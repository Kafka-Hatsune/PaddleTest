#!/bin/env python
# -*- coding: utf-8 -*-
# encoding=utf-8 vi:ts=4:sw=4:expandtab:ft=python
"""
PaddleLT 输入梯度比较测试
"""
import os
from unittest.mock import Mock

import numpy as np
import pytest


@pytest.fixture(params=["base_compare", "torch_compare"])
def compare_gradients(request, monkeypatch, tmp_path):
    """训练引擎在 data_grad 中按输入顺序记录梯度。"""
    if "paddle" not in os.getenv("FRAMEWORK", ""):
        monkeypatch.setenv("FRAMEWORK", "paddle", prepend=",")
    from strategy import compare

    if request.param == "torch_compare" and not hasattr(compare, "torch"):
        monkeypatch.setattr(compare, "torch", pytest.importorskip("torch"), raising=False)
    monkeypatch.chdir(tmp_path)
    return getattr(compare, request.param)


@pytest.mark.parametrize("value", [0.0, 1.0])
def test_missing_input_gradient(compare_gradients, value):
    """只有一侧有梯度时，即使梯度全为零也应报告对应的输入位置。"""
    output = np.array([2.0])
    grad = np.array([value])
    result = {"logit": output, "data_grad": [None, grad]}
    expect = {"logit": output, "data_grad": [grad, None]}

    errors = compare_gradients(result, expect, "actual", "baseline", Mock(), exc_dict={})

    assert set(errors) == {"actual[data_grad][0]", "actual[data_grad][1]"}
    assert "actual[data_grad][0]" in errors["actual[data_grad][0]"]
    assert "baseline[data_grad][1]" in errors["actual[data_grad][1]"]


def test_matching_input_gradients(compare_gradients):
    """双方均无梯度或均有容差内的梯度时通过。"""
    result = {"data_grad": [None, np.array([1.000001])]}
    expect = {"data_grad": [None, np.array([1.0])]}

    assert compare_gradients(result, expect, "actual", "baseline", Mock(), delta=1e-5, exc_dict={}) == {}


def test_input_gradient_value_mismatch(compare_gradients):
    """前一个输入缺失梯度时，继续比较后续输入的数值。"""
    result = {"data_grad": [None, np.array([1.0])]}
    expect = {"data_grad": [np.array([1.0]), np.array([2.0])]}

    errors = compare_gradients(result, expect, "actual", "baseline", Mock(), exc_dict={})

    assert set(errors) == {"actual[data_grad][0]", "actual[data_grad][1]"}


@pytest.mark.parametrize("actual, baseline", [([], [None]), ([None], [])])
def test_input_gradient_count_mismatch(compare_gradients, actual, baseline):
    """梯度列表长度不同时报告错误。"""
    errors = compare_gradients(
        {"data_grad": actual}, {"data_grad": baseline}, "actual", "baseline", Mock(), exc_dict={}
    )

    assert set(errors) == {"actual[data_grad]"}


def test_missing_gradient_list(compare_gradients):
    """整个梯度列表为空值时也应记录单侧缺失。"""
    result = {"data_grad": None}
    expect = {"data_grad": [np.array([1.0])]}

    errors = compare_gradients(result, expect, "actual", "baseline", Mock(), exc_dict={})

    assert set(errors) == {"actual[data_grad]"}


def test_skipped_forward_output(compare_gradients):
    """推理引擎可以用空的 logit 表示跳过预测。"""
    result = {"logit": None}
    expect = {"logit": np.array([1.0])}

    assert compare_gradients(result, expect, "actual", "baseline", Mock(), exc_dict={}) == {}

#!/bin/env python
# -*- coding: utf-8 -*-
# encoding=utf-8 vi:ts=4:sw=4:expandtab:ft=python
"""
PaddleLT 精度比较测试
"""
import os
from unittest.mock import Mock

import numpy as np
import pytest


@pytest.fixture(params=["base_compare", "infer_compare", "torch_compare"])
def compare_method(request, monkeypatch):
    """比较模块在导入时读取 FRAMEWORK，只有 torch_compare 需要 PyTorch。"""
    if "paddle" not in os.getenv("FRAMEWORK", ""):
        monkeypatch.setenv("FRAMEWORK", "paddle", prepend=",")
    from strategy import compare

    if request.param == "torch_compare" and not hasattr(compare, "torch"):
        monkeypatch.setattr(compare, "torch", pytest.importorskip("torch"), raising=False)
    return getattr(compare, request.param)


def test_compare_isolates_errors(compare_method):
    """同一次比较收集所有出错的输出，后续比较不受影响。"""
    logger = Mock()
    result = {"logit": [np.array([1.0]), np.array([2.0])]}
    expect = {"logit": [np.array([0.0]), np.array([0.0])]}

    first = compare_method(result, expect, "first", "baseline", logger)
    second = compare_method(expect, expect, "second", "baseline", logger)

    assert second == {}
    assert set(first) == {"first[logit][0]", "first[logit][1]"}


def test_compare_reuses_explicit_dict(compare_method):
    """显式传入字典时，在原字典中累积多次比较的异常。"""
    logger = Mock()
    result = {"logit": [np.array([1.0])]}
    expect = {"logit": [np.array([0.0])]}
    errors = {}

    first = compare_method(result, expect, "first", "baseline", logger, exc_dict=errors)
    second = compare_method(result, expect, "second", "baseline", logger, exc_dict=errors)

    assert first is errors
    assert second is errors
    assert set(errors) == {"first[logit][0]", "second[logit][0]"}

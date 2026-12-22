"""Ablation API tests: model-tag enforcement and the degeneracy detector."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from zhsteer.ablate import generate_pair, is_degenerate, steer
from zhsteer.pack import PACK_SCHEMA, DirectionPack

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
OTHER_MODEL_ID = "Qwen/Qwen2.5-7B-Instruct"


def _make_pack(*, model: str = MODEL_ID, layer: int = 0) -> DirectionPack:
    direction = torch.ones(4, dtype=torch.float32)
    direction = direction / direction.norm()
    return DirectionPack(
        schema=PACK_SCHEMA,
        model=model,
        layer=layer,
        direction=direction,
        pairs_hash="ab" * 32,
        validation={},
    )


class _Layer(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))


class _FakeModel(torch.nn.Module):
    def __init__(self, *, config_name: str | None = MODEL_ID, name_or_path: str | None = None):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.zeros(1))
        self.model = SimpleNamespace(layers=torch.nn.ModuleList([_Layer()]))
        self.config = SimpleNamespace(_name_or_path=config_name)
        if name_or_path is not None:
            self.name_or_path = name_or_path

    def generate(self, **inputs):
        input_ids = inputs["input_ids"]
        return torch.cat(
            [input_ids, torch.zeros((input_ids.shape[0], 2), dtype=input_ids.dtype)], dim=1
        )


class _FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 0
    chat_template = None

    def __call__(self, text: str, return_tensors: str = "pt"):
        return {"input_ids": torch.tensor([[1, 2, 3]])}

    def decode(self, tokens, skip_special_tokens: bool = True) -> str:
        return "ok"


def test_is_degenerate_flags_long_unit_repeat():
    sentence = "这款耳机佩戴轻巧续航标称三十小时延迟实测八十毫秒通勤都够用"
    assert len(sentence) == 29
    assert not is_degenerate(sentence)
    assert is_degenerate(sentence * 3)
    assert is_degenerate(sentence * 4)

    unit24 = "一二三四五六七八九十甲乙丙丁戊己庚辛壬癸子丑寅卯"
    assert len(unit24) == 24
    assert is_degenerate(unit24 * 3)
    assert is_degenerate("哈哈哈哈" * 6)
    assert is_degenerate("")
    assert is_degenerate("   ")
    assert not is_degenerate("这款耳机佩戴轻，续航标称三十小时，延迟实测八十毫秒左右，通勤开会都够用。")


def test_steer_rejects_mismatched_model_tag():
    pack = _make_pack()
    model = _FakeModel(config_name=OTHER_MODEL_ID)
    with pytest.raises(ValueError) as excinfo:
        with steer(model, pack, strength=0.9):
            pass
    message = str(excinfo.value)
    assert pack.model in message
    assert OTHER_MODEL_ID in message


def test_steer_accepts_matching_model_tag():
    pack = _make_pack()
    with steer(_FakeModel(config_name=MODEL_ID), pack, strength=0.9):
        pass
    with steer(_FakeModel(config_name="qwen3-4b"), pack, strength=0.9):
        pass
    with steer(_FakeModel(config_name="", name_or_path=MODEL_ID), pack, strength=0.9):
        pass


def test_steer_skips_model_tag_check_without_identity():
    with steer(_FakeModel(config_name=None), _make_pack(), strength=0.9):
        pass


def test_generate_pair_rejects_mismatched_model_tag():
    pack = _make_pack()
    with pytest.raises(ValueError) as excinfo:
        generate_pair(
            _FakeModel(config_name=OTHER_MODEL_ID),
            _FakeTokenizer(),
            "写一段产品介绍",
            pack,
        )
    message = str(excinfo.value)
    assert pack.model in message
    assert OTHER_MODEL_ID in message


def test_generate_pair_accepts_matching_alias():
    pair = generate_pair(
        _FakeModel(config_name="qwen3-4b"),
        _FakeTokenizer(),
        "写一段产品介绍",
        _make_pack(),
    )
    assert pair.before == "ok"
    assert pair.after == "ok"

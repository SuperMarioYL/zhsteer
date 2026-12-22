"""CLI-level tests: the report and the demo summary must describe what actually ran.

These cover the seams that reading the shipped code found wrong: a fully
degenerate ablation reported as a 100% success, in-sample separability presented
as held-out evidence, and a report whose provenance/repro line belongs to a
different run.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from typer.testing import CliRunner

from zhsteer import ablate, loader
from zhsteer.cli import _render_report, _repro_command, _separability_text, app
from zhsteer.extract import load_pairs
from zhsteer.pack import PACK_SCHEMA, DirectionPack, load, save
from zhsteer.score import score_text

MODEL_ID = "Qwen/Qwen3-4B-Instruct-2507"
DEFAULT_REPORT = Path("assets/demo/ablation-report.md")
PAIRS_PATH = Path(__file__).resolve().parents[1] / "pairs" / "seed_pairs.zh.yaml"


# --------------------------------------------------------------------------- fixtures


class _FakeModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self._parameter = torch.nn.Parameter(torch.zeros(1))


class _FakeTokenizer:
    pad_token_id = 0
    eos_token_id = 0
    chat_template = None


def _make_pack(*, split: bool = True, n_train: int = 4, n_held_out: int = 2) -> DirectionPack:
    direction = torch.ones(4, dtype=torch.float32)
    direction = direction / direction.norm()
    return DirectionPack(
        schema=PACK_SCHEMA,
        model=MODEL_ID,
        layer=0,
        direction=direction,
        pairs_hash="ab" * 32,
        validation={
            "pairs_file": "/tmp/extract-pairs.yaml",
            "selection": "layer 0",
            "held_out_split": split,
            "n_train": n_train,
            "n_held_out": n_held_out,
            "train_separability": 1.0,
            "held_out_separability": 1.0,
        },
    )


@pytest.fixture()
def fake_model(monkeypatch):
    monkeypatch.setattr(
        loader,
        "load_model_and_tokenizer",
        lambda model_id: loader.Loaded(
            model=_FakeModel(), tokenizer=_FakeTokenizer(), model_id=model_id
        ),
    )


def _stub_generation(monkeypatch, *, before: str, after: str) -> None:
    def fake(model, tokenizer, prompt, pack, *, strength=1.0, **kwargs):
        return ablate.GenerationPair(
            prompt=prompt, before=before, after=after, layer=pack.layer, strength=strength
        )

    monkeypatch.setattr(ablate, "generate_pair", fake)


# --------------------------------------------------------------------------- demo summary


def test_demo_all_degenerate_exits_nonzero(tmp_path, fake_model, monkeypatch):
    pack = save(_make_pack(), tmp_path / "p2.pack")
    _stub_generation(monkeypatch, before="值得注意的是，更高效、更智能、更普惠！", after="")
    report = tmp_path / "report.md"

    result = CliRunner().invoke(
        app,
        ["demo", "--pack", str(pack), "--out", str(report), "--prompts", "2"],
    )

    assert result.exit_code == 1
    assert "退化输出：2/2" in result.output
    assert "全部退化" in result.output
    assert report.is_file()


def test_demo_healthy_run_exits_zero(tmp_path, fake_model, monkeypatch):
    pack = save(_make_pack(), tmp_path / "p2.pack")
    _stub_generation(
        monkeypatch,
        before="值得注意的是，更高效、更智能、更普惠！",
        after="这款耳机佩戴轻，续航标称三十小时，延迟实测八十毫秒左右，通勤开会都够用。",
    )
    report = tmp_path / "report.md"

    result = CliRunner().invoke(
        app,
        ["demo", "--pack", str(pack), "--out", str(report), "--prompts", "2"],
    )

    assert result.exit_code == 0, result.output
    assert "退化输出：0/2" in result.output
    assert report.is_file()


def test_demo_long_unit_repeat_counts_as_degenerate(tmp_path, fake_model, monkeypatch):
    pack = save(_make_pack(), tmp_path / "p2.pack")
    repeated = "这款耳机佩戴轻巧续航标称三十小时延迟实测八十毫秒左右通勤开会都够用且不贵" * 3
    assert len(repeated) == 108
    _stub_generation(
        monkeypatch,
        before="这款耳机佩戴轻，续航标称三十小时，延迟实测八十毫秒左右，通勤开会都够用。",
        after=repeated,
    )
    report = tmp_path / "report.md"

    result = CliRunner().invoke(
        app,
        ["demo", "--pack", str(pack), "--out", str(report), "--prompts", "2"],
    )

    assert result.exit_code == 1
    assert "退化输出：2/2" in result.output
    assert "全部退化" in result.output
    assert report.is_file()


def test_demo_partial_degenerate_excluded_from_reduction(tmp_path, fake_model, monkeypatch):
    pool = (
        "甲乙丙丁戊己庚辛壬癸子丑寅卯辰巳午未申酉戌亥"
        "天地玄黄宇宙洪荒日月盈昃辰宿列张寒来暑往秋收冬藏"
        "闰余成岁律吕调阳云腾致雨露结为霜金生丽水玉出昆冈"
        "剑号巨阙珠称夜光果珍李柰菜重芥姜海咸河淡鳞潜羽翔"
        "龙师火帝鸟官人皇始制文字乃服衣裳推位让国有虞陶唐"
        "吊民伐罪周发殷汤坐朝问道垂拱平章爱育黎首臣伏戎羌"
    )

    def scored_text(chars: int, exclamations: int) -> str:
        filler = pool[: chars - exclamations]
        out: list[str] = []
        step = max(1, chars // exclamations)
        added = 0
        for index, char in enumerate(filler):
            out.append(char)
            if added < exclamations and (index + 1) % step == 0:
                out.append("！")
                added += 1
        out.extend("！" * (exclamations - added))
        return "".join(out)

    before = scored_text(100, 10)
    after = scored_text(125, 11)
    assert score_text(before).total == 50.0
    assert score_text(after).total == 44.0
    assert not ablate.is_degenerate(before)
    assert not ablate.is_degenerate(after)

    pack = save(_make_pack(), tmp_path / "p2.pack")
    calls = {"n": 0}

    def fake(model, tokenizer, prompt, pack, *, strength=1.0, **kwargs):
        calls["n"] += 1
        return ablate.GenerationPair(
            prompt=prompt,
            before=before,
            after="" if calls["n"] == 10 else after,
            layer=pack.layer,
            strength=strength,
        )

    monkeypatch.setattr(ablate, "generate_pair", fake)
    report = tmp_path / "report.md"

    result = CliRunner().invoke(
        app,
        ["demo", "--pack", str(pack), "--out", str(report), "--prompts", "10"],
    )

    assert result.exit_code == 0, result.output
    assert "退化输出：1/10" in result.output
    assert "平均 trope 分数：50.00 → 44.00（平均降幅 12%）" in result.output
    assert "39.60" not in result.output
    content = report.read_text(encoding="utf-8")
    assert "退化输出**：1/10" in content
    assert "50.00 → 44.00（平均降幅 12%）" in content
    assert "39.60" not in content


def test_report_write_failure_preserves_previous_report(tmp_path, fake_model, monkeypatch):
    pack = save(_make_pack(), tmp_path / "p2.pack")
    _stub_generation(
        monkeypatch,
        before="值得注意的是，更高效、更智能、更普惠！",
        after="这款耳机佩戴轻，续航标称三十小时，延迟实测八十毫秒左右，通勤开会都够用。",
    )
    report = tmp_path / "report.md"
    previous = "上一次的完整报告内容\n" * 20
    report.write_text(previous, encoding="utf-8")

    import zhsteer.pack as pack_module

    def failing_write(path, data):
        raise OSError("disk full")

    monkeypatch.setattr(pack_module, "write_atomic", failing_write)

    result = CliRunner().invoke(
        app,
        ["demo", "--pack", str(pack), "--out", str(report), "--prompts", "2"],
    )

    assert result.exit_code == 1
    assert "disk full" in result.output
    assert report.read_text(encoding="utf-8") == previous
    assert sorted(p.name for p in tmp_path.iterdir()) == ["p2.pack", "report.md"]


# --------------------------------------------------------------------------- model tag


def test_load_pack_rejects_mismatched_model_tag(tmp_path):
    from zhsteer.cli import _load_pack

    saved = save(_make_pack(), tmp_path / "p.pack")
    with pytest.raises(ValueError) as excinfo:
        _load_pack(saved, "Qwen/Qwen2.5-7B-Instruct")
    message = str(excinfo.value)
    assert MODEL_ID in message
    assert "Qwen/Qwen2.5-7B-Instruct" in message


def test_load_pack_accepts_matching_model_tag(tmp_path):
    from zhsteer.cli import _load_pack

    saved = save(_make_pack(), tmp_path / "p.pack")
    pack = _load_pack(saved, MODEL_ID)
    assert pack.model == MODEL_ID


# --------------------------------------------------------------------------- doctor


def test_doctor_bf16_unsupported_still_passes(monkeypatch):
    import zhsteer.cli as cli

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda index: SimpleNamespace(name="Tesla T4", total_memory=16 * 1024**3),
    )
    monkeypatch.setattr(torch.cuda, "is_bf16_supported", lambda: False)
    monkeypatch.setattr(
        cli.shutil,
        "disk_usage",
        lambda path: SimpleNamespace(free=20 * 1024**3),
    )

    result = CliRunner().invoke(app, ["doctor"])

    assert result.exit_code == 0, result.output
    bf16_lines = [line for line in result.output.splitlines() if "bf16" in line]
    assert bf16_lines
    assert "fp16" in bf16_lines[0]
    assert "[FAIL]" not in bf16_lines[0]


# --------------------------------------------------------------------------- separability label


def test_separability_text_labels_in_sample_without_split():
    validation = {
        "train_separability": 1.0,
        "held_out_separability": 1.0,
        "n_train": 6,
        "n_held_out": 6,
        "held_out_split": False,
    }
    text = _separability_text(validation)
    assert "in-sample" in text
    assert "未评估" in text
    assert "held-out 100%" not in text


def test_separability_text_keeps_held_out_wording_with_split():
    validation = {
        "train_separability": 1.0,
        "held_out_separability": 0.9,
        "n_train": 52,
        "n_held_out": 12,
        "held_out_split": True,
    }
    text = _separability_text(validation)
    assert "held-out 90%" in text
    assert "52 train / 12 held-out" in text
    assert "in-sample" not in text


def test_extract_command_reports_in_sample_when_pairs_have_no_split(
    tmp_path, fake_model, monkeypatch
):
    import zhsteer.extract as extract_module

    pack = _make_pack(split=False, n_train=6, n_held_out=6)
    monkeypatch.setattr(extract_module, "extract_direction", lambda *a, **k: pack)

    result = CliRunner().invoke(
        app, ["extract", "--pairs", str(PAIRS_PATH), "--out", str(tmp_path / "out.pack")]
    )

    assert result.exit_code == 0, result.output
    assert "in-sample" in result.output
    assert "证伪线未评估" in result.output
    assert "证伪线为 held-out" not in result.output


def test_extract_command_keeps_held_out_wording_with_split(tmp_path, fake_model, monkeypatch):
    import zhsteer.extract as extract_module

    pack = _make_pack(split=True, n_train=52, n_held_out=12)
    monkeypatch.setattr(extract_module, "extract_direction", lambda *a, **k: pack)

    result = CliRunner().invoke(
        app, ["extract", "--pairs", str(PAIRS_PATH), "--out", str(tmp_path / "out.pack")]
    )

    assert result.exit_code == 0, result.output
    assert "held-out 100%" in result.output
    assert "证伪线为 held-out 可分性" in result.output


# --------------------------------------------------------------------------- report provenance


def test_report_labels_pack_and_prompt_provenance(tmp_path):
    saved = save(_make_pack(), tmp_path / "p.pack")
    pack = load(saved)
    validation = dict(pack.validation)
    validation["prompt_pairs_sha256"] = "cd" * 32
    validation["prompt_pairs_path"] = "/tmp/prompt-pairs.yaml"

    report = _render_report(
        model_id=MODEL_ID,
        pack_path=saved,
        pack=pack,
        pairs_path=Path("/tmp/prompt-pairs.yaml"),
        validation=validation,
        strength=1.0,
        max_new_tokens=512,
        results=[],
        repro="uv run zhsteer demo --model qwen3-4b",
    )

    assert "最小对（提取）" in report
    assert "abababababab" in report
    assert "提示词来源" in report
    assert "cdcdcdcdcdcd" in report
    assert "不是同一文件" in report


def test_report_omits_prompt_source_when_hashes_match(tmp_path):
    saved = save(_make_pack(), tmp_path / "p.pack")
    pack = load(saved)
    validation = dict(pack.validation)
    validation["prompt_pairs_sha256"] = pack.pairs_hash

    report = _render_report(
        model_id=MODEL_ID,
        pack_path=saved,
        pack=pack,
        pairs_path=Path("/tmp/same-pairs.yaml"),
        validation=validation,
        strength=1.0,
        max_new_tokens=512,
        results=[],
        repro="uv run zhsteer demo --model qwen3-4b",
    )

    assert "最小对（提取）" in report
    assert "提示词来源" not in report


# --------------------------------------------------------------------------- repro command


def test_repro_command_is_short_for_a_default_run():
    command = _repro_command(
        model="qwen3-4b",
        pairs=None,
        pack_path=None,
        out=DEFAULT_REPORT,
        strength=1.0,
        prompts=10,
        max_new_tokens=512,
        batch_size=8,
    )
    assert command == "uv run zhsteer demo --model qwen3-4b"


def test_repro_command_includes_every_nondefault_flag():
    command = _repro_command(
        model="qwen3-4b",
        pairs="my pairs.yaml",
        pack_path=Path("packs/qwen3-4b.pack"),
        out=Path("reports/report.md"),
        strength=0.9,
        prompts=12,
        max_new_tokens=256,
        batch_size=4,
    )
    for fragment in (
        "--pairs 'my pairs.yaml'",
        "--pack packs/qwen3-4b.pack",
        "--out reports/report.md",
        "--strength 0.9",
        "--prompts 12",
        "--max-new-tokens 256",
        "--batch-size 4",
    ):
        assert fragment in command


# --------------------------------------------------------------------------- version


def test_cli_version_prints_the_package_version():
    from zhsteer import __version__

    result = CliRunner().invoke(app, ["--version"])

    assert result.exit_code == 0
    assert result.output.strip() == __version__ == "0.2.0"


# --------------------------------------------------------------------------- bundled pairs sanity


def test_default_pairs_still_have_a_real_held_out_split():
    pairset = load_pairs(PAIRS_PATH)
    assert sum(1 for pair in pairset.pairs if pair.held_out) == 12


def test_bundled_pairs_resolve_from_installed_package(tmp_path):
    """A non-editable install resolves the seed pairs shipped inside the package."""
    import os
    import shutil
    import subprocess
    import sys

    site_packages = tmp_path / "site-packages"
    package_dir = site_packages / "zhsteer"
    shutil.copytree(
        PAIRS_PATH.parents[1] / "src" / "zhsteer",
        package_dir,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    bundled = package_dir / "data" / "seed_pairs.zh.yaml"
    bundled.parent.mkdir(parents=True)
    shutil.copy2(PAIRS_PATH, bundled)

    outside = tmp_path / "run"
    outside.mkdir()
    env = os.environ.copy()
    env["PYTHONPATH"] = str(site_packages)
    result = subprocess.run(
        [
            sys.executable,
            "-c",
            "from zhsteer.cli import _resolve_pairs; print(_resolve_pairs(None))",
        ],
        cwd=outside,
        env=env,
        capture_output=True,
        text=True,
    )

    assert result.returncode == 0, result.stderr
    assert Path(result.stdout.strip()) == bundled.resolve()

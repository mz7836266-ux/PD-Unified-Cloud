"""PD Voice Lab 命令行工具。

用法：
    python -m pdvoice.cli selftest                     # 合成信号自检
    python -m pdvoice.cli demo                         # 生成合成演示并对比
    python -m pdvoice.cli analyze --task reading --audio 录音.wav
    python -m pdvoice.cli batch --task reading --input data/raw --out features.csv
"""
from __future__ import annotations

import argparse
import csv
import importlib
import importlib.metadata
import json
import sys
from pathlib import Path

import numpy as np

from .audio import (
    AudioData,
    AudioError,
    VIDEO_SUFFIXES,
    is_video_filename,
    load_audio_file,
)
from .config import READING_SYLLABLES, TARGET_SR, TASK_ORDER, VERSION, SOFTWARE_NAME
from .report import build_zip_bytes, build_report
from .synthetic import make_demo_files, synth_ddk, synth_reading, synth_vowel
from .tasks import AnalysisParams, VoiceAnalysisError, analyse_audio

TASK_CHOICES = list(TASK_ORDER)


def _configure_stdout() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass


# ---------------------------------------------------------------- 自检
def _check(name: str, condition: bool, detail: str = "") -> bool:
    mark = "✓" if condition else "✗"
    print(f"  {mark} {name}" + (f"  {detail}" if detail else ""))
    return condition


def cmd_selftest(require_ui: bool = False) -> int:
    print(f"{SOFTWARE_NAME} V{VERSION} 合成信号自检")
    ok = True
    sr = TARGET_SR

    if require_ui:
        for module_name, distribution_name in (
            ("numpy", "numpy"),
            ("pandas", "pandas"),
            ("streamlit", "streamlit"),
            ("soundfile", "soundfile"),
            ("imageio_ffmpeg", "imageio-ffmpeg"),
        ):
            try:
                importlib.import_module(module_name)
                version = importlib.metadata.version(distribution_name)
                ok &= _check(f"依赖 {distribution_name}", True, version)
            except Exception as exc:  # noqa: BLE001 - report any broken installation
                ok &= _check(
                    f"依赖 {distribution_name}", False,
                    f"{type(exc).__name__}: {exc}",
                )

    a = synth_vowel(duration_s=5.0, f0_hz=120.0, snr_db=35, seed=1)
    r = analyse_audio(AudioData(a, sr, "synth"), "vowel")
    f0 = r.metrics.get("f0_mean_hz") or 0.0
    ok &= _check("元音基频估计（120 Hz）", abs(f0 - 120.0) < 2.5, f"测得 {f0:.1f} Hz")
    ok &= _check("正常样元音无提示", not r.flags, str([f["metric"] for f in r.flags]))
    ok &= _check("正常样元音质控通过", bool(r.quality["ok"]), ";".join(r.quality["critical"]))

    b = synth_vowel(duration_s=5.0, f0_hz=112.0, jitter_pct=2.6, shimmer_pct=14.0,
                    f0_sd_hz=4.5, tremor_hz=5.0, tremor_depth_pct=2.5, snr_db=20, seed=2)
    rb = analyse_audio(AudioData(b, sr, "synth"), "vowel")
    jn, jp = r.metrics["jitter_local_pct"], rb.metrics["jitter_local_pct"]
    ok &= _check("PD 样元音扰动更高", jp > jn, f"{jn:.2f}% vs {jp:.2f}%")
    hnn, hnp = r.metrics["hnr_db"], rb.metrics["hnr_db"]
    ok &= _check("PD 样元音谐噪比更低", hnp < hnn, f"{hnn:.1f} vs {hnp:.1f} dB")

    o = synth_vowel(duration_s=5.0, f0_hz=120.0, snr_db=35, seed=6)
    ro = analyse_audio(AudioData(o, sr, "synth"), "vowel_o")
    f0_o = ro.metrics.get("f0_mean_hz") or 0.0
    ok &= _check("元音 /o/ 基频估计（120 Hz）", abs(f0_o - 120.0) < 2.5,
                 f"测得 {f0_o:.1f} Hz")
    ok &= _check("元音 /o/ 任务标识与质控", ro.task == "vowel_o" and ro.quality["ok"],
                 ro.task_name)

    i = synth_vowel(duration_s=5.0, f0_hz=220.0, snr_db=35, seed=7)
    ri = analyse_audio(AudioData(i, sr, "synth"), "vowel_i")
    f0_i = ri.metrics.get("f0_mean_hz") or 0.0
    ok &= _check("元音 /i/ 基频估计（220 Hz）", abs(f0_i - 220.0) < 3.0,
                 f"测得 {f0_i:.1f} Hz")
    ok &= _check("元音 /i/ 任务标识与质控", ri.task == "vowel_i" and ri.quality["ok"],
                 ri.task_name)

    x, meta = synth_reading(n_syllables=60, rate_syl_per_s=4.8, f0_sd_hz=12.0, snr_db=30, seed=3)
    rr = analyse_audio(AudioData(x, sr, "synth"), "reading", expected_syllables=60)
    rate = rr.metrics.get("reading_rate_syl_per_s") or 0.0
    ok &= _check("朗读语速估计（4.8 音节/s）", abs(rate - meta["rate_syl_per_s"]) < 0.4,
                 f"测得 {rate:.2f}")
    ok &= _check("停顿检测（2 处长停顿）", rr.metrics["pause_count"] == 2,
                 f"测得 {rr.metrics['pause_count']} 处")
    ok &= _check("音节核估计（60 个）", rr.metrics["nucleus_count"] >= 58,
                 f"测得 {rr.metrics['nucleus_count']} 个")

    d = synth_ddk(n_syllables=50, rate_syl_per_s=5.8, snr_db=30, seed=4)
    dr = analyse_audio(AudioData(d, sr, "synth"), "ddk")
    ddk_rate = dr.metrics.get("ddk_rate_syl_per_s") or 0.0
    ok &= _check("轮替速率估计（5.8 音节/s）", abs(ddk_rate - 5.8) < 0.4, f"测得 {ddk_rate:.2f}")
    ok &= _check("轮替爆发计数（50 个）", dr.metrics["nucleus_count"] >= 48,
                 f"测得 {dr.metrics['nucleus_count']} 个")

    m = synth_vowel(duration_s=12.0, f0_hz=118.0, snr_db=32, seed=5)
    mr = analyse_audio(AudioData(m, sr, "synth"), "mpt")
    ok &= _check("最长发声时间估计（12 s）", 11.0 < mr.metrics["mpt_s"] < 12.5,
                 f"测得 {mr.metrics['mpt_s']:.2f} s")

    silent = np.zeros(int(3.0 * sr), dtype=np.float32)
    try:
        analyse_audio(AudioData(silent, sr, "silence"), "vowel")
        ok &= _check("纯静音被拒绝", False, "未抛出异常")
    except VoiceAnalysisError:
        ok &= _check("纯静音被拒绝", True)

    print("自检完成。" if ok else "自检发现失败项，请检查实现。")
    return 0 if ok else 1


def cmd_depscheck(path: str = "requirements.txt") -> int:
    """Return success only when pinned packages and runtime imports are ready."""
    requirement_path = Path(path)
    if not requirement_path.exists():
        print(f"找不到依赖文件：{requirement_path}")
        return 2

    module_names = {
        "numpy": "numpy",
        "pandas": "pandas",
        "streamlit": "streamlit",
        "soundfile": "soundfile",
        "imageio-ffmpeg": "imageio_ffmpeg",
    }
    ok = True
    for raw_line in requirement_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.split("#", 1)[0].strip()
        if not line:
            continue
        if "==" not in line:
            print(f"依赖未锁定版本：{line}")
            ok = False
            continue
        package, expected = (part.strip() for part in line.split("==", 1))
        try:
            installed = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            print(f"缺少依赖：{package}")
            ok = False
            continue
        if installed != expected:
            print(f"版本不一致：{package} 需要 {expected}，当前 {installed}")
            ok = False
        module_name = module_names.get(package.lower())
        if module_name:
            try:
                importlib.import_module(module_name)
            except Exception as exc:  # noqa: BLE001 - dependency diagnosis
                print(f"无法导入 {module_name}：{type(exc).__name__}: {exc}")
                ok = False
    if ok:
        print("运行依赖完整且版本一致。")
    return 0 if ok else 1


# ---------------------------------------------------------------- 演示
DEMO_TASKS = [("vowel", "持续元音"), ("reading", "朗读"), ("ddk", "轮替"), ("mpt", "最长发声")]
DEMO_KEYS = {
    "vowel": ["f0_median_hz", "jitter_local_pct", "shimmer_local_pct", "hnr_db", "tremor_index"],
    "reading": ["reading_rate_syl_per_s", "pause_ratio", "f0_sd_st", "intensity_sd_db"],
    "ddk": ["ddk_rate_syl_per_s", "ddk_isi_mean_ms", "ddk_isi_cv_pct"],
    "mpt": ["mpt_s", "f0_mean_hz", "intensity_slope_db_per_s"],
}


def cmd_demo(out_dir: str | None = None) -> int:
    from .config import DEMO_DIR

    target = Path(out_dir) if out_dir else DEMO_DIR
    files = make_demo_files(target)
    print(f"合成演示音频已写入 {target}（合成信号，非真实语音）\n")
    for task, label in DEMO_TASKS:
        expected = READING_SYLLABLES if task == "reading" else None
        normal = analyse_audio(
            load_audio_file(files[f"normal_{task}"]), task, expected_syllables=expected
        )
        pd = analyse_audio(
            load_audio_file(files[f"pd_{task}"]), task, expected_syllables=expected
        )
        print(f"===== {label} =====")
        print(f"{'指标':<22}{'正常样':>12}{'PD样':>12}")
        for key in DEMO_KEYS[task]:
            from .config import METRIC_LABELS

            label_cn, unit = METRIC_LABELS.get(key, (key, ""))
            vn = normal.metrics.get(key)
            vp = pd.metrics.get(key)
            fmt = lambda v: f"{v:.3g}" if isinstance(v, (int, float)) else "—"
            print(f"{label_cn:<22}{fmt(vn):>12}{fmt(vp):>12}  {unit}")
        flags_n = [f["name"] for f in normal.flags]
        flags_p = [f["name"] for f in pd.flags]
        print(f"{'测量提示':<22}{('无' if not flags_n else '、'.join(flags_n)):>12}"
              f"{('无' if not flags_p else '、'.join(flags_p)):>12}")
        print()
    print("提示：合成信号只演示算法把已知参数测回来的能力；参考带均为预设工程值，不是诊断界值。")
    return 0


# ---------------------------------------------------------------- 单例
def cmd_analyze(args) -> int:
    audio = load_audio_file(args.audio)
    subject = {"subject_id": args.subject} if args.subject else None
    result = analyse_audio(
        audio, args.task,
        expected_syllables=args.syllables,
        params=AnalysisParams(),
        session=args.session,
        trial=args.trial,
        subject=subject,
    )
    result.params["source_media"] = (
        "video" if is_video_filename(audio.source_name) else "audio"
    )
    report_text = build_report(result, subject)
    if args.out and str(args.out).lower().endswith(".zip"):
        data = build_zip_bytes([result], subject)
        Path(args.out).write_bytes(data)
        print(f"已导出 {args.out}")
    elif args.out and str(args.out).lower().endswith(".json"):
        payload = {
            "subject": result.subject,
            "session": result.session,
            "trial": result.trial,
            "recorded_at": result.recorded_at,
            "task": result.task,
            "metrics": result.metrics,
            "quality": result.quality,
            "flags": result.flags,
            "params": result.params,
            "software_version": result.software_version,
        }
        Path(args.out).write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已导出 {args.out}")
    else:
        print(report_text)
        if args.out:
            Path(args.out).write_text(report_text, encoding="utf-8")
            print(f"报告已保存 {args.out}")
    return 0


# ---------------------------------------------------------------- 批量
AUDIO_SUFFIXES = {
    ".wav", ".mp3", ".m4a", ".ogg", ".flac", ".aac", ".opus", ".wma",
} | VIDEO_SUFFIXES


def cmd_batch(args) -> int:
    input_dir = Path(args.input)
    if not input_dir.is_dir():
        print(f"目录不存在：{input_dir}")
        return 2
    files = sorted(p for p in input_dir.iterdir() if p.suffix.lower() in AUDIO_SUFFIXES)
    if not files:
        print(f"目录下没有音频文件：{input_dir}")
        return 2

    rows: list[dict] = []
    for path in files:
        row = {
            "audio_file": path.name,
            "source_media": "video" if is_video_filename(path.name) else "audio",
        }
        try:
            result = analyse_audio(
                load_audio_file(path), args.task, expected_syllables=args.syllables
            )
            row.update(result.metrics)
            row["quality_ok"] = int(bool(result.quality["ok"]))
            row["flag_count"] = len(result.flags)
            row["error"] = ""
        except (AudioError, VoiceAnalysisError) as exc:
            row["quality_ok"] = 0
            row["flag_count"] = ""
            row["error"] = str(exc)
        rows.append(row)

    keys: list[str] = ["audio_file"]
    for row in rows:
        for key in row:
            if key not in keys:
                keys.append(key)
    with open(args.out, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    ok_count = sum(1 for r in rows if r.get("quality_ok"))
    print(f"完成 {len(rows)} 个文件，质控通过 {ok_count} 个。特征表：{args.out}")
    return 0


# ---------------------------------------------------------------- 入口
def main(argv: list[str] | None = None) -> int:
    _configure_stdout()
    parser = argparse.ArgumentParser(prog="pdvoice", description=f"{SOFTWARE_NAME} 命令行")
    sub = parser.add_subparsers(dest="command", required=True)

    p_selftest = sub.add_parser("selftest", help="合成信号自检")
    p_selftest.add_argument(
        "--ui",
        action="store_true",
        help="同时检查 pandas、Streamlit、soundfile 与 ffmpeg 依赖",
    )
    p_depscheck = sub.add_parser("depscheck", help="检查锁定依赖是否已正确安装")
    p_depscheck.add_argument("--requirements", default="requirements.txt")
    p_demo = sub.add_parser("demo", help="生成合成演示并对比")
    p_demo.add_argument("--out", default=None, help="演示音频输出目录（默认 data/demo）")

    p_analyze = sub.add_parser("analyze", help="分析单个音频文件")
    p_analyze.add_argument("--task", choices=TASK_CHOICES, default="reading")
    p_analyze.add_argument("--audio", required=True,
                           help="音频或视频文件（视频自动提取音轨）")
    p_analyze.add_argument("--syllables", type=int, default=None,
                           help="朗读任务的字数（默认使用内置段落字数）")
    p_analyze.add_argument("--subject", default="", help="受试者编号")
    p_analyze.add_argument("--session", default="s1", choices=["s1", "s2"],
                           help="场次（默认 s1）")
    p_analyze.add_argument("--trial", type=int, default=None,
                           help="旧版持续元音试次编号（1–3）；V0.3.0 起界面每个任务只录 1 次")
    p_analyze.add_argument("--out", default=None, help="导出路径（.txt/.json/.zip）")

    p_batch = sub.add_parser("batch", help="批量分析目录中的音频/视频")
    p_batch.add_argument("--task", choices=TASK_CHOICES, required=True)
    p_batch.add_argument("--input", required=True)
    p_batch.add_argument("--syllables", type=int, default=None)
    p_batch.add_argument("--out", default="features.csv")

    args = parser.parse_args(argv)
    if args.command == "selftest":
        return cmd_selftest(require_ui=args.ui)
    if args.command == "depscheck":
        return cmd_depscheck(args.requirements)
    if args.command == "demo":
        return cmd_demo(args.out)
    if args.command == "analyze":
        return cmd_analyze(args)
    if args.command == "batch":
        return cmd_batch(args)
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())

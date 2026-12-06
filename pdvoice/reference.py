"""指标参考值：文献汇总、规范值与工程预设。

这个模块解决一个现实问题：不同研究、不同软件（Praat / MDVP / 本工具）对
jitter、shimmer、HNR 等指标的定义并不相同，直接把文献界值搬到本工具上会
产生误判。因此这里把参考值分成三类，并在界面/报告中明确标注：

- ``literature``：文献报告的组均值/范围，用于解释方向和量级；
- ``normative``：年龄/性别规范值，只用于同龄同性别比较；
- ``engineering``：本工具任务设计/算法经验带，不是诊断界值；
- ``qc``：录音质量阈值，不达标时指标不可靠；
- ``relative``：没有绝对参考，只能同人同设备纵向比较；
- ``protocol``：任务协议要求（最小时长等）。

所有数值都是“参考”，不是“诊断界值”。正式研究必须用本中心对照数据、
按语言、元音、性别、年龄和设备重新估计。Praat/MDVP 口径的扰动指标与本工具
10 ms 帧级近似不可直接比较，只适合同工具纵向比较。
"""
from __future__ import annotations

from dataclasses import dataclass

from .config import METRIC_LABELS, TASK_ORDER, TASKS, VOWEL_SPECS


@dataclass(frozen=True)
class Citation:
    short: str
    full: str
    url: str


SOURCE_LIBRARY: dict[str, Citation] = {
    "chiaramonte2020": Citation(
        "Chiaramonte 2020（PD 嗓音 Meta 分析）",
        "Chiaramonte R, Bonfiglio M, et al. Acoustic analysis of voice in Parkinson's disease: "
        "a systematic review of voice disability and meta-analysis of studies. Rev Neurol. "
        "2020;70(11):393-405. PMID: 32436206.",
        "https://pubmed.ncbi.nlm.nih.gov/32436206/",
    ),
    "goy2013": Citation(
        "Goy 2013（成人嗓音规范数据）",
        "Goy H, Fernandes DN, Pichora-Fuller MK, van Lieshout P. Normative voice data for "
        "younger and older adults. J Voice. 2013;27(5):545-555. PMID: 23769007.",
        "https://pubmed.ncbi.nlm.nih.gov/23769007/",
    ),
    "skodda2008": Citation(
        "Skodda 2008（PD 朗读语速与停顿）",
        "Skodda S, Schlegel U. Speech rate and rhythm in Parkinson's disease. Mov Disord. "
        "2008;23(7):985-992. PMID: 18383114.",
        "https://pubmed.ncbi.nlm.nih.gov/18383114/",
    ),
    "konstantopoulos2022": Citation(
        "Konstantopoulos 2022（SMR/朗读速率规范值）",
        "Konstantopoulos K, Vogazianos P, Christou Y, Pisinou M. Sequential motion rate and "
        "oral reading rate: normative data for Greek and clinical implications. Logoped "
        "Phoniatr Vocol. 2022;47(3):177-182. PMID: 33730987.",
        "https://pubmed.ncbi.nlm.nih.gov/33730987/",
    ),
    "mpt2024": Citation(
        "MPT 参考值 2024（HAL）",
        "Maximum Phonation Time, s/z and a/z ratio: reference values for Speech-Language "
        "Pathologists. HAL open science, 2024. hal-04630177.",
        "https://hal.science/hal-04630177",
    ),
    "mpt_jstage2011": Citation(
        "MPT 正常值（J-STAGE 2011）",
        "最大発声持続時間の正常値：男性 15 秒以上、女性 10 秒以上（平均：男性約 30 秒、"
        "女性約 20 秒）。J-STAGE, 2011.",
        "https://www.jstage.jst.go.jp/article/cjpt/2011/0/2011_Db0560/_article/-char/ja",
    ),
    "croatian2013": Citation(
        "GOVOR 2013（PD 与对照嗓音质量）",
        "Voice quality in Parkinson's disease and control speakers (jitter, shimmer, HNR). "
        "GOVOR 2013;30(2).",
        "https://fonet.ffzg.unizg.hr/govorscan/GOVOR_UVEZANI/GOVOR-2013-30-2.pdf",
    ),
    "icht2014": Citation(
        "Icht 2014（成人 DDK 规范值）",
        "Icht M, Ben-David BM. Oral-diadochokinesis rates across languages: English and Hebrew "
        "norms. J Commun Disord. 2014;48:27-37. PMID: 24630145.",
        "https://pubmed.ncbi.nlm.nih.gov/24630145/",
    ),
    "portnoy1982": Citation(
        "Portnoy & Aronson 1982（DDK 正常值）",
        "Portnoy RA, Aronson AE. Diadochokinetic syllable rate and regularity in normal and in "
        "spastic and ataxic dysarthric subjects. J Speech Hear Disord. 1982;47(3):324-328. "
        "PMID: 7186569.",
        "https://pubmed.ncbi.nlm.nih.gov/7186569/",
    ),
    "coy2024": Citation(
        "Coy 2024（PD 朗读韵律）",
        "Coy AG, Whitfield JA. Effect of clear speech on acoustic measures of dysprosody in "
        "Parkinson disease for different reading tasks. Int J Speech Lang Pathol. "
        "2024;26(5):714-727. PMID: 37668056.",
        "https://pubmed.ncbi.nlm.nih.gov/37668056/",
    ),
    "byu_stsd": Citation(
        "BYU 朗读 STSD（PD vs 正常对照）",
        "Acoustic variables in the reading task: semitone SD 2.3 (PD) vs 2.7 (neurologically "
        "normal controls). BYU Faculty Publications.",
        "https://scholarsarchive.byu.edu/cgi/viewcontent.cgi?article=2804&context=facpub",
    ),
    "skodda2011": Citation(
        "Skodda 2011（PD 朗读速率）",
        "Skodda S, et al. Speech rate in Parkinson's disease (2011), as summarized in a review "
        "table: PD 5.10 ± 0.57 vs controls 5.26 ± 0.47 syllables/s.",
        "https://comum.rcaap.pt/server/api/core/bitstreams/2754ce62-d471-48bb-9c9d-ceea4c1709e9/content",
    ),
}

KIND_LABELS = {
    "literature": "文献",
    "normative": "规范值",
    "engineering": "工程预设",
    "qc": "质控阈值",
    "relative": "相对比较",
    "protocol": "任务协议",
}


@dataclass(frozen=True)
class ReferenceSpec:
    applies_to: tuple[str, ...]  # 任务键；("all",) 表示全部任务
    display: str                 # 面向受试者/操作者的参考值文本
    note: str = ""               # 适用条件、口径差异、解释限制
    sources: tuple[str, ...] = ()
    kind: str = "engineering"


_ALL = ("all",)
_VOWELS = ("vowel", "vowel_o", "vowel_i")

METRIC_REFERENCES: dict[str, ReferenceSpec] = {
    # ------------------------------------------------------------ 通用/质控
    "duration_s": ReferenceSpec(
        _ALL,
        "按任务：元音 ≥3 s、朗读 ≥8 s、轮替 ≥3 s、MPT ≥2 s",
        "低于最低时长只说明任务未完成够，不是疾病界值。",
        kind="protocol",
    ),
    "task_span_s": ReferenceSpec(
        _ALL,
        "同 duration_s（取有效任务段，不含首尾静音）",
        "任务符合度指标；过短/过长会降低指标可靠性。",
        kind="protocol",
    ),
    "clipping_pct": ReferenceSpec(
        _ALL,
        "<0.5%；>5% 判为不可用",
        "削波会系统性降低 jitter/shimmer 等指标，必须重录。",
        kind="qc",
    ),
    "snr_est_db": ReferenceSpec(
        _ALL,
        "≥15 dB；<8 dB 判为不可用",
        "安静房间建议 ≥20 dB；噪声会抬高抖动、缩短 MPT。",
        kind="qc",
    ),
    "noise_floor_dbfs": ReferenceSpec(
        _ALL,
        "≤ −50 dBFS（安静房间建议）",
        "依赖麦克风增益与设备；只用于同设备质控。",
        kind="qc",
    ),
    "speech_level_dbfs": ReferenceSpec(
        _ALL,
        "约 −30～−12 dBFS；峰值应 > −45 dBFS",
        "dBFS 不是 dB SPL；绝对响度需 94 dB 校准后换算。",
        kind="qc",
    ),
    "peak_dbfs": ReferenceSpec(
        _ALL,
        "> −45 dBFS；建议 < −3 dBFS 防削波",
        "峰值过低提示录音过轻或麦克风被遮挡。",
        kind="qc",
    ),
    "voiced_frame_ratio": ReferenceSpec(
        _ALL,
        "≥0.05（至少检出少量浊音）",
        "低于 0.05 通常不是语音或录音失败。",
        kind="qc",
    ),
    # ------------------------------------------------------------ 基频
    "f0_mean_hz": ReferenceSpec(
        _ALL,
        "成年男约 100–150 Hz；成年女约 180–250 Hz（老年略低）",
        "F0 与性别/年龄强相关；不设病理界值，只做同龄同性别比较。",
        ("goy2013",),
        "normative",
    ),
    "f0_median_hz": ReferenceSpec(
        _ALL,
        "成年男约 100–150 Hz；成年女约 180–250 Hz（老年略低）",
        "比均值更抗倍频错误；解释同 f0_mean_hz。",
        ("goy2013",),
        "normative",
    ),
    "f0_sd_hz": ReferenceSpec(
        ("vowel", "vowel_o", "vowel_i", "reading", "mpt"),
        "持续元音 <3 Hz；朗读/MPT 约 10–40 Hz（随性别、年龄）",
        "Hz 标准差受基频高低影响，跨性别比较应改用半音或 CV。",
        kind="engineering",
    ),
    "f0_cv_pct": ReferenceSpec(
        ("vowel", "vowel_o", "vowel_i", "reading"),
        "持续元音 ≤3%；朗读约 10–25%",
        "持续元音 CV 升高提示发声不稳；朗读受语调和内容影响。",
        kind="engineering",
    ),
    "f0_p5_hz": ReferenceSpec(
        _ALL,
        "与个体 f0_mean/median 一起看（相对）",
        "分位点用于描述音域下缘，没有独立病理界值。",
        kind="relative",
    ),
    "f0_p95_hz": ReferenceSpec(
        _ALL,
        "与个体 f0_mean/median 一起看（相对）",
        "分位点用于描述音域上缘，没有独立病理界值。",
        kind="relative",
    ),
    "f0_range_st": ReferenceSpec(
        ("vowel", "vowel_o", "vowel_i", "reading"),
        "持续元音 ≤2.5 半音；朗读约 3–8 半音",
        "半音跨度比 Hz 跨度更适合跨性别比较；汉语声调会增大朗读跨度。",
        kind="engineering",
    ),
    "f0_sd_st": ReferenceSpec(
        ("reading",),
        "成人朗读约 2.0–4.0 半音；<1.5 提示偏平",
        "汉语声调会抬高 STSD；PD 与对照常重叠，不能单独用于诊断。",
        ("byu_stsd", "coy2024", "goy2013"),
        "literature",
    ),
    # ------------------------------------------------------------ 强度
    "intensity_mean_dbfs": ReferenceSpec(
        _ALL,
        "无绝对参考；需 94 dB/1 kHz 校准后换算 dB SPL",
        "dBFS 取决于麦克风增益、距离、系统 AGC；只能同人同设备纵向比较。",
        kind="relative",
    ),
    "intensity_sd_db": ReferenceSpec(
        ("vowel", "vowel_o", "vowel_i", "reading", "mpt"),
        "持续元音约 0.5–3 dB；朗读约 3–8 dB",
        "朗读响度起伏低提示单音量，但手机 AGC 会压缩动态。",
        kind="engineering",
    ),
    "intensity_range_db": ReferenceSpec(
        ("vowel", "vowel_o", "vowel_i", "reading"),
        "持续元音约 2–6 dB；朗读约 6–20 dB",
        "5–95% 分位跨度；受句重音与录音距离影响。",
        kind="engineering",
    ),
    "intensity_slope_db_per_s": ReferenceSpec(
        ("mpt",),
        "约 −1.0～0.5 dB/s；负值越大提示发声衰减越快",
        "探索性指标；受呼吸方式、起始响度和设备 AGC 影响。",
        kind="engineering",
    ),
    # ------------------------------------------------------------ 持续元音扰动
    "jitter_local_pct": ReferenceSpec(
        _VOWELS,
        "成人 ≤1.0–1.5%；PD 常见 1–3%（Praat/MDVP 口径）",
        "本工具是 10 ms 帧级近似，数值通常低于 Praat；不能直接套用文献界值，"
        "只适合同工具纵向比较。",
        ("goy2013", "chiaramonte2020", "croatian2013"),
        "literature",
    ),
    "shimmer_local_pct": ReferenceSpec(
        _VOWELS,
        "成人 ≤3–4%；PD 常见 3–8%（Praat/MDVP 口径）",
        "本工具为帧级幅度扰动，口径与 Praat shimmer 不同；只作同工具比较。",
        ("goy2013", "chiaramonte2020", "croatian2013"),
        "literature",
    ),
    "hnr_db": ReferenceSpec(
        _VOWELS,
        "成人 ≥15–20 dB；PD 常见 10–18 dB",
        "本工具由 YIN 非周期度换算，不能与 Praat HNR 直接比较；低值提示噪声成分多。",
        ("goy2013", "chiaramonte2020", "croatian2013"),
        "literature",
    ),
    "tremor_index": ReferenceSpec(
        _VOWELS,
        "0–0.55（探索性）；无公认界值",
        "3–8 Hz 音调调制占比；本工具在干净合成信号上约 0.25，"
        "明显颤动时升高；可能受颤音、抖动和录音噪声影响，仅作研究探索。",
        kind="engineering",
    ),
    "phonation_ratio": ReferenceSpec(
        _VOWELS,
        "≥0.60（持续发声段占整段录音）",
        "过低提示起止静音长或发声不连续；不是疾病指标。",
        kind="engineering",
    ),
    "voiced_duration_s": ReferenceSpec(
        _VOWELS,
        "≥3 s",
        "任务协议要求；过短时 jitter/shimmer 不可靠。",
        kind="protocol",
    ),
    # ------------------------------------------------------------ 朗读
    "reading_rate_syl_per_s": ReferenceSpec(
        ("reading",),
        "成人约 4.2–5.3 音节/s（德/英研究）；中文可约 4–6",
        "汉语音节结构与声调不同，必须用本中心同语言对照；PD 与对照可重叠。",
        ("skodda2008", "konstantopoulos2022", "skodda2011"),
        "literature",
    ),
    "reading_rate_syl_per_min": ReferenceSpec(
        ("reading",),
        "约 250–320 音节/min",
        "由音节/s 换算；只作快速核对。",
        kind="engineering",
    ),
    "articulation_rate_syl_per_s": ReferenceSpec(
        ("reading",),
        "约 4.5–7.0 音节/s（不含停顿时）",
        "工程参考；受段落难度、方言和个人语速影响。",
        kind="engineering",
    ),
    "pause_ratio": ReferenceSpec(
        ("reading",),
        "≤0.30（30%）；老年人可略高",
        "朗读段落与标点影响大；PD 可升高，也可因抢读而降低。30% 为工程参考，"
        "方向有文献支持但无统一界值。",
        ("skodda2008",),
        "engineering",
    ),
    "pause_count": ReferenceSpec(
        ("reading",),
        "99 字段落约 3–15 次",
        "工程参考；与标点、换气和段落难度有关，不设病理界值。",
        kind="engineering",
    ),
    "pause_total_s": ReferenceSpec(
        ("reading",),
        "99 字段落约 2–10 s",
        "工程参考；需结合 pause_ratio 与语速一起解释。",
        kind="engineering",
    ),
    "pause_mean_s": ReferenceSpec(
        ("reading",),
        "约 0.2–0.6 s",
        "工程参考；句末停顿可更长。",
        kind="engineering",
    ),
    "pause_max_s": ReferenceSpec(
        ("reading",),
        "<1.5 s（句末/换气可更长）",
        "工程参考；单次长停顿可能是换气、咳嗽或环境噪声。",
        kind="engineering",
    ),
    "speech_duration_s": ReferenceSpec(
        ("reading",),
        "99 字段落约 15–25 s",
        "工程参考；取决于语速与停顿。",
        kind="engineering",
    ),
    "speech_segment_count": ReferenceSpec(
        ("reading",),
        "99 字段落约 5–20 段",
        "工程参考；VAD 参数和背景噪声会改变段数。",
        kind="engineering",
    ),
    # ------------------------------------------------------------ 音节核
    "nucleus_count": ReferenceSpec(
        ("reading", "ddk"),
        "朗读接近字数（99 字约 80–105 个能量峰）；DDK ≥8 个",
        "能量峰受元音开口度、辅音强度和录音增益影响，只作任务符合度交叉核对。",
        kind="engineering",
    ),
    "nucleus_rate_syl_per_s": ReferenceSpec(
        ("reading",),
        "与朗读语速接近（±20% 以内）",
        "交叉核对指标；偏差大时提示自动切分或任务执行有问题。",
        kind="engineering",
    ),
    # ------------------------------------------------------------ 轮替
    "ddk_rate_syl_per_s": ReferenceSpec(
        ("ddk",),
        "成人 /pa/ 约 6.4、/ta/ 6.1、/ka/ 5.7 音节/s；/pa-ta-ka/ 约 5–7；"
        "PD 常见 3.5–5",
        "任务要求、语言、年龄影响很大；应与构音清晰度一起解释。",
        ("portnoy1982", "icht2014", "konstantopoulos2022"),
        "literature",
    ),
    "ddk_isi_mean_ms": ReferenceSpec(
        ("ddk",),
        "约 150–180 ms（对应 5.5–6.5 音节/s）",
        "间期均值与速率互为倒数；只作补充描述。",
        kind="engineering",
    ),
    "ddk_isi_sd_ms": ReferenceSpec(
        ("ddk",),
        "≤35 ms",
        "工程参考；爆发检测不稳定时该值不可靠。",
        kind="engineering",
    ),
    "ddk_isi_cv_pct": ReferenceSpec(
        ("ddk",),
        "≤20%",
        "工程参考；PD 节律不稳时可升高，但无统一界值。",
        kind="engineering",
    ),
    "ddk_amplitude_cv_pct": ReferenceSpec(
        ("ddk",),
        "≤30%",
        "工程参考；受辅音类型、麦克风距离和 AGC 影响。",
        kind="engineering",
    ),
    # ------------------------------------------------------------ 最长发声
    "mpt_s": ReferenceSpec(
        ("mpt",),
        "男 ≥15 s；女 ≥10 s；成人均值男约 20–30 s、女约 15–20 s",
        "随年龄、肺功能、发声方法变化；本工具只做 1 次，不能替代肺功能检查。",
        ("mpt2024", "mpt_jstage2011"),
        "literature",
    ),
}


def _applies_text(spec: ReferenceSpec) -> str:
    if "all" in spec.applies_to:
        return "全部任务"
    labels = []
    for task in TASK_ORDER:
        if task in spec.applies_to:
            labels.append(TASKS[task].short_name)
    return "、".join(labels)


def reference_for(
    task: str,
    key: str,
    sex: str | None = None,
) -> tuple[str, str, tuple[str, ...], str]:
    """返回 (参考值文本, 说明, 来源键, 类型)。

    ``sex`` 为界面填写的“男/女”时，基频与 MPT 给出性别特异参考；未填写时给
    男女并列范围。
    """
    spec = METRIC_REFERENCES.get(key)
    if spec is None:
        return ("—", "未设参考值", (), "none")

    display = spec.display
    if key in ("f0_mean_hz", "f0_median_hz"):
        if sex == "男":
            display = "约 100–150 Hz（成年男性，老年略低；同龄比较）"
        elif sex == "女":
            display = "约 180–250 Hz（成年女性，老年略低；同龄比较）"
    elif key == "mpt_s":
        if sex == "男":
            display = "≥15 s（成年男性；均值约 20–30 s）"
        elif sex == "女":
            display = "≥10 s（成年女性；均值约 15–20 s）"
    return display, spec.note, spec.sources, spec.kind


def reference_rows(task: str | None = None) -> list[dict]:
    """生成可直接展示/写文档的参考值表。

    ``task`` 为任务键时只保留适用于该任务的指标；None 返回全部。
    """
    rows: list[dict] = []
    for key, spec in METRIC_REFERENCES.items():
        if task is not None and "all" not in spec.applies_to and task not in spec.applies_to:
            continue
        label, unit = METRIC_LABELS.get(key, (key, ""))
        rows.append({
            "metric": key,
            "label": label,
            "unit": unit,
            "applies_to": _applies_text(spec),
            "reference": spec.display,
            "note": spec.note,
            "kind": KIND_LABELS.get(spec.kind, spec.kind),
            "sources": "；".join(
                SOURCE_LIBRARY[source].short for source in spec.sources
                if source in SOURCE_LIBRARY
            ),
        })
    return rows


def citation_lines(source_keys) -> list[str]:
    """把来源键转换成“短名：完整引用 + URL”的文本行。"""
    lines: list[str] = []
    for key in source_keys:
        citation = SOURCE_LIBRARY.get(key)
        if citation is None:
            continue
        lines.append(f"{citation.short}：{citation.full} {citation.url}")
    return lines

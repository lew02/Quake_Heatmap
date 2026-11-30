# -*- coding: utf-8 -*-
"""
station_io.py
-------------
读取 “每个台站一个 xml + 一个(或多个) mseed” 的加速度数据文件夹，
或"指定 XML 模式"：一个 StationXML 描述所有台站（station_xml 参数），文件夹里只放 mseed，
并计算每个台站的 RMS / PGA(峰值加速度) / 主频 / 1s、10s 最大 RMS / PGV(峰值速度) / 仪器烈度 等指标。

文件配对、台站元数据读取部分沿用用户给出的参考代码（scan_folder /
station_key_from_stem / read_channel_info / guess_units_from_code），
仅做了少量健壮性上的小修补。

指标计算借鉴 NTK computePSD：按整点时窗在频域去仪器响应（每个通道只算一次频响），
功率谱做倍频程平滑；每个时窗的结果单独缓存，数据追加后只算新增/变化的时窗。
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from dataclasses import dataclass, field
from pathlib import Path

import warnings as warnings_mod
import zlib

import numpy as np
from obspy import read, Stream, UTCDateTime
from obspy import read_inventory
from obspy.signal.invsim import cosine_sac_taper, invert_spectrum
from scipy.fft import next_fast_len
from scipy.signal import welch, detrend, iirfilter, zpk2sos, sosfreqz

class Cancelled(RuntimeError):
    """任务被用户终止（网页"终止"按钮）。抓取、计算各阶段在安全点检查终止标志后抛出。"""


# ---------------------------------------------------------------- 文件配对
# (以下两个函数基本就是用户提供的参考代码，原样保留)

def _file_date(stem: str, path: Path) -> str:
    """
    文件所属日期(YYYYMMDD)：优先取文件名开头的 8 位日期（20260901.JS.CZ -> 20260901），
    没有就用文件修改时间的日期兜底。
    """
    head = stem.split(".")[0]
    if len(head) == 8 and head.isdigit():
        return head
    return datetime.fromtimestamp(path.stat().st_mtime).strftime("%Y%m%d")


def _has_date_prefix(stem: str) -> bool:
    head = stem.split(".")[0]
    return len(head) == 8 and head.isdigit()


def _collect_dated(root: Path, recursive: bool):
    """扫描文件夹，返回 ({台站键: [(日期, mseed路径), ...]}, {台站键: [(日期, xml路径), ...]})。"""
    pattern = "**/*" if recursive else "*"
    by_stem: dict[str, dict] = defaultdict(lambda: {"xml": None, "mseed": []})
    for p in sorted(root.glob(pattern)):
        if not p.is_file():
            continue
        suffix = p.suffix.lower()
        if suffix in (".mseed", ".seed", ".msd"):
            by_stem[p.stem]["mseed"].append(p)
        elif suffix == ".xml":
            by_stem[p.stem]["xml"] = p

    # 把 20260831.JS.CZ / 20260901.JS.CZ 这类多日期文件按台站归并，并记下每个文件的日期
    dated_mseed: dict[str, list] = defaultdict(list)     # key -> [(日期, 路径), ...]
    dated_xml: dict[str, list] = defaultdict(list)
    for stem, entry in by_stem.items():
        if not entry["mseed"] and not entry["xml"]:
            continue
        key = station_key_from_stem(stem)
        for f in entry["mseed"]:
            dated_mseed[key].append((_file_date(stem, f), f))
        if entry["xml"]:
            dated_xml[key].append((_file_date(stem, entry["xml"]), entry["xml"]))
    return dated_mseed, dated_xml


def resolve_station_xml(station_xml) -> Path | None:
    """规范化"指定 XML"参数：None/空 -> None；文件不存在时报错（不静默退回各台站自己的 xml）。"""
    if not station_xml:
        return None
    p = Path(station_xml).expanduser().resolve()
    if not p.is_file():
        raise FileNotFoundError(f"指定的 StationXML 不存在: {p}")
    return p


def _drop_master(dated_xml: dict, master: Path | None) -> None:
    """指定 XML 放在数据文件夹里时，别把它当成一个叫 "stations" 之类的台站自己的 xml。"""
    if master is None:
        return
    for key in list(dated_xml):
        dated_xml[key] = [(d, f) for d, f in dated_xml[key] if Path(f).resolve() != master]
        if not dated_xml[key]:
            del dated_xml[key]


def _pick_xml(key: str, own: Path | None, master: Path | None, master_keys: set) -> Path | None:
    """指定 XML 里有这个台站就用它，否则退回该台站自己的 xml（可能为 None）。"""
    return master if master is not None and key in master_keys else own


def scan_folder(root: Path, recursive: bool = True, latest_only: bool = True,
                station_xml: Path | str | None = None) -> dict[str, dict]:
    """
    把文件夹扫成 {台站键: {'xml': Path, 'mseed': [Path, ...], 'skipped': [Path, ...]}}。

    latest_only=True（默认）：同一台站有多个日期的文件时，只保留最新日期的文件，
    更早日期的文件放进 'skipped'（不参与计算，也不计入缓存指纹）。
    同一日期下的多个文件仍然全部保留。
    station_xml：指定 XML 模式，见 scan_folder_days。
    """
    master = resolve_station_xml(station_xml)
    master_keys = inventory_station_keys(master) if master else set()
    dated_mseed, dated_xml = _collect_dated(Path(root), recursive)
    _drop_master(dated_xml, master)
    stations: dict[str, dict] = {}
    for key, files in dated_mseed.items():
        latest = max(d for d, _ in files) if latest_only else None
        keep = [f for d, f in files if latest is None or d == latest]
        skipped = [f for d, f in files if latest is not None and d != latest]
        # XML 优先用与最新数据同一天的那份，没有就用扫到的第一份（与以前的行为一致）
        xmls = dated_xml.get(key, [])
        xml = next((f for d, f in xmls if latest is not None and d == latest), None)
        if xml is None and xmls:
            xml = xmls[0][1]
        stations[key] = {"xml": _pick_xml(key, xml, master, master_keys), "mseed": keep, "skipped": skipped}
    return stations


def scan_folder_days(root: Path, recursive: bool = True,
                     station_xml: Path | str | None = None) -> dict[str, dict]:
    """
    按"台站 × 文件日期"扫描：{"20260831|JS.CZ": {'key', 'date', 'dated', 'xml', 'mseed', 'skipped'}}。
    每个文件日单独计算、单独缓存，渲染时再按所选时间区间把各日的小时时窗拼起来。
    date 为文件名开头的 8 位日期（fetcher 按北京日期命名）；dated=False 表示文件名里没有日期、
    date 是修改时间兜底的，这类文件不按日期筛选（任何时间区间都会读取）。
    XML 优先用同一天的那份，没有就用该台站最新的一份。
    station_xml（指定 XML 模式）：给出时，凡是在这个 XML 里的台站都用它（坐标 + 仪器响应），
    文件夹里各台站自己的 xml 被忽略；不在其中的台站仍按上面的规则用自己的 xml。
    """
    master = resolve_station_xml(station_xml)
    master_keys = inventory_station_keys(master) if master else set()
    dated_mseed, dated_xml = _collect_dated(Path(root), recursive)
    _drop_master(dated_xml, master)
    out: dict[str, dict] = {}
    for key, files in dated_mseed.items():
        xmls = sorted(dated_xml.get(key, []), key=lambda t: t[0])
        by_day: dict[str, list] = defaultdict(list)
        for d, f in files:
            by_day[d].append(f)
        for d, fs in sorted(by_day.items()):
            xml = next((f for dd, f in xmls if dd == d), None) or (xmls[-1][1] if xmls else None)
            xml = _pick_xml(key, xml, master, master_keys)
            out[f"{d}|{key}"] = {"key": key, "date": d, "dated": all(_has_date_prefix(f.stem) for f in fs),
                                 "xml": xml, "mseed": sorted(fs), "skipped": []}
    return out


DAY_TZ_HOURS = 8     # 文件日期按北京时间（与 fetcher 的 file_day_tz_hours 一致）


def day_range_utc(date: str) -> tuple[float, float]:
    """文件日期 YYYYMMDD（北京日）-> 该日在 UTC 下的 [起, 止) 时间戳。"""
    t0 = UTCDateTime(f"{date[:4]}-{date[4:6]}-{date[6:8]}T00:00:00") - DAY_TZ_HOURS * 3600
    return float(t0.timestamp), float(t0.timestamp) + 86400.0


def window_hour(rec: dict) -> int:
    """时窗记录所属的整点编号（UTC 小时序号）。"""
    return int(np.floor(rec["t0"] / WINDOW_S + 1e-9))


def station_key_from_stem(stem: str) -> str:
    """20260831.JS.CZ -> JS.CZ；JS.CZ -> JS.CZ；其它原样返回。"""
    parts = stem.split(".")
    if len(parts) >= 3 and parts[0].isdigit() and len(parts[0]) == 8:
        return ".".join(parts[1:])
    return stem


# ---------------------------------------------------------------- 台站元数据
# (以下两个函数同样基本是参考代码原样保留)

_INV_CACHE: dict = {}      # (路径, 修改时间, 大小) -> Inventory；指定 XML 可能很大，同一进程里只解析一次


def load_inventory(xml_path: Path):
    """读 StationXML（带缓存：文件没变就复用上次解析的结果，调用方不要修改返回的对象）。"""
    xml_path = Path(xml_path)
    st = xml_path.stat()
    key = (str(xml_path.resolve()), st.st_mtime, st.st_size)
    inv = _INV_CACHE.get(key)
    if inv is None:
        inv = read_inventory(str(xml_path))
        _bounded_put(_INV_CACHE, key, inv, 4)
    return inv


def inventory_station_keys(xml_path: Path, accel_only: bool = False) -> set[str]:
    """XML 里的台站键集合 {"JS.CZ", ...}；accel_only=True 时只要有加速度通道的台站。"""
    out = set()
    for net in load_inventory(xml_path):
        for sta in net:
            if accel_only and not any(_is_accel_units(ch) for ch in sta):
                continue
            out.add(f"{net.code}.{sta.code}")
    return out


def _is_accel_units(ch) -> bool:
    sens = ch.response.instrument_sensitivity if ch.response else None
    return bool(sens and sens.input_units and "M/S**2" in sens.input_units.upper())


def read_channel_info(xml_path: Path | None, station_key: str | None = None) -> tuple[dict, dict]:
    """
    返回 ({通道id: {...}}, {台站键: {...}}) 两张表。
    station_key（如 "JS.CZ"）：只取这个台站的信息——指定 XML 模式下一个文件里有很多台站，
    只保留本台站的子集，频响计算和通道筛选都更快。
    """
    if xml_path is None:
        return {}, {}
    inv = load_inventory(xml_path)
    if station_key:
        parts = station_key.split(".")
        if len(parts) >= 2:
            sub = inv.select(network=parts[0], station=parts[1])
            if len(sub.networks):        # 文件名与 XML 里的台站码对不上时，仍用整份 XML（与以前一致）
                inv = sub
    chan: dict[str, dict] = {}
    sta_info: dict[str, dict] = {}
    for net in inv:
        for sta in net:
            sid = f"{net.code}.{sta.code}"
            sta_info[sid] = {
                "network": net.code,
                "station": sta.code,
                "network_desc": net.description or "",
                "site": sta.site.name if sta.site else None,
                "lat": sta.latitude,
                "lon": sta.longitude,
                "elev": sta.elevation,
            }
            for ch in sta:
                sid_ch = f"{net.code}.{sta.code}.{ch.location_code}.{ch.code}"
                sens = ch.response.instrument_sensitivity if ch.response else None
                chan[sid_ch] = {
                    "lat": ch.latitude if ch.latitude is not None else sta.latitude,
                    "lon": ch.longitude if ch.longitude is not None else sta.longitude,
                    "elev": ch.elevation,
                    "azimuth": ch.azimuth,
                    "dip": ch.dip,
                    "sample_rate": ch.sample_rate,
                    "sensor": ch.sensor.type if ch.sensor else None,
                    "units": sens.input_units if sens else None,
                    "sensitivity": sens.value if sens else None,
                    "sens_freq": sens.frequency if sens else None,
                    "start": str(ch.start_date) if ch.start_date else None,
                    "end": str(ch.end_date) if ch.end_date else None,
                    "inventory": inv,  # 保留完整 inventory，供计算仪器频响使用
                }
    return chan, sta_info


def guess_units_from_code(code: str) -> str:
    """没有 XML 时靠 SEED 通道命名兜底：HN*/BN*/EN*=加速度，其它按速度处理。"""
    return "M/S**2" if code[:2] in ("HN", "BN", "EN") else "M/S"


# ---------------------------------------------------------------- 指标计算结果


@dataclass
class StationMetrics:
    key: str                 # 台站键，如 "JS.CZ"
    network: str
    station: str
    lat: float
    lon: float
    n_components: int        # 参与合成的分量数 (1~3)
    channels_used: list      # 实际用到的通道号，如 ["HNZ","HNN","HNE"]
    sampling_rate: float
    units: str                # 换算后使用的物理单位说明
    duration_s: float
    pga_gal: float             # 峰值加速度合成值，units 为 m/s**2 时单位是 gal (cm/s^2)，否则是未标定的原始值
    rms_gal: float              # RMS 加速度合成值，单位同 pga_gal
    dominant_freq_hz: float     # 主频，单位 Hz
    warnings: list = field(default_factory=list)
    pga_time: str | None = None   # PGA 出现的时刻（UTC），便于核查单站冲击
    n_windows: int = 0            # 参与统计的时窗数
    psd_db: list | None = None    # 各时窗加速度功率谱按 FREQ_AGG 汇总，dB（相对 1 (m/s²)²/Hz），频率见 psd_freqs()
    rms1s_gal: float = float("nan")    # 1 s 滑动窗 RMS 的最大值（三分量合成），单位同 pga_gal
    rms10s_gal: float = float("nan")   # 10 s 滑动窗 RMS 的最大值
    pgv_mms: float = float("nan")      # 峰值速度 PGV（0.1–10 Hz，三分量合成），mm/s；未标定台站为 nan
    pga_eq_gal: float = float("nan")   # 0.1–10 Hz 带通后的合成 PGA（仪器烈度用），gal
    intensity: float = float("nan")    # 仪器地震烈度 I_I（GB/T 17742-2020 附录 A），1.0~12.0
    rms1s_time: str | None = None      # 对应滑窗的起始时刻（UTC）
    rms10s_time: str | None = None
    pgv_time: str | None = None


def _group_by_component(st: Stream):
    """按通道末位字母(方向)分组：Z / N,1 / E,2 / 其它。"""
    groups = {"Z": [], "H1": [], "H2": [], "OTHER": []}
    for tr in st:
        comp = tr.stats.channel[-1].upper()
        if comp == "Z":
            groups["Z"].append(tr)
        elif comp in ("N", "1"):
            groups["H1"].append(tr)
        elif comp in ("E", "2"):
            groups["H2"].append(tr)
        else:
            groups["OTHER"].append(tr)
    return groups


# ---------------------------------------------------------------- 算法参数
# 指标算法版本号。改动算法后加 1：cache_store 会把它算进缓存指纹，
# 旧版本算出的缓存因此自动失效、重新计算，不会继续显示旧的错误结果。
METRICS_VERSION = 6   # 4: 分时窗 + 频域去响应 + 倍频程平滑主频（借鉴 NTK computePSD）
                      # 5: 新增 1s/10s 滑窗最大 RMS、PGV；右侧借用段靠近时窗的一段不再 taper
                      # 6: PGV 改为 GB/T 17742 的 0.1–10 Hz 带通；新增仪器烈度

# 时窗长度(秒)：按 UTC 整点对齐（北京时间整点同样对齐）。每个时窗单独去响应、单独缓存，
# 数据追加后只需计算新增/变化的时窗
WINDOW_S = 3600.0
# 时窗两侧借用相邻数据的长度(秒)：去趋势、去响应、滤波的过渡段落在借来的数据上，
# 时窗内的真实数据不会被 taper 压低
MARGIN_S = 60.0
# 数据真正的起止处（文件头尾、空档两侧）没有相邻数据可借，退回到在数据上做最长这么多秒的 taper
TAPER_MAX_S = 60.0
# 按空档切开后，短于这个时长(秒)的碎片直接丢弃：0.1Hz 的高通对更短的数据没有意义
MIN_SEGMENT_S = 10.0
# 去响应的预滤波（上两个角频率还受采样率限制）与水位，和以前 remove_response 的参数相同
PRE_FILT = (0.05, 0.1, 40.0, 45.0)
WATER_LEVEL = 60.0
# 功率谱：Welch 子窗约 160 s（取 2 的幂个样点），50% 重叠；再做 1/2 倍频程平滑、
# 每 1/8 倍频程取一个点（与 NTK computePSD 的默认设置一致）
WELCH_SEG_S = 160.0
OCTAVE_WIDTH = 0.5
OCTAVE_SHIFT = 0.125
# 主频 = 各时窗功率谱汇总后的峰值频率。汇总方式：
#   "mean"   按能量平均（默认）：与以前"整段数据的 Welch 平均谱"定义相同，白天的人为振动权重更大；
#   "median" 逐频点取中位数（McNamara 法的思路）：不受个别时窗里的冲击、干扰影响，
#            但一天中多数时段（如夜间）以地脉动为主的台站，主频会落到 0.1~0.4 Hz。
FREQ_AGG = "mean"
# 主频只在这个频段里找峰值；None = 整个带通频段。例如只关心人为振动时可设为 (1.0, 30.0)
FREQ_BAND = None
# 参与主频统计的时窗至少要有这么多数据（占时窗长度的比例）；都不够时全部时窗参与
FULL_WINDOW_FRAC = 0.5
# 滑窗最大 RMS 的窗长(秒)（借鉴 PrefabCompMonitor Analysis.cpp 的 calculate_max_window_rms，
# 1 s 即 ISO 2631-1 MTVV 的积分时间）。三分量平方和在长度 L 的窗内求均值再开方，取全时段最大值。
# 滑窗按起点归属到所在的小时时窗，可以伸进右侧借用段（下一小时的数据），因此跨整点的滑窗不会漏算；
# 为此右侧借用段靠近时窗的 max(RMS_WINDOWS_S) 秒不做 taper。数据空档两侧的滑窗不跨空档。
RMS_WINDOWS_S = (1.0, 10.0)
# 地震动参数（PGV、仪器烈度）的处理频带，按 GB/T 17742-2020《中国地震烈度表》附录 A
# （JJG(地震) 003—2024 附录 B.3.3）："加速度和速度数据记录的每个方向均应进行 0.1 Hz~10 Hz 带通滤波"。
# 实现：与主带通相同的 4 阶 Butterworth 零相位滤波（带外衰减 >12 dB/oct 的要求满足；规程"宜"用最小相位
# 滤波器，零相位与之相比峰值略有差别）。速度在去响应的频域里除以 iω 得到，与加速度共用同一次 FFT，
# 没有时域累加积分的漂移。注意：不再另加高通，平静时段 0.1~0.3 Hz 的海洋脉动会在 PGV 里占较大比重。
SEISMIC_BAND = (0.1, 10.0)


def metrics_signature() -> str:
    """指标算法版本 + 会影响结果的参数；计入缓存指纹，任何一项改动都会让旧缓存失效。"""
    return f"{METRICS_VERSION}|{tuple(RMS_WINDOWS_S)}|{tuple(SEISMIC_BAND)}"


def instrumental_intensity(pga_ms2: float, pgv_ms: float) -> float:
    """
    仪器测定的地震烈度 I_I（GB/T 17742-2020 附录 A；JJG(地震) 003—2024 式 B.5~B.7）：
        I_A = 3.17·lg(PGA) + 6.59        PGA 单位 m/s²
        I_V = 3.00·lg(PGV) + 9.77        PGV 单位 m/s
        I_A ≥ 6.0 且 I_V ≥ 6.0 时 I_I = I_V，否则 I_I = (I_A + I_V) / 2；
        保留一位小数，小于 1.0 取 1.0，大于 12.0 取 12.0。
    PGA、PGV 均为 0.1–10 Hz 带通后三分量合成记录的最大值。任一值无效时返回 nan。
    """
    if not (np.isfinite(pga_ms2) and np.isfinite(pgv_ms) and pga_ms2 > 0 and pgv_ms > 0):
        return float("nan")
    ia = 3.17 * np.log10(pga_ms2) + 6.59
    iv = 3.00 * np.log10(pgv_ms) + 9.77
    ii = iv if (ia >= 6.0 and iv >= 6.0) else (ia + iv) / 2.0
    return round(float(min(max(ii, 1.0), 12.0)), 1)


def _channel_id(tr) -> str:
    return f"{tr.stats.network}.{tr.stats.station}.{tr.stats.location}.{tr.stats.channel}"


def _looks_like_accel(chan_code: str, meta: dict | None) -> bool:
    """只保留"看起来像加速度"的通道：优先看 XML 里的输入单位，没有就按通道命名猜。"""
    if meta and meta.get("units"):
        return "M/S**2" in meta["units"].upper()
    return guess_units_from_code(chan_code) == "M/S**2"


def _split_into_sections(traces: list) -> list[list]:
    """
    把已经按空档切开的连续片段，按时间重叠归成"区段"：同一时段内各分量(Z/N/E)的
    记录属于同一个区段；两个区段之间是真实的数据空档（例如隔天的两个文件）。
    """
    traces = sorted(traces, key=lambda t: t.stats.starttime)
    sections: list[list] = []
    cur_end = None
    for tr in traces:
        if sections and cur_end is not None and tr.stats.starttime <= cur_end:
            sections[-1].append(tr)
            cur_end = max(cur_end, tr.stats.endtime)
        else:
            sections.append([tr])
            cur_end = tr.stats.endtime
    return sections


def psd_freqs(bandpass=(0.1, 30.0)) -> np.ndarray:
    """功率谱输出的频率点：从带通下限起每 1/8 倍频程一个，直到带通上限。"""
    fmin, fmax = bandpass if bandpass else (0.1, 30.0)
    n = int(np.floor(np.log2(fmax / fmin) / OCTAVE_SHIFT + 1e-9)) + 1
    return fmin * 2.0 ** (np.arange(n) * OCTAVE_SHIFT)


def _octave_smooth(f: np.ndarray, p: np.ndarray, centers: np.ndarray) -> np.ndarray:
    """以每个中心频率为中心、宽 OCTAVE_WIDTH 倍频程的窗口内求功率谱均值（窗口内无频点时为 nan）。"""
    half = 2.0 ** (OCTAVE_WIDTH / 2)
    lo = np.searchsorted(f, centers / half, side="left")
    hi = np.searchsorted(f, centers * half, side="right")
    cs = np.concatenate([[0.0], np.cumsum(p)])
    cnt = hi - lo
    out = np.full(centers.size, np.nan)
    ok = cnt > 0
    out[ok] = (cs[hi[ok]] - cs[lo[ok]]) / cnt[ok]
    return out


def _nfft_for(fs: float) -> int:
    """时窗(含两侧借用段)对应的固定 FFT 长度：同一通道的所有时窗共用一份频响。"""
    n = int(np.ceil((WINDOW_S + 2 * MARGIN_S) * fs)) + 2
    nf = next_fast_len(n, real=True)
    while nf % 2:
        nf = next_fast_len(nf + 1, real=True)
    return nf


def _bandpass_sos(bandpass, fs):
    """与 obspy Trace.filter('bandpass', corners=4) 相同的 Butterworth 设计。"""
    fe = 0.5 * fs
    low, high = bandpass[0] / fe, bandpass[1] / fe
    if high - 1.0 > -1e-6:
        z, p, k = iirfilter(4, low, btype="highpass", ftype="butter", output="zpk")
    else:
        z, p, k = iirfilter(4, [low, high], btype="band", ftype="butter", output="zpk")
    return zpk2sos(z, p, k)


_VEL_CACHE: dict = {}


def _velocity_factor(fs: float, nfft: int) -> np.ndarray:
    """加速度频谱 → 速度频谱的乘子 1/(iω)（直流置零；带通已在传递函数里）。"""
    key = (fs, nfft)
    g = _VEL_CACHE.get(key)
    if g is None:
        freqs = np.linspace(0.0, fs / 2.0, nfft // 2 + 1)
        g = np.zeros(freqs.size, dtype=complex)
        g[1:] = 1.0 / (2j * np.pi * freqs[1:])
        g[-1] = 0.0                 # 奈奎斯特频点除以 iω 后是纯虚数，实信号无法表示，直接置零
        _VEL_CACHE[key] = g
    return g


def _max_window_rms(cs: np.ndarray, n_start: int, L: int):
    """
    滑动窗 RMS 的最大值。cs 为合成平方序列的累加和（首元素 0），窗长 L 个样点，
    起点限于 [0, n_start)。用累加和相减求每个窗的平方和（O(n)，不像"加新减旧"那样累积误差）。
    返回 (最大 RMS, 起点下标)；样点不足一个窗时返回 (None, None)。
    """
    m = min(n_start, cs.size - L)
    if L < 1 or m < 1:
        return None, None
    s = cs[L:L + m] - cs[:m]
    i = int(np.argmax(s))
    return float(np.sqrt(max(float(s[i]), 0.0) / L)), i


# 频响缓存：仪器响应（evalresp，最耗时）每个通道只算一次，再分别乘以主带通、地震动频带的 |H|²。
# 缓存只保留最近若干个通道（一个台站日最多用到 3 个通道 × 2 个频带），
# 避免长时间运行的计算进程把所有台站的频响（每个约 3 MB）都留在内存里
_RESP_CACHE: dict = {}
_TRANSFER_CACHE: dict = {}
_BAND_CACHE: dict = {}
_CACHE_MAX_CHANNELS = 6


def _bounded_put(cache: dict, key, value, limit: int):
    if len(cache) >= limit:
        cache.clear()
    cache[key] = value


def _band_power(bandpass, fs: float, nfft: int) -> np.ndarray:
    """带通的零相位（正反两次滤波）幅频响应 |H|²。"""
    key = (tuple(bandpass), fs, nfft)
    b = _BAND_CACHE.get(key)
    if b is None:
        freqs = np.linspace(0.0, fs / 2.0, nfft // 2 + 1)
        _, hb = sosfreqz(_bandpass_sos(bandpass, fs), worN=freqs, fs=fs)
        b = np.abs(hb) ** 2
        _bounded_put(_BAND_CACHE, key, b, 8)
    return b


def _channel_transfer(meta: dict | None, seed_id: str, t_ref, fs: float, nfft: int,
                      bandpass, guessed_units: str, xml_tag: str):
    """
    返回 (W, units, warn)：W 是长度 nfft//2+1 的复数数组，原始计数的频谱乘以 W 就得到
    物理单位（尽量是 m/s^2）并完成带通滤波的频谱。
      W = 预滤波余弦窗 × 加水位后反演的仪器响应(输出加速度) × |带通|²(零相位)
    与以前逐段 remove_response + filtfilt 带通等价，但同一通道只需计算一次频响，
    此后所有时窗复用（NTK computePSD 同样是在频域除以 |H(f)|²）。
    没有完整响应时退化为灵敏度标量换算；两者都没有时保留原始计数。
    只有已标定（m/s²）的通道乘以带通。
    """
    key = (xml_tag, seed_id, fs, nfft, tuple(bandpass) if bandpass else None)
    hit = _TRANSFER_CACHE.get(key)
    if hit is not None:
        return hit
    W, units, warn = _channel_response(meta, seed_id, t_ref, fs, nfft, guessed_units, xml_tag)
    if bandpass and units == "m/s**2":
        W = W * _band_power(bandpass, fs, nfft)
    out = (W, units, warn)
    _bounded_put(_TRANSFER_CACHE, key, out, 2 * _CACHE_MAX_CHANNELS)
    return out


def _channel_response(meta: dict | None, seed_id: str, t_ref, fs: float, nfft: int,
                      guessed_units: str, xml_tag: str):
    """不含带通的 (W0, units, warn)，见 _channel_transfer。"""
    key = (xml_tag, seed_id, fs, nfft)
    hit = _RESP_CACHE.get(key)
    if hit is not None:
        return hit
    nf = nfft // 2 + 1
    freqs = np.linspace(0.0, fs / 2.0, nf)
    W, units, warn = None, None, None
    inv = meta.get("inventory") if meta else None
    if inv is not None:
        try:
            resp = inv.get_response(seed_id, t_ref)
            H, _ = resp.get_evalresp_response(t_samp=1.0 / fs, nfft=nfft, output="ACC")
            pre = (PRE_FILT[0], PRE_FILT[1], min(0.45 * fs, PRE_FILT[2]), min(0.48 * fs, PRE_FILT[3]))
            H = np.array(H, dtype=complex)
            invert_spectrum(H, WATER_LEVEL)
            W = cosine_sac_taper(freqs, flimit=pre) * H
            units = "m/s**2"
        except Exception as e:  # noqa: BLE001
            warn = f"{seed_id}: 仪器响应计算失败({e})，改用灵敏度标量换算"
    if W is None:
        sens = meta.get("sensitivity") if meta else None
        if sens:
            W = np.full(nf, 1.0 / float(sens), dtype=complex)
            u = (meta.get("units") if meta else None) or guessed_units
            units = "m/s**2" if u and "M/S**2" in u.upper() else (u or "counts(未标定)")
        else:
            W = np.ones(nf, dtype=complex)
            units = "counts(未标定，无XML灵敏度信息)"
            warn = warn or f"{seed_id}: 无 XML/灵敏度信息，使用原始计数计算相对指标"
    out = (W, units, warn)
    _bounded_put(_RESP_CACHE, key, out, _CACHE_MAX_CHANNELS)
    return out


def _cos_ramp(n: int) -> np.ndarray:
    """与 obspy taper(type='hann') 相同的半余弦上升沿。"""
    if n <= 1:
        return np.ones(max(n, 0))
    return 0.5 * (1.0 - np.cos(np.pi * np.arange(n) / n))


def _window_signature(raws, starts, ramps, units, bandpass) -> int:
    """时窗输入的指纹：原始计数 + 起始时刻 + taper 长度 + 算法版本。相同则直接复用上次的结果。"""
    h = zlib.crc32(repr((metrics_signature(), WINDOW_S, MARGIN_S, tuple(bandpass) if bandpass else None,
                         tuple(units), tuple(starts), tuple(ramps))).encode())
    for r in raws:
        h = zlib.crc32(np.ascontiguousarray(r).tobytes(), h)
    return h


def _process_window(comp_traces, core0, core1, sec_len_s, chan_meta, bandpass, xml_tag, prev):
    """
    计算一个时窗 [core0, core1) 的指标。comp_traces 为该区段各分量的连续 Trace。
    返回 (时窗记录 dict 或 None, 警告列表)。prev 为上次的时窗记录，输入指纹相同时直接复用。
    """
    warnings = []
    fs = comp_traces[0].stats.sampling_rate
    nfft = _nfft_for(fs)
    guard = int(np.ceil(max(RMS_WINDOWS_S) * fs)) if RMS_WINDOWS_S else 0
    raws, starts, ramps, metas, ext_ok = [], [], [], [], []
    for tr in comp_traces:
        t0 = tr.stats.starttime
        ext0 = max(t0, core0 - MARGIN_S)
        ext1 = min(tr.stats.endtime, core1 + MARGIN_S)
        i0 = int(np.ceil((ext0 - t0) * fs - 1e-6))
        i1 = int(np.floor((ext1 - t0) * fs + 1e-6)) + 1
        i0, i1 = max(0, i0), min(tr.stats.npts, i1)
        raw = tr.data[i0:i1]
        seg_start = t0 + i0 / fs
        # 两端有借用段时只在借用段上做 taper；借不到（数据真正的起止处）时退回到在数据上 taper
        taper_n = int(min(TAPER_MAX_S, 0.02 * sec_len_s) * fs)
        left = int(round((core0 - seg_start) * fs))
        right = int(round((seg_start + (raw.size - 1) / fs - core1) * fs))
        nl = left if left >= int(0.5 * MARGIN_S * fs) else taper_n
        right_ok = right >= int(0.5 * MARGIN_S * fs)
        # 右侧借用段靠近时窗的 guard 个样点不 taper，留给伸出时窗的滑窗 RMS 使用
        nr = right - guard if right_ok else taper_n
        ext_ok.append(right_ok)
        raws.append(raw)
        starts.append(round(float(seg_start.timestamp), 4))
        ramps.append((nl, nr))
        metas.append((seg_start, chan_meta.get(_channel_id(tr)), _channel_id(tr), tr.stats.channel))
    if min(r.size for r in raws) < max(256, int(MIN_SEGMENT_S * fs)):
        return None, warnings
    if raws[0].size > nfft:   # 理论上不会发生：时窗加两侧借用段不超过 nfft
        return None, [f"时窗数据长度 {raws[0].size} 超过 FFT 长度 {nfft}，已跳过"]

    units = []
    transfers = []
    for seg_start, meta, sid, chan in metas:
        W, u, w = _channel_transfer(meta, sid, seg_start, fs, nfft, bandpass,
                                    guess_units_from_code(chan), xml_tag)
        transfers.append(W)
        units.append(u)
        if w:
            warnings.append(w)
    sig = _window_signature(raws, starts, ramps, units, bandpass)
    if prev and prev.get("sig") == sig:
        return prev, warnings

    # 地震动参数（0.1–10 Hz 的 PGA、PGV）只对已换算成 m/s² 的通道计算（原始计数积分没有物理含义）。
    # 它们与主指标共用同一个原始频谱，只是传递函数里的带通换成 SEISMIC_BAND
    seismic = all(u == "m/s**2" for u in units)
    if seismic:
        G = _velocity_factor(fs, nfft)
        transfers_eq = [_channel_transfer(meta, sid, seg_start, fs, nfft, SEISMIC_BAND,
                                          guess_units_from_code(chan), xml_tag)[0]
                        for seg_start, meta, sid, chan in metas]
    else:
        transfers_eq = [None] * len(metas)
    cores, ys, c0s, accs_eq, vels = [], [], [], [], []
    for raw, (seg_start, *_), (nl, nr), W, We in zip(raws, metas, ramps, transfers, transfers_eq):
        x = detrend(raw.astype(np.float64), type="linear")
        nl, nr = min(nl, x.size // 2), min(nr, x.size // 2)
        if nl > 1:
            x[:nl] *= _cos_ramp(nl)
        if nr > 1:
            x[x.size - nr:] *= _cos_ramp(nr)[::-1]
        Xr = np.fft.rfft(x, n=nfft)
        X = Xr * W
        X[-1] = abs(X[-1]) + 0.0j
        y = np.fft.irfft(X, n=nfft)[:x.size]
        c0 = max(0, int(round((core0 - seg_start) * fs)))
        c1 = min(y.size, int(round((core1 - seg_start) * fs)))
        cores.append(y[c0:c1])
        ys.append(y)
        c0s.append(c0)
        if We is not None:
            Xe = Xr * We
            Xe[-1] = 0.0                 # 10 Hz 低通之后奈奎斯特频点本来就接近 0
            accs_eq.append(np.fft.irfft(Xe, n=nfft)[c0:c1])
            vels.append(np.fft.irfft(Xe * G, n=nfft)[c0:c1])
    n = min(c.size for c in cores)
    if n < 2:
        return None, warnings
    cores = [c[:n] for c in cores]
    vec = np.sqrt(np.sum(np.square(cores), axis=0))
    ipk = int(np.argmax(vec))

    # 滑窗最大 RMS：窗的起点在时窗内；右侧有未 taper 的借用段时，窗可以伸出时窗（跨整点不漏算）
    g = max(0, min([guard] + [y.size - c0 - n for y, c0 in zip(ys, c0s)])) if all(ext_ok) else 0
    sq = (vec ** 2 if g == 0 else
          np.sum([np.square(y[c0:c0 + n + g]) for y, c0 in zip(ys, c0s)], axis=0))
    cs = np.concatenate(([0.0], np.cumsum(sq)))
    del ys, sq
    win_rms = {}
    for ws in RMS_WINDOWS_S:
        val, i = _max_window_rms(cs, n, int(round(ws * fs)))
        tag = f"r{ws:g}"
        win_rms[tag] = val
        win_rms[tag + "_t"] = float((core0 + i / fs).timestamp) if val is not None else None

    # 0.1–10 Hz 三分量合成加速度、速度的最大值（GB/T 17742 附录 A 的 PGA、PGV）
    pga_eq = pga_eq_t = pgv = pgv_t = None
    if vels:
        va = np.sqrt(np.sum(np.square([a[:n] for a in accs_eq]), axis=0))
        ia = int(np.argmax(va))
        pga_eq, pga_eq_t = float(va[ia]), float((core0 + ia / fs).timestamp)
        vv = np.sqrt(np.sum(np.square([v[:n] for v in vels]), axis=0))
        ipv = int(np.argmax(vv))
        pgv, pgv_t = float(vv[ipv]), float((core0 + ipv / fs).timestamp)
    del accs_eq, vels

    # 功率谱：各分量分别做 Welch 再叠加（不对整流后的合成幅值做谱，避免引入假的低频成分）
    psd_db = None
    nps = min(2 ** int(np.log2(WELCH_SEG_S * fs)), 2 ** int(np.log2(n)))
    if nps >= 256:
        total = None
        for c in cores:
            f, p = welch(c, fs=fs, window="hann", nperseg=nps, noverlap=nps // 2, detrend="constant")
            total = p if total is None else total + p
        sm = _octave_smooth(f, total, psd_freqs(bandpass))
        with np.errstate(divide="ignore", invalid="ignore"):
            db = 10.0 * np.log10(sm)
        psd_db = [None if not np.isfinite(v) else round(float(v), 2) for v in db]
    rec = {
        "t0": float(core0.timestamp), "n": int(n), "fs": float(fs),
        "ss": float(np.sum(vec ** 2)), "pk": float(vec[ipk]),
        "pk_t": float((core0 + ipk / fs).timestamp),
        "psd": psd_db, "units": sorted(set(units)), "sig": sig,
        "chans": [tr.stats.channel for tr in comp_traces],
        "pgv": pgv, "pgv_t": pgv_t,          # m/s（0.1–10 Hz，三分量合成）
        "pga_eq": pga_eq, "pga_eq_t": pga_eq_t,   # m/s²（0.1–10 Hz，三分量合成，用于仪器烈度）
        **win_rms,                            # r1 / r10（单位同 pk）及对应滑窗起点 r1_t / r10_t
    }
    return rec, warnings


def _read_waveforms(files, chan_meta: dict, warnings: list) -> Stream:
    """读 mseed。XML 里有加速度通道时只解码这些通道（速度计通道用不到，解码时间和内存减半）。"""
    accel_ids = [cid for cid, m in chan_meta.items() if m.get("units") and "M/S**2" in m["units"].upper()]
    patterns = sorted({f"*.*.{cid.split('.')[2]}.{cid.split('.')[3][:2]}?" for cid in accel_ids})
    st = Stream()
    for f in files:
        try:
            if patterns:
                part = Stream()
                for pat in patterns:
                    part += read(str(f), format="MSEED", sourcename=pat)
                if len(part) == 0:          # 文件里的通道名与 XML 对不上时，退回到全部读取
                    part = read(str(f))
                st += part
            else:
                st += read(str(f))
        except Exception as e:  # noqa: BLE001
            warnings.append(f"读取失败 {f.name}: {e}")
    return st


def compute_station(key: str, entry: dict, bandpass: tuple[float, float] | None = (0.1, 30.0),
                    prev_windows: dict | None = None):
    """
    读取一个台站的 xml+mseed，按 WINDOW_S 时窗分别计算，再汇总成 RMS / PGA / 主频。
    返回 (StationMetrics 或 None, {时窗编号: 时窗记录})；None 表示缺坐标等关键信息、无法定位。

    做法（借鉴 NTK computePSD）：
      * 数据先按空档切成连续区段（不跨空档插值），区段再按整点切成时窗；
      * 每个时窗连同两侧各 MARGIN_S 秒的相邻数据一起变换到频域，乘以该通道的传递函数 W(f)
        （去仪器响应 + 预滤波 + 零相位带通），再变回时域，只保留时窗本身；
      * 时窗输入不变（例如追加新数据后，旧时窗的数据没变）就直接复用 prev_windows 里的结果。
    汇总：
        RMS = sqrt(所有时窗有效样点的平方和 / 有效样点数)   —— 与以前定义相同，空档不计入；
        PGA = 各时窗峰值的最大值（同时记下出现时刻）；
        主频 = 各时窗加速度功率谱（1/2 倍频程平滑）按 FREQ_AGG 汇总后的峰值频率；
        1s/10s 最大 RMS = 合成加速度在 1 s / 10 s 滑动窗内 RMS 的最大值（见 RMS_WINDOWS_S）；
        PGV = 0.1–10 Hz 带通后频域积分得到的合成速度峰值（见 SEISMIC_BAND）；
        仪器烈度 = 0.1–10 Hz 合成 PGA、PGV 代入 GB/T 17742-2020 附录 A 公式（见 instrumental_intensity）。
    """
    warnings: list[str] = []
    prev_windows = prev_windows or {}
    skipped = entry.get("skipped") or []
    if skipped:
        warnings.append(f"同一台站有多个日期的文件，只处理最新的；已忽略 {len(skipped)} 个较早的文件"
                        f"（{', '.join(f.name for f in skipped[:3])}{' …' if len(skipped) > 3 else ''}）")
    xml = entry.get("xml")
    chan_meta, sta_meta = read_channel_info(xml, station_key=key)
    xml_tag = f"{xml}|{xml.stat().st_mtime}" if xml else "none"

    st = _read_waveforms(entry["mseed"], chan_meta, warnings)
    if len(st) == 0:
        return None, {}
    # 同通道的多段数据合并：重叠处取后者；空档保持为空（不插值填充），再按空档切成连续片段
    st.merge(method=1, fill_value=None)
    st = st.split()
    if len(st) == 0:
        return None, {}
    network, station = st[0].stats.network, st[0].stats.station

    accel = [tr for tr in st if _looks_like_accel(tr.stats.channel, chan_meta.get(_channel_id(tr)))]
    if not accel:
        warnings.append("未识别出明确的加速度通道(HN?/BN?/EN?)，使用全部通道计算")
    use = accel if accel else list(st)

    sections = _split_into_sections(use)
    n_raw = len(sections)

    def _sec_seconds(sec):
        return max(tr.stats.npts / tr.stats.sampling_rate for tr in sec)

    long_enough = [sec for sec in sections if _sec_seconds(sec) >= MIN_SEGMENT_S]
    if long_enough:
        if len(long_enough) < n_raw:
            warnings.append(f"丢弃了 {n_raw - len(long_enough)} 段短于 {MIN_SEGMENT_S:g}s 的数据碎片")
        sections = long_enough

    windows: dict[str, dict] = {}
    n_sections_used = 0
    for sec in sections:
        groups = _group_by_component(Stream(sec))
        comps = [max(groups[g], key=lambda t: t.stats.npts) for g in ("Z", "H1", "H2") if groups[g]]
        if not comps and groups["OTHER"]:
            comps = [max(groups["OTHER"], key=lambda t: t.stats.npts)]
        if not comps:
            continue
        fs_set = {tr.stats.sampling_rate for tr in comps}
        if len(fs_set) > 1:          # 各分量采样率不一致时只用与 Z 分量相同采样率的分量
            fs0 = comps[0].stats.sampling_rate
            comps = [tr for tr in comps if tr.stats.sampling_rate == fs0]
            warnings.append("各分量采样率不一致，只使用与第一个分量采样率相同的分量")
        s0 = max(tr.stats.starttime for tr in comps)
        s1 = min(tr.stats.endtime for tr in comps)
        if s1 - s0 < MIN_SEGMENT_S:
            warnings.append(f"一段数据的各分量时间重叠不足 {MIN_SEGMENT_S:g}s，已跳过")
            continue
        sec_len = s1 - s0
        n_sections_used += 1
        k0 = int(np.floor(s0.timestamp / WINDOW_S))
        k1 = int(np.floor((s1.timestamp - 1e-6) / WINDOW_S))
        for k in range(k0, k1 + 1):
            core0 = max(s0, UTCDateTime(k * WINDOW_S))
            core1 = min(s1, UTCDateTime((k + 1) * WINDOW_S))
            if core1 - core0 < MIN_SEGMENT_S:
                continue
            wkey = f"{k}" if f"{k}" not in windows else f"{k}.{int(core0.timestamp)}"
            rec, w = _process_window(comps, core0, core1, sec_len, chan_meta, bandpass, xml_tag,
                                     prev_windows.get(wkey))
            warnings.extend(w)
            if rec is not None:
                windows[wkey] = rec
    if not windows:
        return None, {}
    if n_sections_used > 1:
        warnings.append(f"数据含 {n_sections_used} 段互不连续的记录，已分段处理；"
                        "RMS 按有效样点汇总，数据空档不计入")

    # 坐标：优先用 XML 里的台站坐标，其次用通道坐标
    lat = lon = None
    sid = f"{network}.{station}"
    if sid in sta_meta:
        lat, lon = sta_meta[sid]["lat"], sta_meta[sid]["lon"]
    if lat is None or lon is None:
        for cid, meta in chan_meta.items():
            if cid.startswith(sid + ".") and meta.get("lat") is not None:
                lat, lon = meta["lat"], meta["lon"]
                break
    if lat is None or lon is None:
        warnings.append("缺少坐标信息（没有XML、指定的XML里没有这个台站，或XML里没有台站经纬度），已跳过该台站")
        return None, {}

    meta = {"key": key, "network": network, "station": station, "lat": float(lat), "lon": float(lon)}
    return summarize_windows(meta, list(windows.values()), bandpass, warnings), windows


def summarize_windows(meta: dict, recs: list[dict], bandpass=(0.1, 30.0),
                      warnings: list | None = None) -> StationMetrics | None:
    """
    把若干个小时时窗的中间结果汇总成一个台站的指标（整天、或任意时间区间里的时窗都可以）：
        RMS = sqrt(Σ 平方和 / Σ 有效样点数)；PGA = 各时窗峰值的最大值；
        主频 = 各时窗功率谱按 FREQ_AGG 汇总后的峰值频率；
        1s/10s 最大 RMS、PGV = 各时窗对应值的最大值；仪器烈度由时段内的最大 PGA(0.1–10 Hz)、PGV 算出
        （滑窗按起点归属时窗，
        因此时段末尾的滑窗最多伸出时段 10 s）。
    meta: {key, network, station, lat, lon}。recs 为空时返回 None。
    """
    if not recs:
        return None
    best = max(recs, key=lambda r: r["n"])
    best_chans = best["chans"]
    units_seen = set().union(*(set(r["units"]) for r in recs))
    units_final = next(iter(units_seen)) if len(units_seen) == 1 else "混合单位(不同通道换算方式不一致，谨慎解读)"
    scale_to_gal = 100.0 if units_final == "m/s**2" else 1.0  # 1 m/s^2 = 100 gal

    total_n = sum(r["n"] for r in recs)
    rms = float(np.sqrt(sum(r["ss"] for r in recs) / total_n)) * scale_to_gal
    top = max(recs, key=lambda r: r["pk"])
    pga = top["pk"] * scale_to_gal
    fs = best["fs"]

    # 主频：各时窗功率谱（dB）按 FREQ_AGG 汇总，再取峰值所在频率
    dom_freq, psd_med = float("nan"), None
    full = [r for r in recs if r["psd"] is not None and r["n"] >= FULL_WINDOW_FRAC * WINDOW_S * r["fs"]]
    use_psd = full or [r for r in recs if r["psd"] is not None]
    if use_psd:
        arr = np.array([[np.nan if v is None else v for v in r["psd"]] for r in use_psd], dtype=float)
        with warnings_mod.catch_warnings():
            warnings_mod.simplefilter("ignore", RuntimeWarning)
            agg = np.nanmedian(arr, axis=0) if FREQ_AGG == "median" else 10 * np.log10(np.nanmean(10 ** (arr / 10), axis=0))
        fgrid = psd_freqs(bandpass)
        search = np.where((fgrid >= FREQ_BAND[0]) & (fgrid <= FREQ_BAND[1]), agg, np.nan) if FREQ_BAND else agg
        if np.isfinite(search).any():
            dom_freq = float(fgrid[int(np.nanargmax(search))])
        if np.isfinite(agg).any():
            psd_med = [None if not np.isfinite(v) else round(float(v), 2) for v in agg]

    def _top(name):
        """各时窗里该项的最大值及其时刻；没有任何时窗算出该项时为 (nan, None)。"""
        cand = [r for r in recs if r.get(name) is not None]
        if not cand:
            return float("nan"), None
        r = max(cand, key=lambda r: r[name])
        return float(r[name]), str(UTCDateTime(r[name + "_t"]))

    r1, r1_t = _top("r1")
    r10, r10_t = _top("r10")
    pgv, pgv_t = _top("pgv")
    pga_eq, _ = _top("pga_eq")
    if units_final != "m/s**2":
        pgv, pgv_t, pga_eq = float("nan"), None, float("nan")
    # 仪器烈度：统计时段内 0.1–10 Hz 合成 PGA、PGV 的最大值代入国标公式
    intensity = instrumental_intensity(pga_eq, pgv)

    return StationMetrics(
        key=meta["key"], network=meta["network"], station=meta["station"],
        lat=float(meta["lat"]), lon=float(meta["lon"]),
        n_components=len(best_chans), channels_used=list(best_chans), sampling_rate=float(fs),
        units=units_final, duration_s=float(total_n / fs), pga_gal=pga, rms_gal=rms,
        dominant_freq_hz=dom_freq, warnings=list(dict.fromkeys(warnings or [])),
        pga_time=str(UTCDateTime(top["pk_t"])), n_windows=len(recs), psd_db=psd_med,
        rms1s_gal=r1 * scale_to_gal, rms10s_gal=r10 * scale_to_gal, pgv_mms=pgv * 1000.0,
        rms1s_time=r1_t, rms10s_time=r10_t, pgv_time=pgv_t,
        pga_eq_gal=pga_eq * 100.0, intensity=intensity,
    )


def compute_station_metrics(key: str, entry: dict,
                             bandpass: tuple[float, float] | None = (0.1, 30.0)
                             ) -> StationMetrics | None:
    """只要指标、不要时窗缓存时用（例如 load_all_stations）。"""
    return compute_station(key, entry, bandpass)[0]


def load_all_stations(root: Path, recursive: bool = True,
                       bandpass: tuple[float, float] | None = (0.1, 30.0)
                       ) -> list[StationMetrics]:
    """扫描文件夹并计算所有台站的指标，返回列表（已跳过无法定位/无数据的台站）。"""
    entries = scan_folder(root, recursive=recursive)
    results: list[StationMetrics] = []
    for key, entry in sorted(entries.items()):
        m = compute_station_metrics(key, entry, bandpass=bandpass)
        if m is not None:
            results.append(m)
        else:
            print(f"[跳过] {key}: 无法计算指标（数据或坐标缺失）")
    return results

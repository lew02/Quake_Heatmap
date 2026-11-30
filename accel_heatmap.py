# -*- coding: utf-8 -*-
"""
accel_heatmap.py
-----------------
读取一个文件夹里的台站加速度数据（每个台站一个 xml + 一个/多个 mseed），
计算 RMS / 峰值加速度(PGA) / 主频 三种指标之一，用加权插值（逆方差 IDW 或
ShakeMap 式高斯过程，见 weighting.py）插值到网格上，画出上海地图热力图（坐标轴为经纬度）。

支持增量计算：同一批文件如果没有变化，第二次渲染会直接复用缓存的指标，
只重新计算新增/变化过的台站（缓存记录在 state 目录下的 render_cache.json，
里面也记着每次运行的时间戳）。

命令行用法：
    python3 accel_heatmap.py --folder demo_data --metric pga
    python3 accel_heatmap.py --folder /path/to/mseed --station-xml all_stations.xml   # 一个 XML 解析所有台站
    python3 accel_heatmap.py --folder /path/to/data --metric rms --vmax 80 --clip-outside
    python3 accel_heatmap.py --folder /path/to/data --metric pga --vmax auto   # 上限自适应
    python3 accel_heatmap.py --folder /path/to/data --metric freq --force   # 强制忽略缓存全部重算
    python3 accel_heatmap.py --folder /path/to/data --metric pga --interp gp --gp-b-km 15   # ShakeMap式高斯过程

这个文件也可以被 webapp.py 当模块导入，调用 run_render(...) 使用。
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize

import cjk_fonts

import geo_utils as gu
import station_io as sio
import weighting
from cache_store import RenderCache

FONT_FAMILY = cjk_fonts.apply_cjk_font()

# ============================== CONFIG（默认值，也可用命令行参数/网页表单覆盖）==============================

DEFAULT_FOLDER = "demo_data"
DEFAULT_METRIC = "pga"       # 'pga' | 'rms' | 'rms1s' | 'rms10s' | 'pgv' | 'intensity' | 'freq'
GRID_N = 200                  # 网格 200 x 200
IDW_POWER = 2.0               # 反距离加权的幂次，越大权重越集中在近处台站
PADDING_KM = 12.0             # 在上海边界包围盒基础上向四周多画多少公里，让边界外台站也能显示
REGION_PADDING_KM = 3.0       # 选了某个区时，在该区包围盒基础上向四周多画多少公里
BANDPASS = (0.1, 30.0)        # 计算指标前的带通滤波频段(Hz)，None 表示不滤波
RECURSIVE_SCAN = True         # 是否递归扫描子文件夹
DEFAULT_STATE_DIR = ".render_state"   # 增量缓存文件存放目录（相对当前工作目录）

# 每种指标的颜色上限（红色对应的值）以及颜色条单位标签。
# 这里的默认值只是给出一个"合理量级"的参考锚点，请结合你的实际场景调整：
#   - PGA(峰值加速度，单位gal=cm/s^2)：中国地震烈度表里 90~140gal 大致对应
#     VII度(中等破坏性烈度)，250~400gal 大致对应 IX 度(严重破坏)。这里默认
#     把红色上限设在 250 gal，相当于用"IX 度/强震"作为参考锚点，你可以
#     按你关心的烈度/震级改这个数。
#   - RMS(有效值加速度，单位gal)：经验上比 PGA 小不少，默认给 60 gal。
#   - 主频(dominant frequency，单位Hz)：给一个工程上常关心的上限，默认 10Hz。
#
# 单位：三种插值方法（含默认 IDW）都是对台站值做加权平均（默认 IDW 在线性空间，
# 另外两种在 ln 空间后取 exp），权重的距离单位在分子分母里抵消，所以网格值的
# 单位与台站指标相同：PGA/RMS 为 gal (= cm/s²)，主频为 Hz。图上色标、标题、
# 网页状态栏、命令行输出统一使用这里的 unit，不要在别处另写单位。
#
# needs_calibration=True：该指标的单位依赖振幅标定，只有 units 为 CALIBRATED_UNITS
# 的台站才参与插值；未标定台站的值是原始计数，混进来会让整张 gal 场失真。
CALIBRATED_UNITS = "m/s**2"
#   - 1s/10s 最大 RMS(gal)：滑动窗 RMS 的最大值，介于 RMS 与 PGA 之间，默认上限 100 / 60 gal。
#   - PGV(峰值速度，mm/s，0.1–10 Hz)：GB/T 17742 中 VIII 度的 PGV 约 0.25 m/s，与 PGA 的 250 gal
#     同属 VIII 度量级，默认上限取 250 mm/s。
#   - 仪器烈度(GB/T 17742-2020 附录 A，1.0~12.0)：默认上限 12。auto_vmax_floor：自适应上限不低于 6 度——
#     平静时段各台站都是 1.0，否则自适应会把上限压到 1，整张图一片红。
#     vmin：色标下限。其余指标为 0；烈度的最低值就是 1.0（国标规定小于 1.0 取 1.0，即"无感"），
#     色标从 1.0 起算，1.0 处为透明，平静时段地图是空白的，只有烈度超过 1 的地方才上色。
# kind：标题里写"加速度热力图""速度热力图"还是"烈度热力图"。
METRIC_CONFIG = {
    "pga": dict(name="峰值加速度 PGA", unit="gal", vmax=250.0, fmt="{:.3g}", needs_calibration=True, kind="加速度"),
    "rms": dict(name="RMS 加速度", unit="gal", vmax=60.0, fmt="{:.3g}", needs_calibration=True, kind="加速度"),
    "rms1s": dict(name="1s 最大 RMS 加速度", unit="gal", vmax=100.0, fmt="{:.3g}", needs_calibration=True, kind="加速度"),
    "rms10s": dict(name="10s 最大 RMS 加速度", unit="gal", vmax=60.0, fmt="{:.3g}", needs_calibration=True, kind="加速度"),
    "pgv": dict(name="峰值速度 PGV", unit="mm/s", vmax=250.0, fmt="{:.3g}", needs_calibration=True, kind="速度"),
    "intensity": dict(name="仪器烈度", unit="度", vmax=12.0, fmt="{:.1f}", needs_calibration=True, kind="烈度",
                      auto_vmax_floor=6.0, vmin=1.0),
    "freq": dict(name="主频", unit="Hz", vmax=10.0, fmt="{:.2f}", needs_calibration=False, kind="加速度"),
}
for _c in METRIC_CONFIG.values():
    _c["label"] = f"{_c['name']} ({_c['unit']})"


def format_value(metric: str, value: float) -> str:
    """带单位的数值文本，如 "0.25 gal"、"25.00 Hz"。"""
    cfg = METRIC_CONFIG[metric]
    return f"{cfg['fmt'].format(value)} {cfg['unit']}"

OUTPUT_PNG_TEMPLATE = "shanghai_accel_heatmap_{metric}.png"

# ------------------------------ 自适应热度标尺 ------------------------------
# 下限固定为 0（用户要求），上限随当前数据自适应：
#   默认取"插值网格值"的 P99.5 分位数，再向上取整到一个好看的刻度值。
#   用高分位数而不是最大值：热力图本来就经过了 IDW 平滑，个别网格点上的尖峰
#   不该把其余区域压成一片浅色；真超过上限的部分，色标顶端的溢出箭头
#   (extend='max') 已经表示了。
#   想严格贴合最大值就把 percentile 设成 100。
AUTO_VMAX = "auto"              # --vmax auto 或 --auto-vmax 时启用
AUTO_VMAX_PERCENTILE = 99.5     # 自适应上限取数据的高分位数（100 = 直接用最大值）

# ===================================================================================================


def nice_ceil(value: float) -> float:
    """把数值向上取整到 1/2/2.5/5 × 10^k 这类"好看"的刻度，让色标刻度读起来是整数。"""
    if not np.isfinite(value) or value <= 0:
        return value
    base = 10.0 ** np.floor(np.log10(value))
    for mult in (1.0, 2.0, 2.5, 5.0, 10.0):
        if value <= mult * base * (1.0 + 1e-12):
            return float(mult * base)
    return float(10.0 * base)


def compute_adaptive_vmax(grid_values: np.ndarray, metric: str,
                           percentile: float = AUTO_VMAX_PERCENTILE) -> float:
    """
    自适应色标上限：下限固定 0，上限按当前数据算。

    取的是插值后网格值的 percentile 分位数（默认 P99.5，接近最大值但能忽略
    个别尖峰），再向上取整到好看的值，保证整条色带都落在数据范围内——
    避免出现"数据只有0~70，色标却到250，整张图一片蓝"的情况。

    数据异常（全 0 / 全无效）时退回该指标在 METRIC_CONFIG 里的默认上限。
    """
    default_vmax = float(METRIC_CONFIG[metric]["vmax"])
    finite = np.asarray(grid_values, dtype=float)
    finite = finite[np.isfinite(finite)]
    if finite.size == 0:
        return default_vmax

    p = min(max(float(percentile), 0.0), 100.0)   # 100 分位就是最大值
    vmax = nice_ceil(float(np.percentile(finite, p)))
    # 全是 0 / 全是噪声级小值时，别把色标上限压到 0 附近去放大噪声
    if not np.isfinite(vmax) or vmax <= 0:
        return default_vmax
    return max(vmax, float(METRIC_CONFIG[metric].get("auto_vmax_floor", 0.0)))


# 透明→蓝→绿→黄→红（唯一配色）。低值区域直接透明（不是"浅蓝"），
# 更适合突出"哪里真的有信号"，背景/海面等低值区域不会被实心颜色糊住。
TRANSPARENT_RAINBOW_CMAP = LinearSegmentedColormap.from_list(
    "transparent_rainbow",
    [
        (0.00, (0.10, 0.20, 1.00, 0.0)),   # 透明（数值=0处完全看不见）
        (0.12, (0.10, 0.20, 1.00, 1.0)),   # 迅速过渡到不透明蓝色
        (0.40, (0.10, 0.75, 0.35, 1.0)),   # 绿
        (0.70, (1.00, 0.92, 0.10, 1.0)),   # 黄
        (1.00, (0.95, 0.10, 0.10, 1.0)),   # 红
    ],
    N=256,
)

COLORMAPS = {
    "transparent_rainbow": dict(cmap=TRANSPARENT_RAINBOW_CMAP, label="透明→蓝→绿→黄→红"),
}
DEFAULT_COLORMAP = "transparent_rainbow"   # 旧配置里的 "blue_red" 等未知名称也会回落到它


def get_metric_value(m: sio.StationMetrics, metric: str) -> float:
    return {"pga": m.pga_gal, "rms": m.rms_gal, "rms1s": m.rms1s_gal, "rms10s": m.rms10s_gal,
            "pgv": m.pgv_mms, "intensity": m.intensity, "freq": m.dominant_freq_hz}[metric]


def idw_interpolate(grid_x: np.ndarray, grid_y: np.ndarray,
                     station_x: np.ndarray, station_y: np.ndarray,
                     values: np.ndarray, power: float = 2.0) -> np.ndarray:
    """
    反距离加权插值。grid_x/grid_y: (ny, nx) 网格坐标（米）。
    station_x/station_y/values: (n,) 台站坐标（米）和对应指标值。
    返回 (ny, nx) 的插值结果。

    【注意】这是旧版实现，render_heatmap_figure 已改用 weighting.interpolate_grid，
    本函数不再被调用，仅保留备查。另外它末尾的 "/ weights.sum(axis=-1)" 是被注释掉的，
    实际返回的是未归一化的求和 Σ v_i/d_i^p（距离单位为米，数值量级随单位和台站数变化，
    不再是 gal / Hz 这样的物理量）；下面的公式描述的是归一化后的加权平均。

    每个格点都是**对全部台站**做距离加权平均，没有任何"只用附近台站"、
    "跳过最近台站"之类的特殊处理：

        z(格点) = Σ(v_i / d_i^power) / Σ(1 / d_i^power)      i 遍历所有台站

    唯一需要特殊处理的是 d=0（格点正好落在某个台站上）：1/d^power 会变成
    inf。这里把距离下限取 1 毫米，而不是把这一项丢掉——丢掉会让重合点变成
    "只由其它台站加权"，值明显偏低；取下限后重合点的权重是"有限但极大"，
    结果精确等于该台站自己的值，也正是上式在 d→0 时的正确极限。
    """
    gx = grid_x[..., None]  # (ny, nx, 1)
    gy = grid_y[..., None]
    dist = np.sqrt((gx - station_x[None, None, :]) ** 2
                    + (gy - station_y[None, None, :]) ** 2)  # (ny, nx, n)

    dist = np.maximum(dist, 1)          # 距离下限 1mm，避免除零
    weights = 1.0 / np.power(dist, power)  # 全部台站都参与，权重有限且恒 >0
    return (weights * values[None, None, :]).sum(axis=-1) # / weights.sum(axis=-1)


def padded_bounds_xy(boundary_bounds_xy, padding_km):
    """边界的米制包围盒向外扩 padding_km，(minx, miny, maxx, maxy)，单位米。"""
    minx, miny, maxx, maxy = boundary_bounds_xy
    pad = padding_km * 1000.0
    return minx - pad, miny - pad, maxx + pad, maxy + pad


def build_grid_lonlat(lon_min, lon_max, lat_min, lat_max, n):
    """
    在**经纬度平面**上生成 n×n 规则网格，返回 (glon, glat)。

    为什么不在米制坐标系上生成网格再投影：UTM 51N 的中央经线在 123°E，上海附近
    "UTM 格网北"和"真北"差约 1.18°（子午线收敛角）。如果按米制矩形生成网格再投
    影到经纬度，整张热力图连同格子纹理都会被转 1.18°，而海岸线是按经纬度直接画
    的、没有转，看起来就是"图歪了"。在经纬度平面上直接生成，格子就是横平竖直的。

    IDW 的距离仍然在米制下算：调用方把这里生成的格点用 lonlat_to_xy 投影一次即可，
    每个格点各自投影，距离依旧准确。
    """
    lons = np.linspace(lon_min, lon_max, n)
    lats = np.linspace(lat_min, lat_max, n)
    return np.meshgrid(lons, lats)


def _nice_scalebar_km(width_km: float) -> float:
    """比例尺长度：约为图宽的 1/6，取 1/2/5×10^k km。"""
    target = max(width_km / 6.0, 0.5)
    for v in (0.5, 1, 2, 5, 10, 20, 50):
        if v >= target * 0.8:
            return float(v)
    return 50.0


def render_heatmap_figure(stations: list[sio.StationMetrics], metric: str,
                           vmax_override: float | None, clip_outside: bool,
                           out_path: Path, colormap: str = DEFAULT_COLORMAP,
                           auto_vmax: bool = False,
                           auto_vmax_percentile: float = AUTO_VMAX_PERCENTILE,
                           region: str | None = None, subtitle: str | None = None) -> dict:
    """
    用给定的台站指标画热力图（坐标轴=经纬度），保存到 out_path。

    色标：下限为该指标的 vmin（烈度 1.0，其余 0）；上限在 auto_vmax=True 时按当前数据自适应
    （见 compute_adaptive_vmax），否则用 vmax_override（没给就用指标默认值）。
    region: None/"全域" 画全市；区名（如 "浦东新区"）时只画该区及周边 REGION_PADDING_KM，
            区外台站照常参与插值（边缘处更准），"区域外不绘制"和自适应色标都只看该区内部。
    subtitle: 标题第二行（例如统计时段）。
    返回 {out_path, vmax_used, vmax_mode, value_max, ...}，方便调用方显示本次实际用的色标范围。
    """
    cfg = METRIC_CONFIG[metric]
    label = cfg["label"]
    fmt = cfg["fmt"]
    b_path = gu.boundary_path(False)   # 轮廓线始终用详细版
    cmap = COLORMAPS.get(colormap, COLORMAPS[DEFAULT_COLORMAP])["cmap"]
    reg_rings = gu.region_rings(region)
    if region and region != gu.ALL_REGION and reg_rings is None:
        raise RuntimeError(f"未知区域：{region}（可选：{gu.ALL_REGION}、{'、'.join(gu.district_names())}）")
    districts = gu.load_districts()
    # 市域轮廓：优先用现行 16 区边界拼成（与区域选择一致）；区县文件缺失时退回旧的市域轮廓文件
    city_rings = ([r for rs in districts.values() for r in rs] if districts
                  else gu.load_boundary_rings_lonlat(b_path))
    focus_rings = reg_rings if reg_rings is not None else city_rings

    values = np.array([get_metric_value(m, metric) for m in stations], dtype=float)
    lons = np.array([m.lon for m in stations], dtype=float)
    lats = np.array([m.lat for m in stations], dtype=float)

    # 未标定台站的 pga_gal/rms_gal 实际是原始计数，不是 gal，不能混进同一张场
    # （只影响画图，缓存里仍然保留这些台站）。
    n_uncalibrated = 0
    if cfg["needs_calibration"]:
        calibrated = np.array([m.units == CALIBRATED_UNITS for m in stations])
        if not calibrated.all():
            bad = [m.key for m, ok in zip(stations, calibrated) if not ok]
            n_uncalibrated = len(bad)
            print(f"[警告] {len(bad)} 个台站未标定为物理单位，已从{label}的插值中剔除: "
                  + ", ".join(bad))
            stations = [m for m, ok in zip(stations, calibrated) if ok]
            values, lons, lats = values[calibrated], lons[calibrated], lats[calibrated]

    # 个别台站该指标可能是无效值（比如主频算不出来时的 NaN）。插值是加权平均，
    # 只要混进一个 NaN，整张网格都会变成 NaN、图上一片空白，
    # 所以这里先把无效台站剔掉（只影响画图，缓存里仍然保留这些台站）。
    finite = np.isfinite(values)
    if not finite.all():
        bad = [m.key for m, ok in zip(stations, finite) if not ok]
        print(f"[警告] {len(bad)} 个台站的{label}为无效值(NaN/Inf)，已从插值中剔除: "
              + ", ".join(bad))
        stations = [m for m, ok in zip(stations, finite) if ok]
        values, lons, lats = values[finite], lons[finite], lats[finite]
    if values.size == 0:
        raise RuntimeError(f"没有可用于绘制{label}的台站（全部未标定或为无效值），无法绘制热力图。")

    sx, sy = gu.lonlat_to_xy(lons, lats)

    # 显示范围：边界（全市或所选区）的米制包围盒 + padding，换算成经纬度包围盒
    if reg_rings is not None:
        ex_minx, ex_miny, ex_maxx, ex_maxy = padded_bounds_xy(gu.rings_bounds_xy(reg_rings), REGION_PADDING_KM)
        # 补成正方形附近的比例，避免狭长的区（如崇明）画成一条细带
        w, h = ex_maxx - ex_minx, ex_maxy - ex_miny
        if w < 0.6 * h:
            ex_minx, ex_maxx = ex_minx - (0.6 * h - w) / 2, ex_maxx + (0.6 * h - w) / 2
        elif h < 0.6 * w:
            ex_miny, ex_maxy = ex_miny - (0.6 * w - h) / 2, ex_maxy + (0.6 * w - h) / 2
    else:
        ex_minx, ex_miny, ex_maxx, ex_maxy = padded_bounds_xy(gu.rings_bounds_xy(city_rings), PADDING_KM)
    width_km = (ex_maxx - ex_minx) / 1000.0
    corner_lon, corner_lat = gu.xy_mesh_to_lonlat(
        np.array([ex_minx, ex_maxx, ex_minx, ex_maxx]),
        np.array([ex_miny, ex_miny, ex_maxy, ex_maxy]),
    )
    lon_min, lon_max = float(corner_lon.min()), float(corner_lon.max())
    lat_min, lat_max = float(corner_lat.min()), float(corner_lat.max())

    # 网格在经纬度平面上生成（格子横平竖直、和海岸线对齐），
    # 再逐点投影到米制坐标交给插值算距离——距离准确性和"图不歪"两者都要
    glon, glat = build_grid_lonlat(lon_min, lon_max, lat_min, lat_max, GRID_N)
    gx, gy = gu.lonlat_to_xy(glon, glat)
    # 加权方法（逆方差 IDW / ShakeMap 式高斯过程）及参数由 weighting 模块统一管理：
    # 网页上选的方法通过 weighting.set_active() 传进来，命令行用 --interp 等参数设置。
    zz = weighting.interpolate_grid(gx, gy, sx, sy, values, metric=metric, coords="xy_m")
    info = weighting.get_last_info()
    if info and info["dropped_idx"]:
        names = ", ".join(f"{stations[i].key}({values[i]:g})" for i in info["dropped_idx"])
        print(f"[警告] {len(info['dropped_idx'])} 个台站未参与插值（该台站处的权重为0；"
              f"取 ln 的方法要求{label}>0）: {names}")

    # 色标上限：自适应（下限恒为0）或固定值
    # 区域外不绘制时，色标上限也只看区域内的值（区域外的值看不见，不该影响色标）；
    # 选了某个区时，色标始终按该区内部的值来定
    inside_grid = (gu.inside_rings_mask(glon, glat, focus_rings)
                   if (reg_rings is not None or clip_outside) else None)
    zz_scale = zz[inside_grid] if inside_grid is not None and inside_grid.any() else zz
    st_in_region = (gu.inside_rings_mask(lons, lats, reg_rings) if reg_rings is not None
                    else np.ones(lons.shape, dtype=bool))

    vmin = float(cfg.get("vmin", 0.0))       # 色标下限：烈度为 1.0，其余指标为 0
    if auto_vmax:
        vmax = compute_adaptive_vmax(zz_scale, metric, auto_vmax_percentile)
        vmax_mode = "auto"
    else:
        vmax = float(vmax_override) if vmax_override is not None else float(cfg["vmax"])
        vmax_mode = "fixed"
        if vmax <= vmin:
            print(f"[警告] 色标上限 {fmt.format(vmax)} 不大于下限 {fmt.format(vmin)}，"
                  f"改用默认上限 {fmt.format(float(cfg['vmax']))}")
            vmax = float(cfg["vmax"])

    # 画幅按显示范围的长宽比定：地图区约 7 英寸宽，高度随比例变化（狭长的区不留大片空白）
    aspect = (lat_max - lat_min) / ((lon_max - lon_min) * np.cos(np.deg2rad((lat_min + lat_max) / 2.0)))
    fig_h = float(np.clip(7.0 * aspect + 1.8, 5.5, 12.0))
    fig, ax = plt.subplots(figsize=(9, fig_h))
    norm = Normalize(vmin=vmin, vmax=vmax, clip=True)
    mesh = ax.pcolormesh(glon, glat, zz, cmap=cmap, norm=norm, shading="auto", zorder=1)
    if clip_outside:
        # 矢量裁剪：轮廓（全市或所选区）外不绘制热力，边缘与轮廓线贴合
        mesh.set_clip_path(gu.district_clip_path(focus_rings) if districts
                           else gu.boundary_clip_path(b_path), ax.transData)

    # 区界：全市视图画全部区界（黑色细线）；选了某个区时，其余区界为灰色、该区为粗黑线
    if reg_rings is None:
        if districts:
            for rings in districts.values():
                gu.draw_rings_lonlat(ax, rings, color="black", lw=0.9, zorder=5)
        else:
            gu.draw_boundary_lonlat(ax, path=b_path, color="black", lw=1.2, zorder=5)
    else:
        for name, rings in districts.items():
            if name != region:
                gu.draw_rings_lonlat(ax, rings, color="#7a7a7a", lw=0.6, zorder=4, alpha=0.85)
        gu.draw_rings_lonlat(ax, reg_rings, color="black", lw=1.8, zorder=5)
        for name, rings in districts.items():      # 周边区名，便于辨认方位（太小的区不标，免得挤在一起）
            if name == region:
                continue
            pts = np.vstack(rings)
            cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
            big = (pts[:, 0].max() - pts[:, 0].min()) > 0.08 * (lon_max - lon_min)
            if big and lon_min < cx < lon_max and lat_min < cy < lat_max:
                ax.text(cx, cy, name, fontsize=9, color="#555555", ha="center", va="center",
                        zorder=6, alpha=0.9)

    inside = (lons >= lon_min) & (lons <= lon_max) & (lats >= lat_min) & (lats <= lat_max)
    ax.scatter(lons[inside & st_in_region], lats[inside & st_in_region], marker="^", s=70,
               facecolor="none", edgecolor="black", linewidth=1.3, zorder=8, label="台站")
    if reg_rings is not None:     # 区外（但在图幅内）的台站画成灰色：参与插值，但不属于该区
        out_r = inside & ~st_in_region
        ax.scatter(lons[out_r], lats[out_r], marker="^", s=60, facecolor="none",
                   edgecolor="#777777", linewidth=1.1, zorder=8)
    for m, lo, la, ins, inr in zip(stations, lons, lats, inside, st_in_region):
        if ins:
            ax.annotate(m.key, (lo, la), textcoords="offset points", xytext=(5, 4),
                        fontsize=7.5 if reg_rings is None else 9, zorder=9,
                        color="black" if inr else "#666666")

    # outside_list = [m.key for m, ins in zip(stations, inside) if not ins]
    # if outside_list:
    #     ax.text(0.02, 0.985,
    #             "图外台站(仍参与插值计算): " + ", ".join(outside_list),
    #             transform=ax.transAxes, fontsize=7.5, va="top", ha="left",
    #             bbox=dict(boxstyle="round", fc="white", ec="gray", alpha=0.8), zorder=10)

    ax.set_xlim(lon_min, lon_max)
    ax.set_ylim(lat_min, lat_max)
    ax.set_aspect(1.0 / np.cos(np.deg2rad((lat_min + lat_max) / 2.0)))  # 让经纬度网格视觉上不变形
    ax.set_xlabel("经度 (°E)")
    ax.set_ylabel("纬度 (°N)")
    if vmax_mode == "auto":
        scale_note = (f"色标 {vmin:g} ~ {fmt.format(vmax)}（自适应：插值场 P{auto_vmax_percentile:g}，"
                       f"台站最大 {fmt.format(float(values.max()))}）")
    else:
        scale_note = f"色标 {vmin:g} ~ {fmt.format(vmax)}（固定上限）"

    place = "上海地区" if reg_rings is None else f"上海市{region}"
    ax.set_title(f"{place}{cfg.get('kind', '加速度')}热力图 — {label}\n" + (subtitle or ""), fontsize=11)

    gu.draw_scalebar_lonlat(ax, length_km=_nice_scalebar_km(width_km), loc=(0.05, 0.04))

    cbar = fig.colorbar(mesh, ax=ax, fraction=0.045, pad=0.03, extend="max")
    cbar.set_label(label)

    fig.tight_layout()
    # 按图中实际内容裁掉四周留白（等比例地图在固定画幅里上下会多出空白），只留一圈窄边
    fig.savefig(out_path, dpi=170, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)
    return {"out_path": out_path, "vmax_used": float(vmax), "vmin_used": vmin, "vmax_mode": vmax_mode,
            # 台站实测最大值：选了区时只看区内台站；区内没有台站时为 None
            "value_max": float(values[st_in_region].max()) if st_in_region.any() else None,
            "n_plotted": int(values.size), "n_uncalibrated": n_uncalibrated,
            "region": region or gu.ALL_REGION, "n_in_region": int(st_in_region.sum())}


def print_summary_table(stations: list[sio.StationMetrics]):
    print(f"\n共 {len(stations)} 个台站参与计算：")
    print(f"{'台站':10s} {'经度':>9s} {'纬度':>9s} {'PGA(gal)':>10s} {'RMS(gal)':>10s} "
          f"{'RMS1s(gal)':>10s} {'RMS10s(gal)':>11s} {'PGV(mm/s)':>10s} {'烈度':>5s} "
          f"{'主频(Hz)':>9s} {'有效时长(h)':>11s} {'单位':>10s}")
    for m in stations:
        # RMS 常在 0.00x~0.x gal 量级，保留 4 位小数，避免显示成 0.00
        print(f"{m.key:10s} {m.lon:9.4f} {m.lat:9.4f} {m.pga_gal:10.3f} {m.rms_gal:10.4f} "
              f"{m.rms1s_gal:10.4f} {m.rms10s_gal:11.4f} {m.pgv_mms:10.4f} {m.intensity:5.1f} "
              f"{m.dominant_freq_hz:9.2f} {m.duration_s / 3600:11.2f} {m.units:>10s}")
        for w in m.warnings:
            print(f"   ! {w}")


def parse_beijing_time(text: str) -> float:
    """"2026-08-31 08:00" / "2026-08-31T08:00"（北京时间）-> UTC 时间戳；只到分钟。"""
    from datetime import datetime, timedelta, timezone
    s = str(text).strip().replace("T", " ")
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M", "%Y-%m-%d %H", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(s, fmt)
            break
        except ValueError:
            continue
    else:
        raise ValueError(f"无法解析时间：{text!r}（格式如 2026-08-31 08:00）")
    return dt.replace(tzinfo=timezone(timedelta(hours=8))).timestamp()


def run_render(folder: str | Path, metric: str = DEFAULT_METRIC,
               vmax: float | None = None, clip_outside: bool = False,
               out_path: str | Path | None = None,
               state_dir: str | Path = DEFAULT_STATE_DIR,
               bandpass=BANDPASS, recursive: bool = RECURSIVE_SCAN,
               force: bool = False, colormap: str = DEFAULT_COLORMAP,
               workers: int | None = None,
               auto_vmax: bool = False,
               auto_vmax_percentile: float = AUTO_VMAX_PERCENTILE,
               font: str | None = None,
               time_range: tuple[float, float] | None = None,
               recent_hours: float | None = None,
               region: str | None = None,
               progress=None, cancel=None,
               station_xml: str | Path | None = None):
    """
    统一入口：增量计算台站指标 + 画图。既给命令行用，也给 webapp.py 调用。
    workers: 并行计算"需要重新计算的台站日"时用几个进程，None/1 表示不并行（串行）；
             传 0 或负数表示自动用 CPU 核数。
    auto_vmax: True 时色标上限按当前数据自适应（下限固定 0），此时忽略 vmax。
    font: 手动指定中文字体名；不填则用 cjk_fonts.py 里的优先级
          (Google Sans Flex → PingFang → Microsoft YaHei) 自动选。
    time_range / recent_hours: 统计时段（UTC 时间戳区间 / 最新数据往前若干小时），
          都不给时为文件夹里最新的一个文件日，见 RenderCache.get_stations。
    region: "全域"（默认）或区名，见 render_heatmap_figure。
    progress: 计算进度回调 progress(done, total, entry_key)。
    cancel: 返回 True 时终止（已算完的台站日照常写入缓存），抛出 station_io.Cancelled。
    station_xml: 指定 XML 模式——用这一个 StationXML 解析所有台站（坐标 + 仪器响应），
          文件夹里只需要 mseed；XML 里没有的台站仍用它自己的 xml。None = 每台站各自配 xml。
    返回 dict：{out_path, stats, stations(简化为list of dict), metric, vmax(本次实际用的上限),
               vmax_mode('auto'|'fixed'), value_max, clip_outside, colormap, font, region, ...}
    """
    folder = Path(folder)
    if not folder.exists():
        raise FileNotFoundError(f"文件夹不存在: {folder}")

    state_dir = Path(state_dir)
    cache = RenderCache(state_dir / "render_cache.json")
    stations, stats = cache.get_stations(folder, recursive=recursive,
                                          bandpass=bandpass, force=force,
                                          max_workers=workers, time_range=time_range,
                                          recent_hours=recent_hours, progress=progress,
                                          cancel=cancel, station_xml=station_xml)
    if cancel and cancel():
        raise sio.Cancelled("在绘图前停止，台站指标已算完并写入缓存")
    if not stations:
        raise RuntimeError(f"所选时段（{stats['time_range_text']}）内没有可用的台站数据"
                           "（检查时间区间、xml/mseed 是否成对存在、坐标是否完整）。")

    out_path = Path(out_path) if out_path else Path(OUTPUT_PNG_TEMPLATE.format(metric=metric))
    font_used = cjk_fonts.apply_cjk_font(font) if font else FONT_FAMILY
    fig_info = render_heatmap_figure(stations, metric, vmax, clip_outside, out_path,
                                      colormap=colormap, auto_vmax=auto_vmax,
                                      auto_vmax_percentile=auto_vmax_percentile,
                                      region=region,
                                      subtitle=f"统计时段：{stats['time_range_text']}，{len(stations)} 个台站")

    return {
        "out_path": str(out_path.resolve()),
        "stats": stats,
        "stations": [
            {"key": m.key, "lat": m.lat, "lon": m.lon, "pga_gal": m.pga_gal,
             "rms_gal": m.rms_gal, "dominant_freq_hz": m.dominant_freq_hz,
             "rms1s_gal": m.rms1s_gal, "rms10s_gal": m.rms10s_gal, "pgv_mms": m.pgv_mms,
             "pga_eq_gal": m.pga_eq_gal, "intensity": m.intensity,
             "units": m.units, "warnings": m.warnings}
            for m in stations
        ],
        "metric": metric,
        "vmax": fig_info["vmax_used"],        # 本次实际使用的色标上限（自适应时是算出来的值）
        "vmin": fig_info["vmin_used"],        # 色标下限（烈度为 1.0，其余为 0）
        "vmax_mode": fig_info["vmax_mode"],   # 'auto' | 'fixed'
        "value_max": fig_info["value_max"],   # 台站实测最大值，便于对照
        "unit": METRIC_CONFIG[metric]["unit"],
        "n_uncalibrated": fig_info["n_uncalibrated"],   # 因未标定而没参与插值的台站数
        "region": fig_info["region"],
        "n_in_region": fig_info["n_in_region"],         # 所选区内的台站数（全域时为全部）
        "clip_outside": clip_outside,
        "colormap": colormap,
        "font": font_used,
    }


def main():
    parser = argparse.ArgumentParser(description="上海加速度台站热力图 (IDW)")
    parser.add_argument("--folder", default=DEFAULT_FOLDER, help="包含 xml+mseed 的文件夹路径")
    parser.add_argument("--station-xml", default=None,
                         help="指定 XML 模式：用这一个 StationXML 解析所有台站（文件夹里只放 mseed 即可；"
                              "XML 里没有的台站仍用它自己的 xml）")
    parser.add_argument("--metric", default=DEFAULT_METRIC, choices=list(METRIC_CONFIG.keys()),
                         help="绘图指标: pga(峰值加速度) / rms / freq(主频)")
    parser.add_argument("--vmax", default=None,
                         help=f"色标上限值；填 {AUTO_VMAX} 表示自适应（下限固定为0，上限按当前数据自动定）")
    parser.add_argument("--auto-vmax", action="store_true",
                         help=f"等价于 --vmax {AUTO_VMAX}：色标下限固定（烈度为 1.0，其余为 0）、上限按数据自适应")
    parser.add_argument("--auto-vmax-percentile", type=float, default=AUTO_VMAX_PERCENTILE,
                         help=f"自适应上限取数据的高分位数，默认 {AUTO_VMAX_PERCENTILE:g}"
                              "（100=直接用最大值，越小越不容易被个别尖峰拉高）")
    parser.add_argument("--out", default=None, help="输出PNG路径，默认自动命名")
    parser.add_argument("--clip-outside", action="store_true",
                         help="区域外不绘制：热力图只显示在上海市域轮廓内")
    parser.add_argument("--no-recursive", action="store_true", help="不递归扫描子文件夹")
    parser.add_argument("--state-dir", default=DEFAULT_STATE_DIR, help="增量缓存文件存放目录")
    parser.add_argument("--force", action="store_true", help="忽略缓存，强制全部重新计算")
    parser.add_argument("--colormap", default=DEFAULT_COLORMAP, choices=list(COLORMAPS.keys()),
                         help="热度条配色: transparent_rainbow(透明-蓝-绿-黄-红，目前唯一的配色)")
    parser.add_argument("--workers", type=int, default=None,
                         help="并行计算用几个进程处理需要重算的台站；不填=不并行(串行)，0=自动用CPU核数")
    d = weighting.DEFAULT_CONFIG
    parser.add_argument("--interp", default=d["method"], choices=list(weighting.METHOD_LABELS),
                         help="网格插值方法: idw_paper=默认IDW(w=1/d^p，线性空间，用 --idw-p 设幂次；默认) / "
                              "idw=逆方差加权(1/RMSE² × 距离衰减) / "
                              "gp=ShakeMap式高斯过程(空间相关+观测噪声)")
    parser.add_argument("--idw-kernel", default=d["kernel"], choices=["shepard", "gaussian"],
                         help="idw 的距离衰减核: shepard(反距离) / gaussian(高斯)")
    parser.add_argument("--idw-p", type=float, default=d["p"], help="idw Shepard 幂次 p，常取 1~2")
    parser.add_argument("--idw-h-km", type=float, default=d["h_km"], help="idw Shepard 平滑长度 h (km)")
    parser.add_argument("--idw-L-km", type=float, default=d["L_km"], help="idw 高斯核相关长度 L (km)")
    parser.add_argument("--gp-b-km", type=float, default=d["b_km"],
                         help="gp 相关距离 b (km)，ρ(h)=exp(-3h/b)，越大越平滑")
    parser.add_argument("--gp-noise", type=float, default=d["noise_rel"],
                         help="gp 观测噪声标准差 / 数据整体标准差")
    parser.add_argument("--font", default=None,
                         help='手动指定中文字体名，如 "Microsoft YaHei"；不填则自动从 '
                              "Google Sans Flex / 苹方 PingFang / 微软雅黑 里挑一个")
    parser.add_argument("--list-fonts", action="store_true",
                         help="只列出本机可用的中文字体（三个候选里装了哪些），然后退出")
    parser.add_argument("--start", default=None,
                         help='统计时段起点（北京时间，按整点），如 "2026-08-31 08:00"；与 --end 一起用')
    parser.add_argument("--end", default=None, help='统计时段终点（北京时间，不含），如 "2026-08-31 20:00"')
    parser.add_argument("--recent-hours", type=float, default=None,
                         help="统计最新数据往前这么多小时；不给 --start/--end/--recent-hours 时为最新一天")
    parser.add_argument("--region", default=gu.ALL_REGION,
                         help=f"区域：{gu.ALL_REGION}（默认）或区名，如 浦东新区")
    args = parser.parse_args()

    if args.list_fonts:
        usable = cjk_fonts.list_usable_cjk_fonts()
        print("本机可用的中文字体（按优先级）:")
        print("\n".join(f"  - {f}" for f in usable) if usable
              else "  （三个候选字体一个都没装，中文会显示成方块）")
        return

    # --vmax 既接受数字，也接受 "auto"
    auto_vmax = args.auto_vmax
    vmax_value = None
    if args.vmax is not None:
        if str(args.vmax).strip().lower() == AUTO_VMAX:
            auto_vmax = True
        else:
            try:
                vmax_value = float(args.vmax)
            except ValueError:
                parser.error(f"--vmax 只能是数字或者 '{AUTO_VMAX}'，收到: {args.vmax!r}")
    if auto_vmax and vmax_value is not None:
        print(f"[提示] 同时给了 --vmax {vmax_value:g} 和自适应选项，以自适应为准。", file=sys.stderr)
        vmax_value = None

    weighting.set_active({
        "method": args.interp, "kernel": args.idw_kernel, "p": args.idw_p,
        "h_km": args.idw_h_km, "L_km": args.idw_L_km,
        "b_km": args.gp_b_km, "noise_rel": args.gp_noise,
    })

    if args.region != gu.ALL_REGION and args.region not in gu.district_names():
        parser.error(f"未知区域：{args.region}（可选：{gu.ALL_REGION}、{'、'.join(gu.district_names())}）")
    time_range = None
    if args.start or args.end:
        if not (args.start and args.end):
            parser.error("--start 和 --end 需要同时给出")
        try:
            time_range = (parse_beijing_time(args.start), parse_beijing_time(args.end))
        except ValueError as e:
            parser.error(str(e))
        if time_range[1] <= time_range[0]:
            parser.error("--end 必须晚于 --start")

    try:
        result = run_render(
            folder=args.folder, metric=args.metric, vmax=vmax_value,
            clip_outside=args.clip_outside, out_path=args.out, state_dir=args.state_dir,
            bandpass=BANDPASS, recursive=not args.no_recursive, force=args.force,
            colormap=args.colormap, workers=args.workers,
            auto_vmax=auto_vmax, auto_vmax_percentile=args.auto_vmax_percentile,
            font=args.font, time_range=time_range, recent_hours=args.recent_hours,
            region=args.region, station_xml=args.station_xml,
        )
    except (FileNotFoundError, RuntimeError) as e:
        print(str(e), file=sys.stderr)
        sys.exit(1)

    stats = result["stats"]
    print(f"\n本次运行时间: {stats['time']}")
    print(f"统计时段: {stats['time_range_text']}  |  区域: {result['region']}"
          f"（区内台站 {result['n_in_region']} 个）")
    print(f"台站总数: {stats['n_total']}  |  台站: 复用缓存 {stats['n_cached']}，"
          f"新计算 {stats['n_recomputed']}，失败跳过 {stats['n_failed']}")
    if stats["new_keys"]:
        print("新增台站:", ", ".join(stats["new_keys"]))
    if stats["recomputed_keys"]:
        print("数据有更新、重新计算的台站:", ", ".join(stats["recomputed_keys"]))
    vmx = (f"，台站最大 {format_value(args.metric, result['value_max'])}"
           if result["value_max"] is not None else "，区内无台站")
    scale = f"自适应(P{args.auto_vmax_percentile:g}{vmx})" if result["vmax_mode"] == "auto" else "固定值"
    print(f"色标范围: {result['vmin']:g} ~ {format_value(args.metric, result['vmax'])}  [{scale}]")
    if result["n_uncalibrated"]:
        print(f"[警告] {result['n_uncalibrated']} 个台站未标定为物理单位，未参与本次插值")
    info = weighting.get_last_info()
    if info is not None:
        loo = (f"，留一法 RMSE {info['loo_rmse']:.3f}（{info.get('loo_space', info['space'])} 空间）"
               if info["loo_rmse"] is not None else "")
        print(f"插值方法: {weighting.METHOD_LABELS[info['method']]}{loo}")
    print(f"\n热力图已保存: {result['out_path']}")


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""
weighting.py
------------
网格点 <- 多个台站(数据源) 的加权融合，提供两种可在网页上切换的方法：

1) "idw"  逆方差(逆 RMSE^2) × 距离衰减 加权平均
       I(x) = sum_i w_i(x) * v_i / sum_i w_i(x)
       w_i(x) = 1/sigma_i^2 * f(d_i(x))
       f 可选  Shepard : (d^2 + h^2)^(-p/2)
               Gaussian: exp(-d^2 / (2 L^2))
   sigma_i 是第 i 个数据源的误差 RMSE。台站类型相同时默认全部相等，
   此时逆方差因子在归一化后抵消；传入 sigma_i 数组后它才起作用。

2) "gp"   ShakeMap 4.x 风格的高斯过程 / 简单克里金（Worden et al. 2018）
       y_hat(x) = mu + k(x)^T (K + R)^-1 (z - mu)
       K_ij = sigma_p^2 * rho(d_ij),  rho(h) = exp(-3h / b)   (Jayaram & Baker 2009)
       R    = diag(观测噪声方差)
   与 USGS 的区别：ShakeMap 的先验均值 mu(x) 来自 GMPE（需要震级、震中、场地条件），
   本程序没有这些输入，所以 mu 取为常数，并用广义最小二乘(GLS)从数据估计。
   远离所有台站时结果回归到 mu。

3) "idw_paper"  默认 IDW：标准反距离加权（即论文采用的方法，也是默认方法；与方法 1 的区别见下）
       V(x) = sum_i w_i V_i / sum_i w_i,   w_i = 1 / d_i^p     （取 p = 2）
   - 在线性空间做算术加权平均（PGA/RMS 也不取对数）
   - 权重严格为 1/d^p，没有平滑长度 h，也没有 1/sigma^2 因子
   - 网格点恰好落在台站上时，距离取下限 1 mm，结果精确等于该台站值
   方法 1 在 PGA/RMS 上是几何加权平均，数值会略低。
   内部键名保留 "idw_paper"，以兼容已有的命令行脚本和网页配置。

方法 1、2 中 PGA / RMS 这类恒正且近似对数正态的量，在 ln 空间内融合后再取 exp；
主频在线性空间融合。ln 空间要求指标 > 0，所以方法 1、2 里 PGA/RMS ≤ 0 的台站不参与插值
（权重为 0）；默认 IDW 在线性空间，0 值台站照常参与。所有被剔除的台站下标记录在
get_last_info()["dropped_idx"]，调用方应当提示给用户。
留一法 RMSE 对 PGA/RMS 统一按 ln 空间报告（info["loo_space"]），三种方法可直接比较。

使用方式（accel_heatmap.py 里已接入）：
    import weighting
    # 坐标已是 UTM 米制时：
    zz = weighting.interpolate_grid(gx, gy, sx, sy, values, metric=metric, coords="xy_m")
    # 坐标是经纬度时（默认）：
    zz = weighting.interpolate_grid(glon, glat, lons, lats, values, metric=metric)
gx, gy 为网格坐标数组（任意形状），其余为台站一维数组。
"""
from __future__ import annotations

import threading
from typing import Optional

import numpy as np

# ---------------------------------------------------------------- 配置

DEFAULT_CONFIG = {
    "method": "idw_paper",  # "idw_paper"(默认 IDW) | "idw" | "gp"
    # --- idw ---
    "kernel": "shepard",    # "shepard" | "gaussian"
    "p": 2.0,               # Shepard / 默认 IDW 的幂次，常取 1~2（默认 2）
    "h_km": 1.0,            # Shepard 平滑长度，避免网格点与台站重合时权重无穷大
    "L_km": 10.0,           # Gaussian 相关长度
    # --- gp ---
    "b_km": 10.0,           # 相关距离 rho(h)=exp(-3h/b)，b 越大场越平滑
    "noise_rel": 0.2,       # 观测噪声标准差 / 数据整体标准差
}

METHOD_LABELS = {"idw_paper": "默认IDW(1/dᵖ)", "idw": "逆方差加权(IDW)", "gp": "ShakeMap高斯过程"}

_PAPER_D2_FLOOR = (1e-6) ** 2   # 默认 IDW 的距离下限：1e-6 km = 1 mm，防止 d=0 除零

# 取 ln 后再融合的指标
LOG_METRICS = {"pga", "rms", "rms1s", "rms10s", "pgv"}

_ACTIVE = dict(DEFAULT_CONFIG)
_LAST_INFO: Optional[dict] = None
_LOCK = threading.Lock()


def normalize_config(raw: Optional[dict]) -> dict:
    """把前端传来的字典整理成合法配置（缺项补默认值、类型转换、范围夹紧）。"""
    cfg = dict(DEFAULT_CONFIG)
    raw = raw or {}

    if raw.get("method") in METHOD_LABELS:
        cfg["method"] = raw["method"]
    if raw.get("kernel") in ("shepard", "gaussian"):
        cfg["kernel"] = raw["kernel"]

    def _num(key, lo, hi):
        try:
            v = float(raw.get(key))
        except (TypeError, ValueError):
            return
        if np.isfinite(v):
            cfg[key] = min(max(v, lo), hi)

    _num("p", 0.5, 6.0)
    _num("h_km", 0.01, 100.0)
    _num("L_km", 0.1, 1000.0)
    _num("b_km", 0.1, 1000.0)
    _num("noise_rel", 0.01, 5.0)
    return cfg


def set_active(cfg: Optional[dict]) -> None:
    """网页每次渲染前调用，设置本次渲染使用的方法与参数，并清空上一次的诊断信息。"""
    global _ACTIVE, _LAST_INFO
    with _LOCK:
        _ACTIVE = normalize_config(cfg)
        _LAST_INFO = None


def get_active() -> dict:
    with _LOCK:
        return dict(_ACTIVE)


def get_last_info() -> Optional[dict]:
    """最近一次 interpolate_grid 的诊断信息；若从未被调用则为 None。"""
    with _LOCK:
        return None if _LAST_INFO is None else dict(_LAST_INFO)


# ---------------------------------------------------------------- 几何

_R_EARTH_KM = 6371.0088


def _to_km(lon, lat, lon0, lat0):
    """局部等距圆柱投影：上海这种几十~百公里范围内误差可忽略。"""
    x = np.radians(np.asarray(lon, float) - lon0) * _R_EARTH_KM * np.cos(np.radians(lat0))
    y = np.radians(np.asarray(lat, float) - lat0) * _R_EARTH_KM
    return x, y


def _pairwise_d2(ax, ay, bx, by):
    """a 组点(m) 到 b 组点(n) 的距离平方矩阵 (m, n)。"""
    dx = ax[:, None] - bx[None, :]
    dy = ay[:, None] - by[None, :]
    return dx * dx + dy * dy


# ---------------------------------------------------------------- 方法 1：IDW


def _idw_logw(d2, cfg, log_inv_var):
    """返回对数权重 log w_i(x)，形状 (m, n)。用对数形式防止高斯核下溢为 0。"""
    if cfg["method"] == "idw_paper":
        logf = -0.5 * cfg["p"] * np.log(np.maximum(d2, _PAPER_D2_FLOOR))
    elif cfg["kernel"] == "gaussian":
        logf = -d2 / (2.0 * cfg["L_km"] ** 2)
    else:
        logf = -0.5 * cfg["p"] * np.log(d2 + cfg["h_km"] ** 2)
    return logf + log_inv_var[None, :]


def _idw_apply(d2, y, cfg, log_inv_var):
    logw = _idw_logw(d2, cfg, log_inv_var)
    logw -= logw.max(axis=1, keepdims=True)      # 每行减最大值，数值稳定，不改变归一化结果
    w = np.exp(logw)
    return (w @ y) / w.sum(axis=1)


def _idw_loo_residuals(sx, sy, y, cfg, log_inv_var):
    d2 = _pairwise_d2(sx, sy, sx, sy)
    logw = _idw_logw(d2, cfg, log_inv_var)
    np.fill_diagonal(logw, -np.inf)               # 留一：把自己的权重置 0
    logw -= logw.max(axis=1, keepdims=True)
    w = np.exp(logw)
    pred = (w @ y) / w.sum(axis=1)
    return y - pred


# ---------------------------------------------------------------- 方法 2：高斯过程


def _rho(d_km, b_km):
    return np.exp(-3.0 * d_km / b_km)


def _gp_fit(sx, sy, y, cfg, sigma_rel):
    """返回 (mu, alpha, sigma_p, A_inv_diag_resid_loo)。"""
    n = y.size
    sigma_p = max(float(np.std(y)), 1e-6)
    noise_var = (cfg["noise_rel"] * sigma_p * sigma_rel) ** 2
    d = np.sqrt(_pairwise_d2(sx, sy, sx, sy))
    A = sigma_p ** 2 * _rho(d, cfg["b_km"]) + np.diag(noise_var)

    # GLS 常数均值：mu = 1^T A^-1 z / 1^T A^-1 1   （台站成团时比算术平均更合理）
    sol = np.linalg.solve(A, np.column_stack([np.ones(n), y]))
    inv1, invz = sol[:, 0], sol[:, 1]
    mu = float(invz.sum() / inv1.sum())

    alpha = np.linalg.solve(A, y - mu)

    # 留一残差（Rasmussen & Williams 式 5.12）：e_i = [A^-1 (z-mu)]_i / [A^-1]_ii
    A_inv_diag = np.diag(np.linalg.inv(A))
    loo_res = alpha / A_inv_diag
    return mu, alpha, sigma_p, loo_res


def _gp_predict(gx_km, gy_km, sx, sy, mu, alpha, sigma_p, b_km, chunk=40000):
    flat_x, flat_y = gx_km.ravel(), gy_km.ravel()
    out = np.empty(flat_x.size)
    for s in range(0, flat_x.size, chunk):
        e = s + chunk
        d = np.sqrt(_pairwise_d2(flat_x[s:e], flat_y[s:e], sx, sy))
        out[s:e] = mu + (sigma_p ** 2 * _rho(d, b_km)) @ alpha
    return out.reshape(gx_km.shape)


# ---------------------------------------------------------------- 对外入口


def interpolate_grid(gx, gy, st_x, st_y, st_vals, metric: Optional[str] = None,
                     cfg: Optional[dict] = None, sigma_i=None, coords: str = "lonlat"):
    """
    gx, gy   : 网格坐标，任意形状（例如 meshgrid 的结果）
    st_x/st_y/st_vals : 台站一维数组（坐标、指标值）
    coords   : "lonlat" = 坐标为经纬度(度)，内部做局部等距投影；
               "xy_m"   = 坐标已是米制投影坐标（如 UTM），直接换算为 km 使用
    metric   : "pga"/"rms"/"freq"，决定是否在 ln 空间融合
    cfg      : 方法与参数；None 时使用网页设置的当前配置 (set_active)
    sigma_i  : 可选，每个数据源的相对误差(RMSE 比值)，默认全 1
    返回      : 与 gx 同形状的数组（原始物理单位）
    """
    cfg = normalize_config(cfg) if cfg is not None else get_active()

    gx = np.asarray(gx, float)
    gy = np.asarray(gy, float)
    lon = np.asarray(st_x, float).ravel()
    lat = np.asarray(st_y, float).ravel()
    val = np.asarray(st_vals, float).ravel()

    is_paper = cfg["method"] == "idw_paper"
    ok = np.isfinite(lon) & np.isfinite(lat) & np.isfinite(val)
    log_metric = metric in LOG_METRICS           # 该指标恒正、适合按 ln 比较误差
    use_log = log_metric and not is_paper        # 默认 IDW 在线性空间融合
    if use_log:                                  # 只有取 ln 的方法才要求指标 > 0；默认 IDW 在线性空间，0 是合法值
        ok &= val > 0
    sig = (np.ones(val.size) if (sigma_i is None or is_paper)
           else np.asarray(sigma_i, float).ravel())
    ok &= np.isfinite(sig) & (sig > 0)
    n_input = val.size
    dropped_idx = np.flatnonzero(~ok).tolist()      # 被剔除（权重为0）的台站在输入数组中的下标
    lon, lat, val, sig = lon[ok], lat[ok], val[ok], sig[ok]
    n = val.size
    if n == 0:
        raise ValueError("没有可用于插值的有效台站数据")

    y = np.log(val) if use_log else val

    if coords == "xy_m":
        x0, y0 = float(lon.mean()), float(lat.mean())
        sx, sy = (lon - x0) / 1000.0, (lat - y0) / 1000.0
        gxk, gyk = (gx - x0) / 1000.0, (gy - y0) / 1000.0
    elif coords == "lonlat":
        lon0, lat0 = float(lon.mean()), float(lat.mean())
        sx, sy = _to_km(lon, lat, lon0, lat0)
        gxk, gyk = _to_km(gx, gy, lon0, lat0)
    else:
        raise ValueError(f"coords 只能是 'lonlat' 或 'xy_m'，收到 {coords!r}")

    info = {"method": cfg["method"], "n_stations": int(n), "n_input": int(n_input),
            "dropped_idx": dropped_idx,
            "space": "ln" if use_log else "linear",            # 融合所在空间
            "loo_space": "ln" if log_metric else "linear",     # 留一法 RMSE 所在空间
            "loo_rmse": None}

    if n == 1:
        field_y = np.full(gx.shape, y[0])
    elif cfg["method"] == "gp":
        mu, alpha, sigma_p, loo = _gp_fit(sx, sy, y, cfg, sig)
        field_y = _gp_predict(gxk, gyk, sx, sy, mu, alpha, sigma_p, cfg["b_km"])
        info.update(mu=mu, sigma_prior=sigma_p)
        if n >= 3:
            info["loo_rmse"] = float(np.sqrt(np.mean(loo ** 2)))
    else:
        log_inv_var = -2.0 * np.log(sig)          # log(1/sigma_i^2)
        d2 = _pairwise_d2(gxk.ravel(), gyk.ravel(), sx, sy) if gxk.size * n <= 8_000_000 else None
        if d2 is not None:
            field_y = _idw_apply(d2, y, cfg, log_inv_var).reshape(gx.shape)
        else:                                      # 网格很大时分块，控制内存
            flat_x, flat_y = gxk.ravel(), gyk.ravel()
            out = np.empty(flat_x.size)
            step = max(1, 8_000_000 // n)
            for s in range(0, flat_x.size, step):
                dd = _pairwise_d2(flat_x[s:s + step], flat_y[s:s + step], sx, sy)
                out[s:s + step] = _idw_apply(dd, y, cfg, log_inv_var)
            field_y = out.reshape(gx.shape)
        if n >= 3:
            res = _idw_loo_residuals(sx, sy, y, cfg, log_inv_var)
            if is_paper and log_metric:
                # 线性空间的预测值 = 实测 - 残差；换成 ln 残差，才能和另外两种方法比。
                # 实测值或预测值为 0 的台站取不了 ln，不计入这个 RMSE。
                pred = val - res
                good = (val > 0) & (pred > 0)
                res = np.log(val[good]) - np.log(pred[good])
            if res.size >= 3:
                info["loo_rmse"] = float(np.sqrt(np.mean(res ** 2)))

    global _LAST_INFO
    with _LOCK:
        _LAST_INFO = info

    return np.exp(field_y) if use_log else field_y

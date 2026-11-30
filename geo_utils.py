# -*- coding: utf-8 -*-
"""
geo_utils.py
------------
上海边界加载 + 经纬度<->本地米制坐标投影 + 比例尺绘制。

坐标到真实距离的比例：
    使用 UTM 51N (EPSG:32651，中央经线123°E) 作为本地投影坐标系。
    上海全境 (120.86E-121.90E, 30.69N-31.85N) 完整落在该投影带内，
    投影后 x/y 单位为“米”，与真实地表距离的比例误差 < 0.1%（УTM在带内的
    尺度因子畸变很小），因此可以直接用投影坐标算欧氏距离当作真实距离，
    不需要额外换算系数，也不依赖任何在线地图/瓦片服务。

边界数据来源：
    data/shanghai_boundary.geojson 是本地文件（已经从公开 geojson 数据
    离线处理好，只保留上海市域的融合轮廓，做过 simplify 瘦身），
    运行时不需要联网。它只用于在图上画出海岸线/市域轮廓作为地理参照，
    不含道路信息，符合“可以没有道路信息”的要求。
    注意：这份轮廓的行政区划边界年代较早（部分区县名称是老名称，如
    “川沙县/南汇县”），但外轮廓（海岸线+市域边界）本身不受行政区划
    调整影响。现在它只在区县文件缺失时作为后备：
    data/shanghai_districts.geojson 是现行 16 个区的边界（DataV.GeoAtlas，GCJ-02 已转 WGS84），
    区域选择、市域轮廓、"区域外不绘制"的裁剪都用它（见文件末尾"区县边界"一节）。
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from matplotlib.path import Path as MplPath
from pyproj import Transformer

DATA_DIR = Path(__file__).parent / "data"
# 旧版市域轮廓（只在区县文件缺失时作为后备；原来的简化版轮廓已删除）
BOUNDARY_PATH = DATA_DIR / "shanghai_boundary_detailed.geojson"

# 本地投影：WGS84 经纬度 -> UTM 51N（米）
_TO_LOCAL = Transformer.from_crs("EPSG:4326", "EPSG:32651", always_xy=True)
_TO_LONLAT = Transformer.from_crs("EPSG:32651", "EPSG:4326", always_xy=True)


def boundary_path(simplify: bool = False) -> Path:
    """旧版市域轮廓文件路径（simplify 参数仅为兼容旧调用保留，已无简化版）。"""
    return BOUNDARY_PATH


def lonlat_to_xy(lon, lat):
    """经纬度(度) -> 本地投影坐标(米)。lon/lat 可以是标量或数组。"""
    x, y = _TO_LOCAL.transform(lon, lat)
    return np.asarray(x, dtype=float), np.asarray(y, dtype=float)


def xy_to_lonlat(x, y):
    """本地投影坐标(米) -> 经纬度(度)。"""
    lon, lat = _TO_LONLAT.transform(x, y)
    return np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)


def _iter_polygon_rings(geom):
    """遍历 GeoJSON geometry（Polygon / MultiPolygon）里所有的外环坐标表。"""
    gtype = geom["type"]
    coords = geom["coordinates"]
    if gtype == "Polygon":
        polys = [coords]
    elif gtype == "MultiPolygon":
        polys = coords
    else:
        raise ValueError(f"不支持的几何类型: {gtype}")
    for poly in polys:
        # poly[0] 是外环，poly[1:] 是内环（孔洞），这里外环内环都画出来即可
        for ring in poly:
            yield ring


def load_boundary_rings_lonlat(path: Path = BOUNDARY_PATH):
    """读取本地上海边界 geojson，返回若干个环的经纬度坐标数组列表。"""
    with open(path, encoding="utf-8") as f:
        gj = json.load(f)
    rings = []
    for feat in gj["features"]:
        for ring in _iter_polygon_rings(feat["geometry"]):
            arr = np.asarray(ring, dtype=float)  # (N, 2) -> lon, lat
            rings.append(arr)
    return rings


def load_boundary_rings_xy(path: Path = BOUNDARY_PATH):
    """同上，但返回投影后的米制坐标（更适合和台站/网格一起画图、算比例尺）。"""
    rings_ll = load_boundary_rings_lonlat(path)
    rings_xy = []
    for ring in rings_ll:
        x, y = lonlat_to_xy(ring[:, 0], ring[:, 1])
        rings_xy.append(np.column_stack([x, y]))
    return rings_xy


def boundary_bounds_xy(path: Path = BOUNDARY_PATH):
    """上海边界在本地投影坐标系下的包围盒 (minx, miny, maxx, maxy)，单位米。"""
    rings = load_boundary_rings_xy(path)
    all_pts = np.vstack(rings)
    return (
        float(all_pts[:, 0].min()),
        float(all_pts[:, 1].min()),
        float(all_pts[:, 0].max()),
        float(all_pts[:, 1].max()),
    )


def draw_boundary(ax, path: Path = BOUNDARY_PATH, color="black", lw=1.1, zorder=5):
    """在给定的 matplotlib Axes（坐标单位=米）上画出上海轮廓线。"""
    for ring in load_boundary_rings_xy(path):
        ax.plot(ring[:, 0], ring[:, 1], color=color, linewidth=lw, zorder=zorder)


def draw_scalebar(ax, length_km=20, loc=(0.06, 0.06), color="black"):
    """
    在 Axes 上画一个真实比例尺（Axes 坐标系为米），因为坐标系本身就是
    等距投影，比例尺长度直接按“米”换算即可，不需要再单独标定比例。
    loc: 比例尺左端点在 Axes 坐标（0~1，相对坐标）中的位置。
    """
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    x0 = xlim[0] + loc[0] * (xlim[1] - xlim[0])
    y0 = ylim[0] + loc[1] * (ylim[1] - ylim[0])
    length_m = length_km * 1000.0

    ax.plot([x0, x0 + length_m], [y0, y0], color=color, linewidth=3, zorder=10,
             solid_capstyle="butt")
    # 端点竖线
    tick_h = 0.01 * (ylim[1] - ylim[0])
    for xx in (x0, x0 + length_m):
        ax.plot([xx, xx], [y0 - tick_h, y0 + tick_h], color=color, linewidth=1.5, zorder=10)
    ax.text(x0 + length_m / 2, y0 + 2 * tick_h, f"{length_km:g} km",
             ha="center", va="bottom", fontsize=9, color=color, zorder=10)


# ---------------------------------------------------------------- 经纬度坐标轴版本
# 上面几个函数的坐标系是投影米制(UTM)，适合算距离/IDW；下面这几个是给
# "坐标轴直接显示经纬度" 的画图场景用的——距离计算仍然在米制坐标系里做，
# 只是画图前把结果转换回经纬度，比例尺也是先在米制下量出真实长度，
# 再换算成对应的经度跨度画出来，因此比例尺依然是"真实距离"，不是拍脑袋的。

def boundary_bounds_lonlat(path: Path = BOUNDARY_PATH):
    """上海边界的经纬度包围盒 (minlon, minlat, maxlon, maxlat)。"""
    rings = load_boundary_rings_lonlat(path)
    all_pts = np.vstack(rings)
    return (
        float(all_pts[:, 0].min()),
        float(all_pts[:, 1].min()),
        float(all_pts[:, 0].max()),
        float(all_pts[:, 1].max()),
    )


def draw_boundary_lonlat(ax, path: Path = BOUNDARY_PATH, color="black", lw=1.1, zorder=5):
    """在坐标轴为经纬度(度)的 Axes 上画出上海轮廓线。"""
    for ring in load_boundary_rings_lonlat(path):
        ax.plot(ring[:, 0], ring[:, 1], color=color, linewidth=lw, zorder=zorder)


def km_to_lon_span(length_km: float, ref_lon: float, ref_lat: float) -> float:
    """
    在 ref_lat 纬度附近，真实距离 length_km 对应多少经度跨度(度)。
    做法：以(ref_lon, ref_lat)为起点，在投影坐标系里往东走 length_km，
    再转换回经纬度，两者经度差就是答案——这样比直接用
    111.32*cos(lat) 近似公式更准确，且和整个项目统一用同一套投影。
    """
    x0, y0 = lonlat_to_xy(ref_lon, ref_lat)
    x1 = float(x0) + length_km * 1000.0
    lon1, _ = xy_to_lonlat(x1, float(y0))
    return float(lon1) - ref_lon


def draw_scalebar_lonlat(ax, length_km=20, loc=(0.06, 0.06), color="black"):
    """在经纬度坐标轴的 Axes 上画比例尺；长度先按真实公里数换算成经度跨度。"""
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    lon0 = xlim[0] + loc[0] * (xlim[1] - xlim[0])
    lat0 = ylim[0] + loc[1] * (ylim[1] - ylim[0])
    lon_span = km_to_lon_span(length_km, lon0, lat0)

    ax.plot([lon0, lon0 + lon_span], [lat0, lat0], color=color, linewidth=3, zorder=10,
             solid_capstyle="butt")
    tick_h = 0.01 * (ylim[1] - ylim[0])
    for xx in (lon0, lon0 + lon_span):
        ax.plot([xx, xx], [lat0 - tick_h, lat0 + tick_h], color=color, linewidth=1.5, zorder=10)
    ax.text(lon0 + lon_span / 2, lat0 + 2 * tick_h, f"{length_km:g} km",
             ha="center", va="bottom", fontsize=9, color=color, zorder=10)


def xy_mesh_to_lonlat(grid_x: np.ndarray, grid_y: np.ndarray):
    """把米制网格坐标(2D数组)整体转换回经纬度网格，供 pcolormesh 经纬度坐标轴用。"""
    lon, lat = _TO_LONLAT.transform(grid_x, grid_y)
    return np.asarray(lon, dtype=float), np.asarray(lat, dtype=float)


# ---------------------------------------------------------------- 区域裁剪（区域外不绘制）
# 轮廓 geojson 里有多个环（大陆、崇明岛、长兴岛、横沙岛……），也可能有孔洞；
# 这里统一按"奇偶规则"处理：落在奇数个环里的点算区域内，偶数个环里算区域外。

def _closed(ring: np.ndarray) -> np.ndarray:
    """保证环首尾相接（matplotlib 的 closed=True 会丢掉最后一个顶点）。"""
    return ring if np.allclose(ring[0], ring[-1]) else np.vstack([ring, ring[:1]])


def inside_boundary_mask(lon, lat, path: Path = BOUNDARY_PATH) -> np.ndarray:
    """
    判断经纬度点是否在上海市域内，返回与 lon/lat 同形状的布尔数组。
    lon/lat 可以是网格（2D），用于"只统计区域内的值"来定色标上限等。
    """
    return inside_rings_mask(lon, lat, load_boundary_rings_lonlat(path))


def inside_rings_mask(lon, lat, rings) -> np.ndarray:
    """同 inside_boundary_mask，但直接给定若干个经纬度环（例如某个区的边界）。"""
    lon = np.asarray(lon, dtype=float)
    lat = np.asarray(lat, dtype=float)
    pts = np.column_stack([lon.ravel(), lat.ravel()])
    inside = np.zeros(len(pts), dtype=bool)
    for ring in rings:
        inside ^= MplPath(_closed(ring)).contains_points(pts)   # 奇偶规则：逐环取异或
    return inside.reshape(lon.shape)


def boundary_clip_path(path: Path = BOUNDARY_PATH) -> MplPath:
    """
    把全部轮廓环合成一条 matplotlib 复合路径（经纬度坐标），用来给热力图做裁剪：
        mesh.set_clip_path(gu.boundary_clip_path(), ax.transData)
    裁剪是矢量的，边缘跟轮廓线完全贴合，不会像"按格子置空"那样出现锯齿/溢出。
    """
    return rings_clip_path(load_boundary_rings_lonlat(path))


def rings_clip_path(rings) -> MplPath:
    """
    把若干个经纬度环合成一条复合裁剪路径。
    matplotlib 按非零环绕规则填充裁剪区域，所以这里按嵌套深度统一环的方向：
    外环(偶数层)逆时针，孔洞(奇数层)顺时针，孔洞才能被正确挖掉。
    """
    rings = [_closed(np.asarray(r, dtype=float)) for r in rings]
    oriented = []
    for i, ring in enumerate(rings):
        probe = ring[:1]
        depth = sum(bool(MplPath(r).contains_points(probe)[0])
                    for j, r in enumerate(rings) if j != i)
        x, y = ring[:, 0], ring[:, 1]
        area = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))  # >0 为逆时针
        want_ccw = depth % 2 == 0
        oriented.append(ring if (area > 0) == want_ccw else ring[::-1])
    return MplPath.make_compound_path(*[MplPath(r, closed=True) for r in oriented])


# ---------------------------------------------------------------- 区县边界（区域选择）
# data/shanghai_districts.geojson：上海 16 个区的现行边界，来自 DataV.GeoAtlas
# （https://geo.datav.aliyun.com/areas_v3/bound/310000_full.json），原数据为 GCJ-02 坐标，
# 已离线转换为 WGS84（与台站坐标一致），运行时不需要联网。
DISTRICTS_PATH = DATA_DIR / "shanghai_districts.geojson"
ALL_REGION = "全域"
_DISTRICTS_CACHE: dict | None = None
_HOLE_RINGS: set = set()        # 区县数据里属于"孔洞"（GeoJSON 内环）的环的 id()


def load_districts() -> dict[str, list[np.ndarray]]:
    """{区名: [经纬度环, ...]}，按行政区划代码排序；文件不存在时返回空字典。"""
    global _DISTRICTS_CACHE
    if _DISTRICTS_CACHE is None:
        out: dict[str, list[np.ndarray]] = {}
        if DISTRICTS_PATH.exists():
            gj = json.loads(DISTRICTS_PATH.read_text(encoding="utf-8"))
            feats = sorted(gj["features"], key=lambda f: str(f["properties"].get("adcode", "")))
            for f in feats:
                geom = f["geometry"]
                polys = geom["coordinates"] if geom["type"] == "MultiPolygon" else [geom["coordinates"]]
                rings = []
                for poly in polys:
                    for i, ring in enumerate(poly):
                        arr = np.asarray(ring, dtype=float)
                        if i > 0:
                            _HOLE_RINGS.add(id(arr))
                        rings.append(arr)
                out[f["properties"]["name"]] = rings
        _DISTRICTS_CACHE = out
    return _DISTRICTS_CACHE


def district_clip_path(rings) -> MplPath:
    """
    区县环（来自 load_districts）合成裁剪路径。外环/内环直接按 GeoJSON 结构确定，
    不用 rings_clip_path 的"顶点落在几个环里"来猜：相邻区县共用边界，顶点恰好落在
    邻区边界上时那种判断不可靠，会把整个区误当成孔洞挖掉。
    """
    out = []
    for r in rings:
        ring = _closed(np.asarray(r, dtype=float))
        x, y = ring[:, 0], ring[:, 1]
        ccw = 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y)) > 0
        want_ccw = id(r) not in _HOLE_RINGS
        out.append(ring if ccw == want_ccw else ring[::-1])
    return MplPath.make_compound_path(*[MplPath(r, closed=True) for r in out])


def district_names() -> list[str]:
    return list(load_districts())


def region_rings(region: str | None):
    """区名 -> 该区的环；None / "全域" / 未知区名 -> None（表示全市）。"""
    if not region or region == ALL_REGION:
        return None
    return load_districts().get(region)


def rings_bounds_xy(rings):
    """若干个经纬度环在米制坐标下的包围盒 (minx, miny, maxx, maxy)。"""
    pts = np.vstack(rings)
    x, y = lonlat_to_xy(pts[:, 0], pts[:, 1])
    return float(x.min()), float(y.min()), float(x.max()), float(y.max())


def draw_rings_lonlat(ax, rings, color="black", lw=1.1, zorder=5, **kw):
    for ring in rings:
        r = _closed(np.asarray(ring, dtype=float))
        ax.plot(r[:, 0], r[:, 1], color=color, linewidth=lw, zorder=zorder, **kw)

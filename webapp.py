# -*- coding: utf-8 -*-
"""
webapp.py
---------
本地网页控制台，两种模式：

  自动模式：数据目录固定（fetch_config.json 的 data_folder，默认 source/），不用手选。
            开启后在后台按间隔循环执行"抓取最新数据 → 计算新增/变化的台站小时时窗 → 渲染"，
            统计时段可选"当天 / 最近 1、6、24 小时"。
  手动模式：选一个固定的数据文件夹和起止时间（北京时间，按整点），用已有缓存汇总后渲染；
            区间内还没算过的台站日会在渲染时自动补算（进度显示在状态栏）。

两种模式共用一份按"台站 × 文件日"的小时时窗缓存（.render_state/render_cache.json），
自动模式算过的数据，手动模式选同一目录时直接复用。
两种模式都可以选择区域（全域 / 某个区）、指标、色标和插值方法；图片上悬停鼠标显示放大镜。

运行：
    pip install flask
    python webapp.py                     # http://127.0.0.1:5055
    python webapp.py --auto --interval 300   # 启动时直接开启自动模式，每 300 秒一轮
    python webapp.py --port 8080 --host 0.0.0.0
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory, Response

import accel_heatmap as ah
import fetcher
import geo_utils as gu
import station_io as sio
import weighting
from cache_store import RenderCache

APP_DIR = Path(__file__).parent
OUTPUT_DIR = APP_DIR / "web_output"
OUTPUT_DIR.mkdir(exist_ok=True)
STATE_DIR = APP_DIR / ".render_state"

app = Flask(__name__)

# 自动模式的统计时段：None = 最新一天（北京时间 0~24 点），数字 = 最新数据往前这么多小时
PERIODS = {"day": None, "1h": 1, "6h": 6, "24h": 24}
PERIOD_LABELS = {"day": "当天（最新一天）", "1h": "最近 1 小时", "6h": "最近 6 小时", "24h": "最近 24 小时"}
DEFAULT_INTERVAL_S = 300
MIN_INTERVAL_S = 30
KEEP_IMAGES_S = 600          # 不在历史记录里、且超过这么久的旧图片自动删除（自动模式会持续产生图片）

# --------------------------------------------------------------------------
# 全局状态（单用户本地使用：一把状态锁 + 一把渲染锁）
# --------------------------------------------------------------------------
STATE_LOCK = threading.Lock()
# 同一时刻只允许一个任务（抓取/计算/渲染）：weighting 的当前方法是模块级全局状态，
# matplotlib 和缓存文件也不支持并发写；自动循环和手动渲染撞在一起时排队执行。
RENDER_LOCK = threading.Lock()
# "终止"按钮：置位后，抓取在下一段请求前停下、计算立即结束子进程、不再绘图；
# 已抓到的数据和已算完的台站日照常保存。每个任务开始时清除。只终止当前任务，排队中的任务照常执行。
CANCEL = threading.Event()


def _common_defaults() -> dict:
    return {
        "region": gu.ALL_REGION,
        "metric": "pga",
        "vmax": None,
        "auto_vmax": True,        # 默认自适应色标：下限固定0，上限按数据自动定
        "clip_outside": False,
        "workers": 4,             # 每个进程约 300 MB 内存；0 = 按 CPU 核数
        "interp": dict(weighting.DEFAULT_CONFIG),
    }


STATE = {
    "job": {"status": "idle", "mode": None, "stage": "", "progress": None, "queued": 0},
    "auto": {
        "config": dict(_common_defaults(), period="day",
                       fetch=fetcher.is_configured(fetcher.load_config())),
        "running": False, "interval_sec": DEFAULT_INTERVAL_S, "next_run_time": None,
        "image_file": None, "message": "尚未运行", "last_time": None, "ok": None,
    },
    "manual": {
        "config": dict(_common_defaults(), folder=str((APP_DIR / "source").resolve()), station_xml="",
                       start=None, end=None),
        "image_file": None, "message": "尚未渲染", "last_time": None, "ok": None,
    },
    "fetch": {"status": "idle", "message": "尚未抓取", "last_time": None},
    "history": [],
}
SCHED = {"thread": None, "stop_event": None}


# --------------------------------------------------------------------------
# 配置整理
# --------------------------------------------------------------------------
def _common_from_body(body: dict, base: dict) -> dict:
    region = body.get("region", base.get("region"))
    if region not in gu.district_names():
        region = gu.ALL_REGION
    metric = body.get("metric", base.get("metric"))
    if metric not in ah.METRIC_CONFIG:
        metric = "pga"
    workers = body.get("workers", base.get("workers"))
    try:
        workers = None if workers in (None, "") else int(workers)
    except (TypeError, ValueError):
        workers = base.get("workers")
    vmax = body.get("vmax", base.get("vmax"))
    try:
        vmax = None if vmax in (None, "") else float(vmax)
    except (TypeError, ValueError):
        vmax = None
    return {
        "region": region,
        "metric": metric,
        "vmax": vmax,
        "auto_vmax": bool(body.get("auto_vmax", base.get("auto_vmax", True))),
        "clip_outside": bool(body.get("clip_outside", base.get("clip_outside", False))),
        "workers": workers,
        "interp": weighting.normalize_config(body.get("interp", base.get("interp"))),
    }


def _auto_config_from_body(body: dict) -> dict:
    base = STATE["auto"]["config"]
    cfg = _common_from_body(body, base)
    period = body.get("period", base.get("period"))
    cfg["period"] = period if period in PERIODS else "day"
    cfg["fetch"] = bool(body.get("fetch", base.get("fetch", False)))
    return cfg


def _manual_config_from_body(body: dict) -> dict:
    base = STATE["manual"]["config"]
    cfg = _common_from_body(body, base)
    cfg["folder"] = str(body.get("folder") or base.get("folder") or "").strip()
    # 指定 XML 模式：一个 StationXML 解析所有台站；空 = 每台站各自配 xml（页面上清空即关闭，不沿用旧值）
    cfg["station_xml"] = str(body.get("station_xml") or "").strip()
    cfg["start"] = body.get("start") or None
    cfg["end"] = body.get("end") or None
    return cfg


def _manual_range(cfg: dict):
    """手动模式的起止时间（北京时间文本）-> UTC 时间戳区间，按整点外扩；都没填 -> None（最新一天）。"""
    if not cfg.get("start") and not cfg.get("end"):
        return None
    if not (cfg.get("start") and cfg.get("end")):
        raise ValueError("起始时间和结束时间需要同时填写（或都留空表示最新一天）")
    t0 = ah.parse_beijing_time(cfg["start"])
    t1 = ah.parse_beijing_time(cfg["end"])
    t0 = math.floor(t0 / 3600.0) * 3600.0
    t1 = math.ceil(t1 / 3600.0) * 3600.0
    if t1 <= t0:
        raise ValueError("结束时间必须晚于起始时间")
    return t0, t1


def _auto_folder() -> Path:
    return fetcher.data_folder(fetcher.load_config())


# --------------------------------------------------------------------------
# 任务：抓取 → 计算 → 渲染
# --------------------------------------------------------------------------
def _set_job(**kw):
    with STATE_LOCK:
        STATE["job"].update(kw)


def _run_fetch_locked(folder: Path) -> str:
    """从服务器增量抓取数据（调用方需持有 RENDER_LOCK，避免边写文件边读）。返回一句摘要。"""
    cfg = fetcher.load_config()          # 每次重新读取，改了 fetch_config.json 不用重启
    with STATE_LOCK:
        STATE["fetch"].update(status="running", message="抓取中…")
    status, summary = "idle", None
    try:
        summary = fetcher.fetch_all(folder, STATE_DIR, cfg, cancel=CANCEL.is_set)
        if "_config" in summary["errors"]:
            status, text = "error", "抓取未执行：" + summary["errors"]["_config"]
        elif summary.get("cancelled"):
            text = (f"抓取中途停止：{summary['n_with_data']} 个台站写入了新数据（共 {summary['bytes'] / 1e6:.1f} MB，"
                    f"已保存），{summary.get('n_skipped', 0)} 个台站未开始")
        else:
            text = (f"{summary['n_ok']}/{summary['n_stations']} 个台站抓取成功，"
                    f"{summary['n_with_data']} 个有新数据，共 {summary['bytes'] / 1e6:.1f} MB，"
                    f"用时 {summary['elapsed_s']} s")
            if summary["n_failed"]:
                k, e = next(iter(summary["errors"].items()))
                text += f"；⚠ {summary['n_failed']} 个失败（如 {k}：{e}）"
                if summary["n_ok"] == 0:
                    status = "error"
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        status, text = "error", f"抓取出错：{e}"
    with STATE_LOCK:
        STATE["fetch"].update(status=status, message=text,
                              last_time=summary["time"] if summary else None)
    return text


def _run_job(mode: str, cfg: dict, force: bool = False):
    with STATE_LOCK:
        STATE["job"]["queued"] += 1
    try:
        with RENDER_LOCK:
            with STATE_LOCK:
                STATE["job"]["queued"] -= 1
            return _run_job_locked(mode, cfg, force)
    except BaseException:
        with STATE_LOCK:
            STATE["job"]["queued"] = max(0, STATE["job"]["queued"] - 1)
        raise


def _interp_text(result: dict) -> str:
    interp_cfg = weighting.get_active()
    label = weighting.METHOD_LABELS[interp_cfg["method"]]
    info = weighting.get_last_info()
    if info is None:
        text = f"⚠ 加权方法「{label}」未生效"
    elif info["loo_rmse"] is None:
        text = f"插值：{label}（台站少于3个，无法交叉验证）"
    else:
        text = f"插值：{label}，留一法 RMSE {info['loo_rmse']:.3f}（{info.get('loo_space', info['space'])} 空间）"
    if info is not None and info["n_input"] > info["n_stations"]:
        text += f"；⚠ {info['n_input'] - info['n_stations']} 个台站的指标≤0或无效，未参与插值"
    if result["n_uncalibrated"]:
        text += f"；⚠ {result['n_uncalibrated']} 个台站未标定为物理单位，未参与插值"
    return text


def _run_job_locked(mode: str, cfg: dict, force: bool):
    side = STATE[mode]
    fetch_text = None
    CANCEL.clear()
    _set_job(status="running", mode=mode, stage="准备", progress=None)
    try:
        if mode == "auto":
            folder = _auto_folder()
            if cfg.get("fetch") and fetcher.is_configured(fetcher.load_config()):
                _set_job(stage="抓取数据")
                fetch_text = _run_fetch_locked(folder)
                if CANCEL.is_set():
                    raise sio.Cancelled(fetch_text)
            time_range, recent_hours = None, PERIODS.get(cfg.get("period"))
            station_xml = fetcher.station_xml_path(fetcher.load_config())
        else:
            folder = Path(cfg["folder"]).expanduser()
            time_range, recent_hours = _manual_range(cfg), None
            station_xml = Path(cfg["station_xml"]).expanduser() if cfg.get("station_xml") else None

        _set_job(stage="计算台站指标")

        def progress(done, total, key):
            stage = ("正在终止…" if CANCEL.is_set()
                     else "绘制热力图" if done >= total else "计算台站指标")
            _set_job(progress={"done": done, "total": total, "key": key}, stage=stage)

        ts = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
        out_name = f"heatmap_{mode}_{cfg['metric']}_{ts}.png"     # 带毫秒，连续渲染不会互相覆盖
        weighting.set_active(cfg.get("interp"))
        result = ah.run_render(
            folder=folder, metric=cfg["metric"], vmax=cfg.get("vmax"),
            clip_outside=bool(cfg.get("clip_outside")), out_path=OUTPUT_DIR / out_name,
            state_dir=STATE_DIR, force=force, workers=cfg.get("workers"),
            auto_vmax=bool(cfg.get("auto_vmax", True)),
            time_range=time_range, recent_hours=recent_hours,
            region=cfg.get("region"), progress=progress, cancel=CANCEL.is_set,
            station_xml=station_xml,
        )
        stats = result["stats"]
        metric = cfg["metric"]
        if result["vmax_mode"] != "auto":
            note = "固定上限"
        elif result["value_max"] is None:
            note = "自适应"
        else:
            note = (("自适应，区内台站最大 " if result["region"] != gu.ALL_REGION else "自适应，台站最大 ")
                    + ah.format_value(metric, result["value_max"]))
        scale = f"{result.get('vmin', 0.0):g} ~ {ah.format_value(metric, result['vmax'])}（{note}）"
        region_text = (f"区域 {result['region']}（区内台站 {result['n_in_region']} 个"
                       + ("，数值全部来自区外台站插值" if result["n_in_region"] == 0 else "")
                       + "）") if result["region"] != gu.ALL_REGION else "区域 全域"
        calc = (f"复用 {stats['n_cached']}，新算 {stats['n_recomputed']}"
                + (f"，失败 {stats['n_failed']}" if stats["n_failed"] else "")
                + (f"；小时时窗：重算 {stats['n_windows_computed']}，复用 {stats['n_windows_reused']}"
                   if stats["n_recomputed"] else ""))
        interp_text = _interp_text(result)
        message = (f"完成：{stats['time_range_text']}；{region_text}；共 {stats['n_total']} 个台站（{calc}）；"
                   f"色标 {scale}；{interp_text}")
        with STATE_LOCK:
            side.update(image_file=out_name, message=message, last_time=stats["time"], ok=True)
            STATE["job"].update(status="idle", stage="", progress=None)
            STATE["history"].insert(0, {
                "time": stats["time"], "mode": mode, "metric": metric, "region": result["region"],
                "range": stats["time_range_text"], "image_file": out_name,
                "n_total": stats["n_total"], "n_recomputed": stats["n_recomputed"],
                "n_cached": stats["n_cached"], "scale": scale, "interp": interp_text,
                "fetch": fetch_text,
            })
            STATE["history"] = STATE["history"][:30]
        _cleanup_outputs()
        return True
    except sio.Cancelled as e:
        tail = "；自动模式仍按间隔继续，需要停下请点\"停止\"" if mode == "auto" and STATE["auto"]["running"] else ""
        with STATE_LOCK:
            side.update(message=f"已终止：{e}{tail}", ok=None,
                        last_time=time.strftime("%Y-%m-%dT%H:%M:%S"))
            STATE["job"].update(status="idle", stage="", progress=None)
        return False
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        with STATE_LOCK:
            side.update(message=f"失败：{e}", ok=False, last_time=time.strftime("%Y-%m-%dT%H:%M:%S"))
            STATE["job"].update(status="error", stage=str(e), progress=None)
        return False


def _cleanup_outputs():
    """删除不在历史记录里、也不是当前显示的旧图片（自动模式会持续产生图片）。"""
    with STATE_LOCK:
        keep = {h["image_file"] for h in STATE["history"]}
        keep |= {STATE["auto"]["image_file"], STATE["manual"]["image_file"]}
    now = time.time()
    for p in OUTPUT_DIR.glob("heatmap_*.png"):
        try:
            if p.name not in keep and now - p.stat().st_mtime > KEEP_IMAGES_S:
                p.unlink()
        except OSError:
            pass


def _auto_loop(stop_event: threading.Event):
    while not stop_event.is_set():
        with STATE_LOCK:
            cfg = json.loads(json.dumps(STATE["auto"]["config"]))   # 每轮读最新配置
            STATE["auto"]["next_run_time"] = None
        _run_job("auto", cfg)
        with STATE_LOCK:
            interval = STATE["auto"]["interval_sec"]
            STATE["auto"]["next_run_time"] = time.time() + interval
        stop_event.wait(interval)


def _start_auto(interval: float | None = None) -> tuple[bool, str]:
    with STATE_LOCK:
        if STATE["auto"]["running"]:
            return False, "自动模式已经在运行"
        if interval:
            STATE["auto"]["interval_sec"] = max(MIN_INTERVAL_S, float(interval))
        stop_event = threading.Event()
        th = threading.Thread(target=_auto_loop, args=(stop_event,), daemon=True)
        SCHED.update(thread=th, stop_event=stop_event)
        STATE["auto"]["running"] = True
        th.start()
        return True, f"已开启自动模式，每 {STATE['auto']['interval_sec']:g} 秒运行一轮"


# --------------------------------------------------------------------------
# API
# --------------------------------------------------------------------------
@app.get("/api/status")
def api_status():
    cfg = fetcher.load_config()
    with STATE_LOCK:
        s = json.loads(json.dumps(STATE, default=str))
    s["auto"]["folder"] = str(fetcher.data_folder(cfg))
    sx = fetcher.station_xml_path(cfg)
    s["auto"]["station_xml"] = str(sx) if sx else ""
    s["fetch"].update(configured=fetcher.is_configured(cfg), server=fetcher.describe(cfg))
    s["regions"] = [gu.ALL_REGION] + gu.district_names()
    s["periods"] = [[k, v] for k, v in PERIOD_LABELS.items()]     # 列表保持顺序（jsonify 会给字典键排序）
    s["now"] = time.time()
    return jsonify(s)


@app.post("/api/auto/config")
def api_auto_config():
    """自动模式的设置：随时修改，下一轮生效（不打断正在进行的一轮）。"""
    body = request.get_json(force=True) or {}
    with STATE_LOCK:
        STATE["auto"]["config"] = _auto_config_from_body(body.get("config") or {})
        if body.get("interval_sec"):
            STATE["auto"]["interval_sec"] = max(MIN_INTERVAL_S, float(body["interval_sec"]))
    return jsonify({"ok": True})


@app.post("/api/auto/start")
def api_auto_start():
    body = request.get_json(force=True) or {}
    with STATE_LOCK:
        STATE["auto"]["config"] = _auto_config_from_body(body.get("config") or {})
    ok, msg = _start_auto(body.get("interval_sec"))
    return jsonify({"ok": ok, "message": msg})


@app.post("/api/auto/stop")
def api_auto_stop():
    with STATE_LOCK:
        if not STATE["auto"]["running"]:
            return jsonify({"ok": False, "message": "自动模式本来就没在运行"})
        SCHED["stop_event"].set()
        STATE["auto"].update(running=False, next_run_time=None)
    return jsonify({"ok": True, "message": "已停止自动模式（正在进行的一轮会做完）"})


@app.post("/api/auto/run")
def api_auto_run():
    """立即运行一轮（抓取 → 计算 → 渲染），不影响定时循环。"""
    body = request.get_json(force=True) or {}
    with STATE_LOCK:
        STATE["auto"]["config"] = _auto_config_from_body(body.get("config") or {})
        cfg = json.loads(json.dumps(STATE["auto"]["config"]))
    threading.Thread(target=_run_job, args=("auto", cfg, bool(body.get("force"))), daemon=True).start()
    return jsonify({"ok": True})


@app.post("/api/manual/render")
def api_manual_render():
    body = request.get_json(force=True) or {}
    cfg = _manual_config_from_body(body.get("config") or {})
    if not cfg["folder"] or not Path(cfg["folder"]).expanduser().is_dir():
        return jsonify({"ok": False, "message": f"文件夹不存在：{cfg['folder']}"})
    if cfg["station_xml"] and not Path(cfg["station_xml"]).expanduser().is_file():
        return jsonify({"ok": False, "message": f"指定的 StationXML 不存在：{cfg['station_xml']}"})
    try:
        _manual_range(cfg)
    except ValueError as e:
        return jsonify({"ok": False, "message": str(e)})
    with STATE_LOCK:
        STATE["manual"]["config"] = cfg
    threading.Thread(target=_run_job, args=("manual", cfg, bool(body.get("force"))), daemon=True).start()
    return jsonify({"ok": True})


@app.post("/api/cancel")
def api_cancel():
    """终止当前正在运行的任务（抓取 / 计算 / 绘图）。排队中的任务和自动模式的定时循环不受影响。"""
    with STATE_LOCK:
        if STATE["job"]["status"] != "running":
            return jsonify({"ok": False, "message": "当前没有正在运行的任务"})
        CANCEL.set()
        STATE["job"]["stage"] = "正在终止…"
    return jsonify({"ok": True, "message": "已发出终止请求"})


@app.post("/api/fetch")
def api_fetch():
    """只抓取、不渲染（写入自动模式的数据目录）。"""
    def _go():
        with RENDER_LOCK:
            CANCEL.clear()
            _set_job(status="running", mode="auto", stage="抓取数据", progress=None)
            _run_fetch_locked(_auto_folder())
            _set_job(status="idle", stage="")
    threading.Thread(target=_go, daemon=True).start()
    return jsonify({"ok": True})


def _bj_text(ts: float) -> str:
    return time.strftime("%Y-%m-%dT%H:%M", time.gmtime(ts + 8 * 3600))


@app.get("/api/data-range")
def api_data_range():
    """手动模式：文件夹里有哪些日期、多少台站，哪些日期已经算好（渲染时不用再算）。"""
    folder = Path(request.args.get("folder", "")).expanduser()
    if not folder.is_dir():
        return jsonify({"ok": False, "message": f"文件夹不存在：{folder}"})
    sx = str(request.args.get("station_xml", "")).strip()
    station_xml = Path(sx).expanduser() if sx else None
    try:
        info = RenderCache.available(folder, station_xml=station_xml)
        cov = RenderCache(STATE_DIR / "render_cache.json").coverage(folder, station_xml=station_xml)
    except Exception as e:  # noqa: BLE001  XML 不存在或解析失败
        return jsonify({"ok": False, "message": f"读取指定 StationXML 失败：{e}"})
    out = {"ok": True, "dates": info["dates"], "n_stations": info["n_stations"],
           "n_undated": info["n_undated"],
           "coverage": {d: v for d, v in cov.items()}}
    if info["range"]:
        out["start"], out["end"] = _bj_text(info["range"][0]), _bj_text(info["range"][1])
        last = info["dates"][-1]
        t0 = info["range"][1] - 86400
        out["latest_start"], out["latest_end"] = _bj_text(t0), _bj_text(info["range"][1])
        out["latest_date"] = last
    return jsonify(out)


_PICK_FOLDER_SCRIPT = r"""
import json, sys
try:
    import tkinter as tk
    from tkinter import filedialog
except Exception as e:
    print(json.dumps({"ok": False, "message": "本机 Python 没有 tkinter，弹不出文件夹选择框: %s" % e}))
    raise SystemExit(0)
initial = sys.argv[1] if len(sys.argv) > 1 else ""
kind = sys.argv[2] if len(sys.argv) > 2 else "folder"
root = tk.Tk()
root.withdraw()
root.attributes("-topmost", True)   # 保证对话框弹在最前面，不被浏览器挡住
try:
    if kind == "xml":
        path = filedialog.askopenfilename(initialdir=initial, title="选择描述所有台站的 StationXML",
                                          filetypes=[("StationXML", "*.xml"), ("所有文件", "*.*")])
    else:
        path = filedialog.askdirectory(initialdir=initial, mustexist=True,
                                        title="选择台站数据文件夹")
finally:
    root.destroy()
print(json.dumps({"ok": bool(path), "path": path or ""}))
"""

PICK_LOCK = threading.Lock()   # 同一时刻只允许弹一个选择框，避免连点弹出一堆


@app.post("/api/pick-folder")
def api_pick_folder():
    """在服务器上弹出系统文件夹选择框（kind="xml" 时为 XML 文件选择框），返回用户选中的路径。"""
    body = request.get_json(force=True) or {}
    kind = "xml" if body.get("kind") == "xml" else "folder"
    initial = str(body.get("initial") or "").strip()
    if initial and kind == "xml" and Path(initial).expanduser().is_file():
        initial = str(Path(initial).expanduser().parent)
    if not initial or not Path(initial).expanduser().is_dir():
        initial = str(APP_DIR)   # 当前填的路径不存在时，从项目目录开始浏览

    if not PICK_LOCK.acquire(blocking=False):
        return jsonify({"ok": False, "message": "已经有一个文件夹选择框开着了，请先在弹出的窗口里选完"})
    try:
        proc = subprocess.run([sys.executable, "-c", _PICK_FOLDER_SCRIPT, initial, kind],
                              capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=600)
    except subprocess.TimeoutExpired:
        return jsonify({"ok": False, "message": "文件夹选择框等了10分钟没人操作，已自动取消"})
    except Exception as e:  # noqa: BLE001
        return jsonify({"ok": False, "message": f"弹出文件夹选择框失败: {e}"})
    finally:
        PICK_LOCK.release()

    lines = [ln for ln in (proc.stdout or "").strip().splitlines() if ln.strip()]
    if not lines:
        return jsonify({"ok": False, "message": "文件夹选择框没有返回结果: "
                        + (proc.stderr or "").strip()[:300]})
    try:
        return jsonify(json.loads(lines[-1]))
    except json.JSONDecodeError:
        return jsonify({"ok": False, "message": "文件夹选择框返回了无法解析的结果: "
                        + lines[-1][:300]})


@app.get("/web_output/<path:filename>")
def serve_output(filename):
    return send_from_directory(OUTPUT_DIR, filename)


@app.get("/")
def index() -> Response:
    return Response(INDEX_HTML, mimetype="text/html")


# --------------------------------------------------------------------------
# 前端页面（单文件内嵌，纯 HTML+CSS+原生JS，不依赖任何前端构建工具）
# --------------------------------------------------------------------------
INDEX_HTML = r"""
<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>上海加速度台站热力图控制台</title>
<style>
  :root {
    --bg: #f4f6f9; --panel: #ffffff; --border: #e2e6ec; --text: #1c2430;
    --muted: #6b7688; --accent: #2952e3; --accent-dark: #1d3aa8;
    --ok: #1a9c6b; --err: #d1483f;
  }
  * { box-sizing: border-box; }
  /* 整页固定为一屏高：页面本身不滚动，三栏各自在栏内排布（左栏内容过多时栏内滚动，渲染记录在栏内滚动） */
  html, body { height: 100%; }
  body {
    margin: 0; font-family: -apple-system, "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif;
    background: var(--bg); color: var(--text); font-size: 14px;
    display: flex; flex-direction: column; overflow: hidden;
  }
  header {
    padding: 8px 20px; border-bottom: 1px solid var(--border); background: var(--panel);
    display: flex; align-items: center; gap: 24px; flex-wrap: wrap; flex: none;
  }
  header h1 { margin: 0; font-size: 19px; font-weight: 650; }
  .tabs { display: inline-flex; background: #eef1f6; border-radius: 9px; padding: 3px; }
  .tabs button {
    background: transparent; color: var(--muted); padding: 7px 18px; border-radius: 7px; font-weight: 600;
  }
  .tabs button.active { background: white; color: var(--text); box-shadow: 0 1px 3px rgba(0,0,0,.12); }
  /* 三栏：左 = 模式与渲染设置，中 = 热力图，右 = 状态与最近渲染记录；三栏顶端对齐、高度占满剩余屏幕 */
  main {
    flex: 1; min-height: 0;
    display: grid; grid-template-columns: 330px minmax(0, 1fr) 330px; gap: 12px;
    padding: 12px 16px;
  }
  .panel {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 12px 14px;
  }
  /* 栏内用 flex + gap 排面板间距：隐藏的面板（另一种模式的）不占位，各栏第一个面板顶端对齐 */
  .sidebar, .rightbar { display: flex; flex-direction: column; gap: 10px; min-width: 0; min-height: 0; }
  .sidebar { overflow-y: auto; }          /* 窗口很矮时左栏在栏内滚动，页面本身仍不滚动 */
  .rightbar { overflow: hidden; }
  .historypanel { flex: 1; min-height: 0; display: flex; flex-direction: column; }
  .historyscroll { flex: 1; min-height: 0; overflow-y: auto; }
  .historyscroll thead th { position: sticky; top: 0; background: var(--panel); z-index: 1; }
  .panel h2 {
    font-size: 13px; letter-spacing: .04em;
    color: var(--muted); margin: 0 0 10px;
  }
  label { display: block; font-size: 12.5px; color: var(--muted); margin: 8px 0 4px; }
  label:first-of-type { margin-top: 0; }
  /* 面板标题与一个下拉框同行（插值方法），省出一行高度 */
  .panelhead { display: flex; align-items: center; justify-content: space-between; gap: 10px; }
  .panelhead h2 { margin: 0; white-space: nowrap; }
  .panelhead select { width: auto; flex: 1; min-width: 0; max-width: 190px; }
  /* 插值面板：方法下拉框下面的参数行，行内标签被上一条规则去掉了上边距，
     这里给行本身补上，与其它"标签 + 输入框"之间的间距（8px）一致 */
  #idwParams > .row, #gpParams > .row { margin-top: 8px; }
  input[type=text], input[type=number], input[type=datetime-local], select {
    width: 100%; padding: 6px 9px; border: 1px solid var(--border); border-radius: 6px;
    font-size: 13.5px; background: #fbfcfe; color: var(--text); font-family: inherit;
  }
  input:focus, select:focus { outline: none; border-color: var(--accent); }
  .row { display: flex; gap: 10px; margin-top: 5px; }
  .row > div { flex: 1; min-width: 0; }
  .pathrow { display: flex; gap: 8px; }
  .pathrow input[type=text] { flex: 1; min-width: 0; }
  .pathrow button { white-space: nowrap; padding: 8px 11px; }
  .checkline { display: flex; align-items: center; gap: 8px; margin-top: 10px; }
  .checkrow { display: flex; gap: 10px; }
  .checkrow > .checkline { flex: 1; }
  /* 单行显示、超出部分省略（完整内容在鼠标悬停提示里） */
  .oneline { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .checkline input { width: 16px; height: 16px; }
  .checkline label { margin: 0; color: var(--text); font-size: 13px; }
  button {
    cursor: pointer; border: none; border-radius: 7px; padding: 8px 12px;
    font-size: 13.5px; font-weight: 600; transition: opacity .15s; font-family: inherit;
  }
  button:hover { opacity: .88; }
  button:disabled { opacity: .5; cursor: not-allowed; }
  .btn-primary { background: var(--accent); color: white; }
  .btn-danger { background: var(--err); color: white; }
  .btn-outline { background: white; border: 1px solid var(--border); color: var(--text); }
  .btn-small { padding: 5px 10px; font-size: 12px; font-weight: 500; }
  .btn-row { display: flex; gap: 8px; margin-top: 12px; }
  .btn-row button { flex: 1; padding-left: 6px; padding-right: 6px; white-space: nowrap; }
  .btn-row button.wide { flex: 1.5; }
  .quick { display: flex; gap: 6px; }
  .labelrow { display: flex; justify-content: space-between; align-items: center; gap: 8px; margin: 8px 0 4px; }
  .labelrow label { margin: 0; }
  .labelrow .btn-small { padding: 3px 8px; }
  .readonly { padding: 6px 9px; border: 1px dashed var(--border); border-radius: 6px;
              font-size: 13px; background: #f7f8fb; }
  .status-badge {
    display: inline-flex; align-items: center; gap: 6px; font-size: 12.5px;
    padding: 3px 10px; border-radius: 20px; font-weight: 600;
  }
  .status-idle { background: #eef1f6; color: var(--muted); }
  .status-running { background: #fff3cf; color: #93720c; }
  .status-error { background: #fbe9e7; color: var(--err); }
  .statusrow { display: flex; align-items: center; justify-content: space-between; gap: 10px; }
  .statusrow button { padding: 5px 14px; }
  .dot { width: 7px; height: 7px; border-radius: 50%; background: currentColor; display: inline-block; }
  #message { margin-top: 10px; font-size: 12.5px; color: var(--muted); line-height: 1.55; }
  .progress { height: 6px; background: #eef1f6; border-radius: 3px; margin-top: 10px; overflow: hidden; display: none; }
  .progress > div { height: 100%; background: var(--accent); width: 0; transition: width .3s; }
  .imgpanel {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 10px 14px 14px;
    min-width: 0; min-height: 0; display: flex; flex-direction: column;
  }
  .imgbar { display: flex; justify-content: space-between; align-items: center; gap: 12px; flex: none;
            font-size: 12.5px; color: var(--muted); margin-bottom: 6px; min-height: 22px; }
  /* 图片按中栏剩余空间等比缩放（宽、高都不超出），整张图总在一屏内 */
  .imgwrap {
    position: relative; flex: 1; min-height: 0; display: flex; align-items: center; justify-content: center;
  }
  .imgwrap img { max-width: 100%; max-height: 100%; object-fit: contain; border-radius: 6px; display: block; cursor: crosshair; }
  /* 窄屏（或很矮的窗口）放不下三栏时退回单栏、页面正常滚动 */
  @media (max-width: 1100px), (max-height: 560px) {
    body { overflow: auto; height: auto; }
    html { height: auto; }
    main { grid-template-columns: 1fr; }
    .sidebar, .rightbar { overflow: visible; }
    .imgwrap img { max-height: calc(100vh - 120px); }
    .historyscroll { max-height: 360px; }
  }
  .lens {
    position: absolute; width: 260px; height: 260px; border-radius: 10px; pointer-events: none;
    border: 2px solid #fff; box-shadow: 0 4px 18px rgba(0,0,0,.35), 0 0 0 1px rgba(0,0,0,.25);
    background-repeat: no-repeat; background-color: #fff; display: none; z-index: 10;
  }
  .lens::after {     /* 中心十字，指示鼠标所在点 */
    content: ""; position: absolute; left: 50%; top: 50%; width: 14px; height: 14px;
    margin: -7px 0 0 -7px; border: 1.5px solid rgba(0,0,0,.6); border-radius: 50%;
  }
  .lens span { position: absolute; right: 6px; bottom: 5px; font-size: 11px; color: #333;
               background: rgba(255,255,255,.85); padding: 1px 5px; border-radius: 4px; }
  .placeholder { color: var(--muted); font-size: 13px; }
  table { width: 100%; border-collapse: collapse; font-size: 12.5px; margin-top: 8px; }
  th, td { text-align: left; padding: 5px 6px; border-bottom: 1px solid var(--border); vertical-align: top; }
  th { color: var(--muted); font-weight: 600; }
  tbody tr { cursor: pointer; }
  tbody tr:hover { background: #f5f7fb; }
  tbody tr.viewing { background: #eaf0fe; }
  .tag { display: inline-block; padding: 1px 7px; border-radius: 10px; font-size: 11px; margin: 1px; }
  .tag-auto { background: #e4f4ec; color: var(--ok); }
  .tag-manual { background: #eaf0fe; color: var(--accent-dark); }
  .small-muted { color: var(--muted); font-size: 12px; line-height: 1.5; }
  .schedstate { font-size: 12.5px; margin-top: 8px; color: var(--muted); line-height: 1.5; }
  .htime { white-space: nowrap; color: var(--muted); }
  .link { color: var(--accent); cursor: pointer; text-decoration: underline; }
  [hidden] { display: none !important; }
</style>
</head>
<body>

<header>
  <h1>上海加速度台站热力图控制台</h1>
  <div class="tabs">
    <button id="tabAuto" data-mode="auto">自动模式</button>
    <button id="tabManual" data-mode="manual">手动模式</button>
  </div>
</header>

<main>
  <div class="sidebar">
    <!-- 自动模式 -->
    <div class="panel" id="panelAuto">
      <label>数据目录（fetch_config.json - data_folder）</label>
      <div class="readonly oneline" id="autoFolder">—</div>
      <label>台站 XML（fetch_config.json - station_xml）</label>
      <div class="readonly oneline" id="autoStationXml">—</div>

      <div class="checkline">
        <input type="checkbox" id="fetchOn">
        <label for="fetchOn">从服务器抓取最新数据</label>
      </div>
      <div class="small-muted oneline" id="fetchServer" style="margin-top:4px;"></div>

      <div class="row">
        <div>
          <label>统计时段</label>
          <select id="period"></select>
        </div>
        <div>
          <label>间隔（秒）</label>
          <input type="number" id="interval" value="300" min="30">
        </div>
      </div>

      <div class="btn-row">
        <button class="btn-primary wide" id="btnAutoStart">开启自动运行</button>
        <button class="btn-danger" id="btnAutoStop">停止</button>
        <button class="btn-outline wide" id="btnAutoRun" title="不等定时，立即抓取并渲染一轮">立即运行一轮</button>
      </div>
      <div class="schedstate" id="schedState"></div>
      <div class="schedstate" id="fetchState"></div>
    </div>

    <!-- 手动模式 -->
    <div class="panel" id="panelManual" hidden>
      <label>数据文件夹</label>
      <div class="pathrow">
        <input type="text" id="folder" placeholder="例如 C:\data\quake">
        <button class="btn-outline" id="btnBrowse" title="在服务器上弹出系统文件夹选择框">浏览…</button>
      </div>
      <label>指定 XML</label>
      <div class="pathrow">
        <input type="text" id="stationXml" placeholder="留空时每个台站各自配 xml">
        <button class="btn-outline" id="btnBrowseXml" title="在服务器上弹出文件选择框">浏览…</button>
      </div>
      <div class="small-muted" id="rangeInfo" style="margin-top:8px; word-break:break-all;"></div>

      <div class="labelrow">
        <label>起始（北京时间，整点）</label>
        <span class="quick">
          <button class="btn-outline btn-small" id="btnLatestDay">最新一天</button>
          <button class="btn-outline btn-small" id="btnAllData">全部数据</button>
        </span>
      </div>
      <input type="datetime-local" id="tStart" step="3600">
      <label>结束（北京时间，不含）</label>
      <input type="datetime-local" id="tEnd" step="3600">

      <div class="btn-row">
        <button class="btn-primary" id="btnRender">渲染</button>
        <button class="btn-outline" id="btnForce">强制重算</button>
      </div>
    </div>

    <div class="panel">
      <h2>渲染设置</h2>
      <div class="row" style="margin-top:0;">
        <div>
          <label>区域</label>
          <select id="region"></select>
        </div>
        <div>
          <label>渲染指标</label>
          <select id="metric">
            <option value="pga">峰值加速度 PGA</option>
            <option value="rms">RMS 加速度</option>
            <option value="rms1s">1s 最大 RMS 加速度</option>
            <option value="rms10s">10s 最大 RMS 加速度</option>
            <option value="pgv">峰值速度 PGV</option>
            <option value="intensity">仪器烈度</option>
            <option value="freq">主频</option>
          </select>
        </div>
      </div>

      <div class="row">
        <div>
          <label>色标上限 (固定值)</label>
          <input type="number" id="vmax" placeholder="默认">
        </div>
        <div>
          <label>并行进程数</label>
          <input type="number" id="workers" placeholder="0=按CPU核数" min="0">
        </div>
      </div>

      <div class="checkrow">
        <div class="checkline">
          <input type="checkbox" id="autoVmax" checked>
          <label for="autoVmax">色标自适应</label>
        </div>
        <div class="checkline">
          <input type="checkbox" id="clipOutside">
          <label for="clipOutside">区域外不绘制</label>
        </div>
      </div>
    </div>

    <div class="panel">
      <div class="panelhead">
        <h2>插值加权方法</h2>
        <select id="interpMethod">
          <option value="idw_paper">默认 IDW</option>
          <option value="idw">逆方差加权 IDW</option>
          <option value="gp">ShakeMap 式高斯过程</option>
        </select>
      </div>

      <!-- 距离衰减核与其参数排在同一行（Shepard：核 | p | h；高斯：核 | L），按方法/核显示或隐藏各列 -->
      <div id="idwParams">
        <div class="row">
          <div id="kernelBox">
            <label>距离衰减核</label>
            <select id="idwKernel" title="Shepard 反距离 / 高斯">
              <option value="shepard">Shepard</option>
              <option value="gaussian">高斯</option>
            </select>
          </div>
          <div id="rowShepard">
            <label>幂次 p</label>
            <input type="number" id="idwP" value="2" min="0.5" max="6" step="0.5">
          </div>
          <div id="hBox">
            <label>平滑 h (km)</label>
            <input type="number" id="idwH" value="1" min="0.01" step="0.5">
          </div>
          <div id="rowGauss">
            <label>相关长度 L (km)</label>
            <input type="number" id="idwL" value="10" min="0.1" step="1">
          </div>
        </div>
      </div>

      <div id="gpParams">
        <div class="row">
          <div>
            <label>相关距离 b (km)</label>
            <input type="number" id="gpB" value="10" min="0.1" step="1">
          </div>
          <div>
            <label>噪声比例</label>
            <input type="number" id="gpNoise" value="0.2" min="0.01" max="5" step="0.05">
          </div>
        </div>
      </div>
    </div>

  </div>

  <div class="imgpanel">
    <div class="imgbar">
      <span id="imgCaption"></span>
      <span>鼠标移到图上放大，滚轮调整倍数</span>
    </div>
    <div class="imgwrap" id="imgwrap">
      <div class="placeholder" id="placeholder">还没有渲染结果</div>
      <img id="heat" alt="热力图" hidden>
      <div class="lens" id="lens"><span id="lensZoom"></span></div>
    </div>
  </div>

  <div class="rightbar">
    <div class="panel">
      <h2>状态</h2>
      <div class="statusrow">
        <span class="status-badge status-idle" id="statusBadge"><span class="dot"></span><span id="statusText">空闲</span></span>
        <button class="btn-danger btn-small" id="btnCancel" disabled
                title="终止当前任务：已抓到的数据和已算完的台站会保存，排队中的任务照常执行">终止</button>
      </div>
      <div class="progress" id="progress"><div id="progressBar"></div></div>
      <div class="small-muted" id="progressText" style="margin-top:4px;"></div>
      <div id="message"></div>
      <div class="small-muted" id="lastTime" style="margin-top:8px;"></div>
    </div>

    <div class="panel historypanel">
      <h2>最近渲染记录（点击查看）</h2>
      <div class="historyscroll">
        <table>
          <thead><tr><th>时间</th><th>模式 / 指标 / 区域 / 时段（北京时间）</th></tr></thead>
          <tbody id="historyBody"></tbody>
        </table>
      </div>
    </div>
  </div>
</main>

<script>
const $ = (id) => document.getElementById(id);
const MODES = {auto: '自动模式', manual: '手动模式'};
const METRIC_NAMES = {pga: 'PGA', rms: 'RMS', rms1s: '1s最大RMS', rms10s: '10s最大RMS', pgv: 'PGV', intensity: '仪器烈度', freq: '主频'};
let mode = localStorage.getItem('heatmap_mode') === 'manual' ? 'manual' : 'auto';
let modeCfg = {auto: null, manual: null};   // 两种模式各自的"渲染设置"
let initialized = false;
let lastStatus = null;
let viewing = null;                         // 正在查看的历史图片（null = 当前模式的最新结果）
let rangeData = null;

// ---------------------------------------------------------------- 表单 <-> 配置
const INTERP_IDS = ['interpMethod', 'idwKernel', 'idwP', 'idwH', 'idwL', 'gpB', 'gpNoise'];
const COMMON_IDS = ['region', 'metric', 'autoVmax', 'vmax', 'clipOutside', 'workers'].concat(INTERP_IDS);

function numOf(id) {
  const v = parseFloat($(id).value);
  return Number.isFinite(v) ? v : null;
}

function interpConfig() {
  return {
    method: $('interpMethod').value, kernel: $('idwKernel').value,
    p: numOf('idwP'), h_km: numOf('idwH'), L_km: numOf('idwL'),
    b_km: numOf('gpB'), noise_rel: numOf('gpNoise'),
  };
}

function readCommon() {
  const autoVmax = $('autoVmax').checked;
  const w = $('workers').value.trim();
  return {
    region: $('region').value, metric: $('metric').value,
    auto_vmax: autoVmax, vmax: autoVmax ? null : numOf('vmax'),
    clip_outside: $('clipOutside').checked,
    workers: w === '' ? null : parseInt(w, 10),
    interp: interpConfig(),
  };
}

function writeCommon(c) {
  if (!c) return;
  if (c.region) $('region').value = c.region;
  $('metric').value = c.metric || 'pga';
  $('autoVmax').checked = c.auto_vmax !== false;
  $('vmax').value = (c.vmax === null || c.vmax === undefined) ? '' : c.vmax;
  $('clipOutside').checked = !!c.clip_outside;
  $('workers').value = (c.workers === null || c.workers === undefined) ? '' : c.workers;
  const q = c.interp || {};
  const fill = {interpMethod: q.method, idwKernel: q.kernel, idwP: q.p, idwH: q.h_km,
                idwL: q.L_km, gpB: q.b_km, gpNoise: q.noise_rel};
  Object.entries(fill).forEach(([id, v]) => { if (v !== null && v !== undefined) $(id).value = v; });
  syncInterpUI(); syncVmaxInput();
}

function readAuto() {
  return Object.assign(readCommon(), {
    period: $('period').value,
    fetch: $('fetchOn').checked && !$('fetchOn').disabled,
  });
}

function readManual() {
  return Object.assign(readCommon(), {
    folder: $('folder').value.trim(), station_xml: $('stationXml').value.trim(),
    start: $('tStart').value || null, end: $('tEnd').value || null,
  });
}

function syncInterpUI() {
  const m = $('interpMethod').value;
  const paper = m === 'idw_paper';
  const gauss = !paper && $('idwKernel').value === 'gaussian';
  $('idwParams').hidden = !(m === 'idw' || paper);
  $('gpParams').hidden = m !== 'gp';
  $('kernelBox').hidden = paper;
  $('hBox').hidden = paper || gauss;
  $('rowShepard').hidden = gauss;
  $('rowGauss').hidden = !gauss;
}

function syncVmaxInput() {
  const on = $('autoVmax').checked;
  $('vmax').disabled = on;
  $('vmax').style.opacity = on ? 0.45 : 1;
}

async function postJSON(url, body) {
  const res = await fetch(url, {
    method: 'POST', headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body || {}),
  });
  return res.json();
}

// 自动模式的设置改了就同步给服务器（下一轮生效）
let pushTimer = null;
function pushAutoConfig() {
  clearTimeout(pushTimer);
  pushTimer = setTimeout(() => postJSON('/api/auto/config', {
    config: readAuto(), interval_sec: parseFloat($('interval').value) || null,
  }), 500);
}

function onSettingChanged() {
  modeCfg[mode] = readCommon();
  if (mode === 'auto') pushAutoConfig();
}

// ---------------------------------------------------------------- 模式切换
function setMode(m) {
  if (initialized) modeCfg[mode] = readCommon();
  mode = m;
  localStorage.setItem('heatmap_mode', m);
  $('tabAuto').classList.toggle('active', m === 'auto');
  $('tabManual').classList.toggle('active', m === 'manual');
  $('panelAuto').hidden = m !== 'auto';
  $('panelManual').hidden = m !== 'manual';
  if (modeCfg[m]) writeCommon(modeCfg[m]);
  viewing = null;
  if (m === 'manual' && !rangeData) loadRange();
  if (lastStatus) renderStatus(lastStatus);
}

// ---------------------------------------------------------------- 手动模式：数据范围
function fmtDate(d) { return `${d.slice(0, 4)}-${d.slice(4, 6)}-${d.slice(6, 8)}`; }

async function loadRange() {
  const folder = $('folder').value.trim();
  if (!folder) { $('rangeInfo').textContent = ''; return; }
  $('rangeInfo').textContent = '读取中…';
  try {
    const r = await (await fetch('/api/data-range?folder=' + encodeURIComponent(folder) +
      '&station_xml=' + encodeURIComponent($('stationXml').value.trim()))).json();
    rangeData = r.ok ? r : null;
    if (!r.ok) { $('rangeInfo').textContent = r.message; return; }
    if (!r.dates.length) {
      $('rangeInfo').textContent = `${r.n_stations} 个台站，文件名中没有日期（时间区间留空即可）`;
      return;
    }
    const cov = r.coverage || {};
    let done = 0, total = 0;
    Object.values(cov).forEach(([a, b]) => { done += a; total += b; });
    const days = r.dates.length;
    const span = days === 1 ? fmtDate(r.dates[0]) : `${fmtDate(r.dates[0])} ~ ${fmtDate(r.dates[days - 1])}`;
    $('rangeInfo').textContent = `可用数据：${span}（${days} 天，${r.n_stations} 个台站）；` +
      `已计算 ${done}/${total} 个台站，其余在渲染时自动补算`;
    if (!$('tStart').value || !$('tEnd').value) setLatestDay();
  } catch (e) {
    $('rangeInfo').textContent = '读取失败：' + e;
  }
}

function setLatestDay() {
  if (!rangeData || !rangeData.latest_start) return;
  $('tStart').value = rangeData.latest_start; $('tEnd').value = rangeData.latest_end;
}
function setAllData() {
  if (!rangeData || !rangeData.start) return;
  $('tStart').value = rangeData.start; $('tEnd').value = rangeData.end;
}

async function browseFolder() {
  const btn = $('btnBrowse');
  btn.disabled = true; btn.textContent = '选择中…';
  try {
    const r = await postJSON('/api/pick-folder', { initial: $('folder').value.trim() });
    if (r.ok && r.path) {
      $('folder').value = r.path;
      $('tStart').value = ''; $('tEnd').value = '';
      loadRange();
    } else if (!r.ok) {
      alert(r.message || '没能选择文件夹');
    }
  } catch (e) {
    alert('请求失败: ' + e);
  } finally {
    btn.disabled = false; btn.textContent = '浏览…';
  }
}

async function browseXml() {
  const btn = $('btnBrowseXml');
  btn.disabled = true; btn.textContent = '选择中…';
  try {
    const r = await postJSON('/api/pick-folder',
      { kind: 'xml', initial: $('stationXml').value.trim() || $('folder').value.trim() });
    if (r.ok && r.path) {
      $('stationXml').value = r.path;
      loadRange();
    } else if (!r.ok) {
      alert(r.message || '没能选择文件');
    }
  } catch (e) {
    alert('请求失败: ' + e);
  } finally {
    btn.disabled = false; btn.textContent = '浏览…';
  }
}

async function manualRender(force) {
  const cfg = readManual();
  if (!cfg.folder) { alert('请先选择数据文件夹'); return; }
  const r = await postJSON('/api/manual/render', { config: cfg, force: !!force });
  if (!r.ok) { alert(r.message); return; }
  viewing = null;
  setTimeout(refreshStatus, 300);
}

// ---------------------------------------------------------------- 自动模式
async function autoStart() {
  const r = await postJSON('/api/auto/start', {
    config: readAuto(), interval_sec: parseFloat($('interval').value) || 300,
  });
  if (!r.ok) alert(r.message);
  viewing = null;
  setTimeout(refreshStatus, 300);
}
async function autoStop() {
  const r = await postJSON('/api/auto/stop', {});
  if (!r.ok) alert(r.message);
  setTimeout(refreshStatus, 300);
}
async function autoRun() {
  await postJSON('/api/auto/run', { config: readAuto() });
  viewing = null;
  setTimeout(refreshStatus, 300);
}

// ---------------------------------------------------------------- 状态显示
function fmtTime(iso) {
  if (!iso) return '';
  const d = new Date(iso);
  if (isNaN(d)) return iso;
  const p = (n) => String(n).padStart(2, '0');
  return `${d.getFullYear()}-${p(d.getMonth() + 1)}-${p(d.getDate())} ${p(d.getHours())}:${p(d.getMinutes())}:${p(d.getSeconds())}`;
}

function showImage(file, caption) {
  const img = $('heat');
  if (!file) {
    img.hidden = true; $('placeholder').hidden = false;
    $('placeholder').textContent = mode === 'auto' ? '还没有自动模式的结果，点击"开启自动运行"或"立即运行一轮"'
                                                 : '还没有手动模式的结果，选好文件夹和时间区间后点击"渲染"';
    $('imgCaption').textContent = '';
    return;
  }
  if (img.dataset.file !== file) {
    img.dataset.file = file;
    img.src = '/web_output/' + file;
  }
  img.hidden = false; $('placeholder').hidden = true;
  $('imgCaption').innerHTML = caption;
}

function renderHistory(history) {
  const body = $('historyBody');
  body.innerHTML = '';
  (history || []).forEach(h => {
    const tr = document.createElement('tr');
    if (viewing && viewing.image_file === h.image_file) tr.className = 'viewing';
    const tag = `<span class="tag tag-${h.mode}">${MODES[h.mode] || h.mode}</span>`;
    const t = fmtTime(h.time).split(' ');            // ["2026-11-11", "11:46:51"]
    tr.innerHTML = `
      <td class="htime">${(t[0] || '').slice(5)}<br>${t[1] || ''}</td>
      <td>${tag} ${METRIC_NAMES[h.metric] || h.metric} · ${h.region || '全域'}
          <br><span class="small-muted">${(h.range || '').replace('（北京时间）', '')}</span>
          <br><span class="small-muted">色标 ${h.scale || ''}</span></td>`;
    tr.onclick = () => { viewing = h; renderStatus(lastStatus); };
    body.appendChild(tr);
  });
}

function renderStatus(s) {
  const job = s.job || {};
  const side = s[mode] || {};

  // 状态徽标 + 进度
  const badge = $('statusBadge');
  badge.className = 'status-badge status-' + (job.status || 'idle');
  let text = {idle: '空闲', running: '运行中', error: '出错'}[job.status] || job.status;
  if (job.status === 'running') text = `${MODES[job.mode] || ''}：${job.stage || '运行中'}`;
  if (job.queued > 0) text += `（另有 ${job.queued} 个任务排队）`;
  $('statusText').textContent = text;
  const stopping = job.status === 'running' && job.stage === '正在终止…';
  $('btnCancel').disabled = job.status !== 'running' || stopping;
  $('btnCancel').textContent = stopping ? '终止中…' : '终止';
  const pg = job.status === 'running' && job.progress;
  $('progress').style.display = pg ? 'block' : 'none';
  $('progressText').textContent = pg ? `台站 ${job.progress.done}/${job.progress.total}（${job.progress.key || ''}）` : '';
  if (pg) $('progressBar').style.width = (100 * job.progress.done / Math.max(1, job.progress.total)) + '%';
  $('message').textContent = side.message || '';
  $('lastTime').textContent = side.last_time ? ((mode === 'auto' ? '自动模式' : '手动模式') + '最近完成：' + fmtTime(side.last_time)) : '';

  // 自动模式
  const a = s.auto || {};
  // 路径太长时保留开头和结尾、中间用省略号（结尾的文件夹名最有用），完整路径在悬停提示里
  const af = a.folder || '—';
  $('autoFolder').textContent = af.length > 44 ? af.slice(0, 14) + '…' + af.slice(-28) : af;
  $('autoFolder').title = af;
  const ax = a.station_xml || '未指定（每个台站各自配 xml）';
  $('autoStationXml').textContent = ax.length > 44 ? ax.slice(0, 14) + '…' + ax.slice(-28) : ax;
  $('autoStationXml').title = ax;
  if (a.running) {
    const remain = a.next_run_time ? Math.max(0, Math.round(a.next_run_time - s.now)) : null;
    $('schedState').textContent = `自动运行中，每 ${a.interval_sec} 秒一轮` +
      (remain !== null ? `，约 ${remain} 秒后开始下一轮` : '，本轮进行中');
  } else {
    $('schedState').textContent = '自动运行：未开启';
  }
  const f = s.fetch || {};
  $('fetchOn').disabled = !f.configured;
  if (!f.configured) $('fetchOn').checked = false;
  $('fetchServer').textContent = f.configured ? ('服务器：' + f.server)
    : '未配置服务器：在 fetch_config.json 中填写 url / user / password，无需重启。';
  $('fetchServer').title = $('fetchServer').textContent;
  const fst = {running: '【抓取中】', error: '【出错】'}[f.status] || '';
  $('fetchState').textContent = '抓取：' + fst + (f.message || '') + (f.last_time ? `（${fmtTime(f.last_time)}）` : '');

  // 图片：正在查看历史记录时显示那一张，否则显示当前模式的最新结果
  if (viewing) {
    showImage(viewing.image_file, `历史记录：${MODES[viewing.mode]} · ${fmtTime(viewing.time)} · ${viewing.region || '全域'}　` +
      `<span class="link" id="backLatest">返回最新结果</span>`);
    const b = $('backLatest'); if (b) b.onclick = () => { viewing = null; renderStatus(lastStatus); };
  } else {
    showImage(side.image_file, side.image_file ? `${MODES[mode]} · ${fmtTime(side.last_time)}` : '');
  }
  renderHistory(s.history);
}

async function refreshStatus() {
  let s;
  try { s = await (await fetch('/api/status')).json(); } catch (e) { return; }
  lastStatus = s;
  if (!initialized) {
    // 首次加载：下拉选项、两种模式的设置从服务器取一次；之后以页面上的修改为准
    $('region').innerHTML = s.regions.map(r => `<option value="${r}">${r}</option>`).join('');
    $('period').innerHTML = s.periods.map(([k, v]) => `<option value="${k}">${v}</option>`).join('');
    modeCfg.auto = s.auto.config; modeCfg.manual = s.manual.config;
    $('period').value = s.auto.config.period || 'day';
    $('fetchOn').checked = !!s.auto.config.fetch;
    $('interval').value = s.auto.interval_sec;
    $('folder').value = s.manual.config.folder || '';
    $('stationXml').value = s.manual.config.station_xml || '';
    if (s.manual.config.start) $('tStart').value = s.manual.config.start;
    if (s.manual.config.end) $('tEnd').value = s.manual.config.end;
    setMode(mode);          // 先按服务器配置填表，再开始记录页面上的修改
    initialized = true;
    return;
  }
  renderStatus(s);
}

// ---------------------------------------------------------------- 放大镜
const LENS = { zoom: 3 };
function updateLens(e) {
  const img = $('heat'), lens = $('lens'), wrap = $('imgwrap');
  if (img.hidden || !img.complete || !img.naturalWidth) return;
  const r = img.getBoundingClientRect(), wr = wrap.getBoundingClientRect();
  const x = e.clientX - r.left, y = e.clientY - r.top;
  if (x < 0 || y < 0 || x > r.width || y > r.height) { lens.style.display = 'none'; return; }
  const Z = LENS.zoom, lw = lens.offsetWidth || 260, lh = lens.offsetHeight || 260;
  lens.style.display = 'block';
  lens.style.backgroundImage = `url("${img.src}")`;
  lens.style.backgroundSize = `${r.width * Z}px ${r.height * Z}px`;
  lens.style.backgroundPosition = `${-(x * Z - lw / 2)}px ${-(y * Z - lh / 2)}px`;
  lens.style.left = (e.clientX - wr.left - lw / 2) + 'px';
  lens.style.top = (e.clientY - wr.top - lh / 2) + 'px';
  $('lensZoom').textContent = Z.toFixed(1).replace(/\.0$/, '') + '×';
}
$('heat').addEventListener('mousemove', updateLens);
$('heat').addEventListener('mouseleave', () => { $('lens').style.display = 'none'; });
$('heat').addEventListener('wheel', (e) => {
  e.preventDefault();
  LENS.zoom = Math.min(8, Math.max(1.5, LENS.zoom * (e.deltaY < 0 ? 1.15 : 1 / 1.15)));
  updateLens(e);
}, { passive: false });

// ---------------------------------------------------------------- 事件绑定
$('tabAuto').onclick = () => setMode('auto');
$('tabManual').onclick = () => setMode('manual');
$('btnAutoStart').onclick = autoStart;
$('btnAutoStop').onclick = autoStop;
$('btnAutoRun').onclick = autoRun;
$('btnCancel').onclick = async () => {
  $('btnCancel').disabled = true;
  const r = await postJSON('/api/cancel', {});
  if (!r.ok) alert(r.message);
  setTimeout(refreshStatus, 200);
};
$('btnBrowse').onclick = browseFolder;
$('btnBrowseXml').onclick = browseXml;
$('stationXml').addEventListener('change', loadRange);
$('btnRender').onclick = () => manualRender(false);
$('btnForce').onclick = () => manualRender(true);
$('btnLatestDay').onclick = setLatestDay;
$('btnAllData').onclick = setAllData;
$('folder').addEventListener('change', () => { $('tStart').value = ''; $('tEnd').value = ''; loadRange(); });
$('autoVmax').addEventListener('change', syncVmaxInput);
['interpMethod', 'idwKernel'].forEach(id => $(id).addEventListener('change', syncInterpUI));
COMMON_IDS.forEach(id => {
  $(id).addEventListener('change', onSettingChanged);
  $(id).addEventListener('input', onSettingChanged);
});
['period', 'fetchOn', 'interval'].forEach(id => $(id).addEventListener('change', pushAutoConfig));

syncInterpUI();
syncVmaxInput();
refreshStatus();
setInterval(refreshStatus, 2000);
</script>
</body>
</html>
"""


def main():
    parser = argparse.ArgumentParser(description="上海加速度热力图 - 本地网页控制台")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=5055)
    parser.add_argument("--auto", action="store_true", help="启动时直接开启自动模式")
    parser.add_argument("--interval", type=float, default=DEFAULT_INTERVAL_S,
                        help=f"自动模式每轮间隔（秒），默认 {DEFAULT_INTERVAL_S}")
    args = parser.parse_args()
    STATE["auto"]["interval_sec"] = max(MIN_INTERVAL_S, args.interval)
    if args.auto:
        print(_start_auto()[1])
    print(f"打开浏览器访问: http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()

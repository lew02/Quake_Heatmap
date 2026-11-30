# -*- coding: utf-8 -*-
"""
cache_store.py
--------------
增量渲染用的缓存层。

缓存的单位是"台站 × 文件日"（例如 20260831.JS.CZ.mseed 这一天的数据）：
  * 每个条目记下文件指纹(文件名+大小+修改时间+算法版本)，指纹没变就不重新读 mseed；
  * 条目里保存按小时时窗的中间结果（平方和、样点数、峰值、功率谱，见 station_io）。
    文件被追加写入（指纹变了）时，输入没变的时窗直接复用，只算新增/变化的时窗。
渲染时按所选时间区间，把各日条目里落在区间内的小时时窗拼起来，再汇总成 RMS / PGA / 主频
（station_io.summarize_windows）。因此同一份缓存可以支持任意按整点划分的时间区间，
只有区间内还没算过的日期才需要读文件计算。

同一个缓存文件可以放多个数据文件夹的条目（条目键带文件夹路径），切换文件夹不会互相清掉。

需要计算的条目可以多进程并行（见 max_workers）：每个台站日的读取/去响应/频谱计算互相独立。
"""
from __future__ import annotations

import json
import math
import os
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from datetime import datetime, timedelta, timezone
from pathlib import Path

import station_io as sio

BJ = timezone(timedelta(hours=8))
CACHE_FORMAT = 2      # 2: 按"台站 × 文件日"缓存小时时窗（1 为旧版：每台站一条整天指标）


def _fingerprint_entry(entry: dict) -> list:
    files = []
    if entry.get("xml"):
        files.append(entry["xml"])
    files.extend(entry.get("mseed", []))
    fp = []
    for f in sorted(files, key=lambda p: str(p)):
        try:
            st = f.stat()
            fp.append([str(f), st.st_size, st.st_mtime])
        except FileNotFoundError:
            fp.append([str(f), -1, -1])
    # 把指标算法版本也算进指纹：station_io 的算法改过之后，旧缓存会自动失效并重算
    # （含影响结果的参数，如滑窗长度、地震动频带）
    fp.append(["__metrics_version__", sio.metrics_signature(), 0])
    return fp


def _compute(key, entry, bandpass, prev_windows):
    """在子进程里运行：返回 (整日指标, 时窗缓存)。"""
    return sio.compute_station(key, entry, bandpass=bandpass, prev_windows=prev_windows)


def _resolve_workers(max_workers, n_jobs):
    if max_workers is not None and max_workers <= 0:
        max_workers = os.cpu_count() or 1
    if max_workers is None or max_workers <= 1 or n_jobs <= 1:
        return 1
    return min(max_workers, n_jobs)


def _fmt_bj(ts: float) -> str:
    """UTC 时间戳 -> 北京时间文本（给状态栏/图标题用）。"""
    return datetime.fromtimestamp(ts, tz=BJ).strftime("%Y-%m-%d %H:%M")


def describe_range(t_range) -> str:
    """[t0, t1) -> "2026-08-31 00:00 ~ 2026-09-01 00:00（北京时间）"；None -> "全部数据"。"""
    if not t_range:
        return "全部数据"
    return f"{_fmt_bj(t_range[0])} ~ {_fmt_bj(t_range[1])}（北京时间）"


class RenderCache:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.data = {"format": CACHE_FORMAT, "entries": {}, "history": []}
        if self.path.exists():
            try:
                d = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(d, dict):
                    # 旧格式（"stations"：每台站一条整天指标）用不上，首次使用时按日重算；
                    # 但原样保留在文件里，旧版程序读同一个缓存文件时不受影响
                    if d.get("format") != CACHE_FORMAT:
                        d["entries"] = {}
                        d["format"] = CACHE_FORMAT
                    d.setdefault("entries", {})
                    d.setdefault("history", [])
                    self.data = d
            except Exception:  # noqa: BLE001
                pass

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        # 先写临时文件再原子替换：写到一半被中断时，旧缓存仍然完整可用
        tmp = self.path.with_name(self.path.name + ".tmp")
        # 不缩进：时窗缓存较大（每台站每小时一条），紧凑格式写得快、占空间小
        tmp.write_text(json.dumps(self.data, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        os.replace(tmp, self.path)

    # ------------------------------------------------------------------ 数据范围
    @staticmethod
    def available(folder: Path, recursive: bool = True, station_xml: Path | None = None) -> dict:
        """不做计算，只扫描文件：文件夹里有哪些日期、多少台站，以及对应的时间范围。"""
        entries = sio.scan_folder_days(Path(folder), recursive=recursive, station_xml=station_xml)
        dates = sorted({e["date"] for e in entries.values() if e["dated"]})
        stations = sorted({e["key"] for e in entries.values()})
        rng = None
        if dates:
            rng = (sio.day_range_utc(dates[0])[0], sio.day_range_utc(dates[-1])[1])
        return {"dates": dates, "n_stations": len(stations), "range": rng,
                "n_undated": sum(1 for e in entries.values() if not e["dated"])}

    def coverage(self, folder: Path, recursive: bool = True,
                 station_xml: Path | None = None) -> dict[str, list[int]]:
        """{日期: [已缓存且文件未变的台站数, 台站总数]}：网页上显示哪些日期渲染时不用再算。"""
        folder = Path(folder).resolve()
        ftag = str(folder)
        out: dict[str, list[int]] = defaultdict(lambda: [0, 0])
        for ek, e in sio.scan_folder_days(folder, recursive=recursive, station_xml=station_xml).items():
            c = self.data["entries"].get(f"{ftag}::{ek}")
            fresh = bool(c and c.get("windows") and c.get("fingerprint") == _fingerprint_entry(e))
            out[e["date"]][0] += int(fresh)
            out[e["date"]][1] += 1
        return dict(sorted(out.items()))

    # ------------------------------------------------------------------ 主入口
    def get_stations(self, folder: Path, recursive: bool = True,
                     bandpass=(0.1, 30.0), force: bool = False,
                     max_workers: int | None = None,
                     time_range: tuple[float, float] | None = None,
                     recent_hours: float | None = None,
                     progress=None, cancel=None, station_xml: Path | None = None):
        """
        返回 (stations, stats)。stations: list[StationMetrics]，为所选时间区间内的汇总指标。

        时间区间（UTC 时间戳，按整点取时窗）三选一：
          time_range=(t0, t1)   指定区间 [t0, t1)；
          recent_hours=h        最新数据往前 h 小时（按整点；含最新一个可能未满的小时）；
          都不给                文件夹里最新的一个文件日（北京时间 0 点 ~ 24 点）。
        只读取/计算与区间有交集的文件日；其余日期的缓存原样保留。
        force=True 时忽略缓存，区间内的条目全部重新计算。
        max_workers: None/1 串行；0 或负数 = CPU 核数；>=2 = 进程数。
        progress: 可选回调 progress(done, total, entry_key)，每算完一个台站日调用一次。
        cancel: 可选，返回 True 时终止计算：已算完的台站日写入缓存，然后抛出 station_io.Cancelled。
        station_xml: 指定 XML 模式（一个 StationXML 描述所有台站），见 station_io.scan_folder_days。
                     它也计入各条目的文件指纹，换 XML 或改了 XML 的台站会自动重算。
        """
        # 统一用绝对路径扫描：指纹里记的是文件路径，相对/绝对两种写法要对得上同一份缓存
        folder = Path(folder).resolve()
        ftag = str(folder)
        scanned = sio.scan_folder_days(folder, recursive=recursive, station_xml=station_xml)
        now = datetime.now(timezone.utc).isoformat(timespec="seconds")
        store = self.data["entries"]

        dates = sorted({e["date"] for e in scanned.values() if e["dated"]})
        if time_range:
            t_range = (float(time_range[0]), float(time_range[1]))
            need_dates = {d for d in dates if sio.day_range_utc(d)[0] < t_range[1]
                          and sio.day_range_utc(d)[1] > t_range[0]}
        elif recent_hours:
            t_range = None                     # 等算完、知道最新数据到哪儿以后再定
            n_days = int(math.ceil(float(recent_hours) / 24.0)) + 1
            need_dates = set(dates[-n_days:])
        else:
            t_range = sio.day_range_utc(dates[-1]) if dates else None
            need_dates = {dates[-1]} if dates else set()
        need = {k: e for k, e in scanned.items() if (not e["dated"]) or e["date"] in need_dates}

        # ---- 需要（重新）计算的条目
        to_compute, n_cached = [], 0
        for ek, entry in sorted(need.items()):
            sk = f"{ftag}::{ek}"
            fp = _fingerprint_entry(entry)
            cached = store.get(sk)
            if (not force) and cached and cached.get("fingerprint") == fp and cached.get("windows"):
                n_cached += 1
                continue
            prev = None if force or not cached else cached.get("windows")
            to_compute.append((ek, sk, entry, fp, cached is None, prev))

        new_keys, recomputed_keys, n_failed = [], [], 0
        n_win_new = n_win_reused = 0
        done = 0

        def _store(ek, sk, entry, fp, is_new, prev, m, wins):
            nonlocal n_failed, n_win_new, n_win_reused, done
            done += 1
            for wk, w in (wins or {}).items():
                if prev and wk in prev and prev[wk].get("sig") == w.get("sig"):
                    n_win_reused += 1
                else:
                    n_win_new += 1
            if m is None:
                n_failed += 1
                store.pop(sk, None)
            else:
                (new_keys if is_new else recomputed_keys).append(ek)
                store[sk] = {
                    "fingerprint": fp,
                    "meta": {"key": m.key, "network": m.network, "station": m.station,
                             "lat": m.lat, "lon": m.lon},
                    "warnings": list(m.warnings),
                    "windows": wins or {},
                    "computed_at": now,
                }
            if progress:
                try:
                    progress(done, len(to_compute), ek)
                except Exception:  # noqa: BLE001
                    pass

        workers = _resolve_workers(max_workers, len(to_compute))
        cancelled = False
        if to_compute and workers > 1:
            ex = ProcessPoolExecutor(max_workers=workers)
            try:
                futs = {ex.submit(_compute, entry["key"], entry, bandpass, prev): (ek, sk, entry, fp, is_new, prev)
                        for ek, sk, entry, fp, is_new, prev in to_compute}
                pending = set(futs)
                while pending:
                    # 每 0.3 s 醒一次检查终止标志，不必等某个台站算完
                    finished, pending = wait(pending, timeout=0.3, return_when=FIRST_COMPLETED)
                    for fut in finished:
                        args = futs[fut]
                        try:
                            m, wins = fut.result()
                        except Exception as e:  # noqa: BLE001
                            print(f"[并行计算失败] {args[0]}: {e}")
                            m, wins = None, None
                        _store(*args, m, wins)
                    if pending and cancel and cancel():
                        cancelled = True
                        break
            finally:
                if cancelled:
                    # 终止：撤掉排队的任务，直接结束正在计算的子进程（算到一半的台站日不保存）
                    for p in list((getattr(ex, "_processes", None) or {}).values()):
                        try:
                            p.terminate()
                        except Exception:  # noqa: BLE001
                            pass
                ex.shutdown(wait=not cancelled, cancel_futures=True)
        else:
            for ek, sk, entry, fp, is_new, prev in to_compute:
                if cancel and cancel():
                    cancelled = True
                    break
                try:
                    m, wins = _compute(entry["key"], entry, bandpass, prev)
                except Exception as e:  # noqa: BLE001
                    print(f"[计算失败] {ek}: {e}")
                    m, wins = None, None
                _store(ek, sk, entry, fp, is_new, prev, m, wins)
        if cancelled:
            self.save()          # 已经算完的台站日照常写入缓存，下次直接复用
            raise sio.Cancelled(f"计算中途停止，已完成 {done}/{len(to_compute)} 个台站日并写入缓存，下次直接复用")

        # 本文件夹里已经不存在的文件对应的条目，顺带清掉（其它文件夹的条目不动）
        prefix = ftag + "::"
        for sk in [k for k in store if k.startswith(prefix)]:
            if sk[len(prefix):] not in scanned:
                store.pop(sk)

        # ---- 按时间区间汇总
        used = [(ek, store[f"{ftag}::{ek}"]) for ek in sorted(need) if f"{ftag}::{ek}" in store]
        if recent_hours:
            ends = [w["t0"] + w["n"] / w["fs"] for _, c in used for w in c["windows"].values()]
            if ends:
                t1 = math.ceil(max(ends) / sio.WINDOW_S - 1e-9) * sio.WINDOW_S
                t_range = (t1 - float(recent_hours) * 3600.0, float(t1))
        h0 = h1 = None
        if t_range:
            h0 = int(math.floor(t_range[0] / sio.WINDOW_S + 1e-9))
            h1 = int(math.ceil(t_range[1] / sio.WINDOW_S - 1e-9))     # [h0, h1)

        per_station = defaultdict(list)          # 台站键 -> [(条目, {小时: [时窗, ...]}), ...]
        for ek, c in used:
            by_hour = defaultdict(list)
            for w in c["windows"].values():
                h = sio.window_hour(w)
                if h0 is None or h0 <= h < h1:
                    by_hour[h].append(w)
            if by_hour:
                per_station[c["meta"]["key"]].append((c, by_hour))

        results = []
        for key, items in sorted(per_station.items()):
            # 同一小时出现在两个文件日里（例如跨零点的记录）时，只取样点多的那一份，避免重复计入
            best = {}
            for c, by_hour in items:
                for h, ws in by_hour.items():
                    n = sum(w["n"] for w in ws)
                    if h not in best or n > best[h][0]:
                        best[h] = (n, ws, c)
            recs = [w for _, ws, _ in best.values() for w in ws]
            src = max(items, key=lambda it: sum(len(v) for v in it[1].values()))[0]
            warns = list(dict.fromkeys(w for c, _ in items for w in c.get("warnings", [])))
            m = sio.summarize_windows(src["meta"], recs, bandpass, warns)
            if m is not None:
                results.append(m)

        stats = dict(time=now, n_total=len(results), n_entries=len(need), n_cached=n_cached,
                     n_recomputed=len(new_keys) + len(recomputed_keys), n_failed=n_failed,
                     n_windows_computed=n_win_new, n_windows_reused=n_win_reused,
                     new_keys=new_keys, recomputed_keys=recomputed_keys,
                     time_range=list(t_range) if t_range else None,
                     time_range_text=describe_range(t_range),
                     dates=sorted(need_dates), folder=ftag)
        hist = {k: v for k, v in stats.items() if k not in ("new_keys", "recomputed_keys")}
        self.data["history"].append(hist)
        self.data["history"] = self.data["history"][-200:]
        self.save()
        return results, stats

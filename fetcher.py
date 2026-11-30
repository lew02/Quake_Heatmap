# -*- coding: utf-8 -*-
"""
fetcher.py
----------
从 JOpenWS 服务器增量抓取各台站的连续波形，追加写入数据文件夹，供热力图渲染使用。
请求格式参照 NTK computePSD 脚本里的 JOpenWS 客户端（该脚本已从项目中移除）：

    {url};net=JS;sta=CZ;loc=.*;cha=.*;beg=2026-08-31%2000:00:00;end=2026-08-31%2001:00:00

返回内容是 miniSEED。抓取的做法：
  * 台站列表 = 数据文件夹里有 StationXML 的台站（XML 仍需事先放好：计算要用其中的仪器响应）；
    配置了 station_xml（指定 XML 模式）时，再加上这个 XML 里所有带加速度通道的台站；
  * 每个台站从"上次抓到的位置"接着请求到"当前时间 - latency_s"，按 max_chunk_s 分段；
  * 返回的 miniSEED 按记录(record)筛选：只保留加速度通道、只保留比已有数据更新的记录，
    然后把原始字节追加到 {北京日期}.{台网}.{台站}.mseed（不重新编码，与现有文件命名一致）；
  * 返回数据的时间与请求时段对不上（例如相差 8 小时）时不写入，只报错，
    请检查 request_tz_hours 配置——不做静默的时区修正。

账号不写在代码里：放在 fetch_config.json（与本文件同目录），或用环境变量
JOPENWS_URL / JOPENWS_USER / JOPENWS_PASSWORD 覆盖。

命令行：
    python fetcher.py                            # 抓取一次（写入配置里的 data_folder，默认 source/）
    python fetcher.py --loop 60                  # 每 60 秒抓取一次
    python fetcher.py --check                    # 只显示配置（不显示密码）
"""
from __future__ import annotations

import argparse
import io
import json
import os
import socket
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlsplit

import requests
from obspy import UTCDateTime, read
from obspy.io.mseed.util import get_record_information

import station_io as sio

APP_DIR = Path(__file__).parent
CONFIG_PATH = Path(os.environ.get("JOPENWS_CONFIG", APP_DIR / "fetch_config.json"))

DEFAULTS = {
    "url": "",                    # 例如 http://<服务器>:8080/jopens-ws/app/aws/gwfw
    "user": "",
    "password": "",
    "loc": ".*",                  # 位置码（正则），.* = 全部
    "cha": ".*",                  # 通道（正则），.* = 全部；落盘时再按 accel_only 筛选
    "request_tz_hours": 0,        # beg/end 参数用哪个时区书写：0 = UTC（computePSD 的写法），8 = 北京时间
    "file_day_tz_hours": 8,       # 文件按哪个时区的日期命名：8 = 北京日期（与现有 20260831.*.mseed 一致）
    "latency_s": 30,              # 不请求最近这么多秒：服务器端数据可能还没到齐
    "max_chunk_s": 3600,          # 单次请求的最长时段
    "max_chunks_per_station": 24, # 一次抓取每个台站最多请求几段（首次补齐一整天 = 24 段）
    "gap_giveup_s": 1800,         # 某段请求一直没有数据、且已过去这么久，就认为是真实空档，不再重试
    "timeout_s": 60,
    "threads": 8,                 # 同时请求的台站数
    "accel_only": True,           # 只保存加速度通道（速度计通道不参与计算，可省一半磁盘）
    "keep_days": 0,               # >0 时删除本程序写入的、早于这么多天的 mseed 文件；0 = 不删除
    "data_folder": "source",      # 自动模式的数据目录（抓取写入、渲染读取）；相对路径相对于程序目录
    "station_xml": "",            # 指定 XML 模式：一个 StationXML 描述所有台站（抓取的台站列表 + 计算用的坐标/响应）；
                                  # 空 = 每台站在数据目录里各配一个 xml。相对路径相对于程序目录
}

_STATE_LOCK = threading.Lock()


# ------------------------------------------------------------------ 配置
def load_config(path: Path | None = None) -> dict:
    cfg = dict(DEFAULTS)
    p = Path(path) if path else CONFIG_PATH
    if p.exists():
        cfg.update(json.loads(p.read_text(encoding="utf-8")))
    for env, key in (("JOPENWS_URL", "url"), ("JOPENWS_USER", "user"), ("JOPENWS_PASSWORD", "password")):
        if os.environ.get(env):
            cfg[key] = os.environ[env]
    return cfg


def is_configured(cfg: dict) -> bool:
    return bool(cfg.get("url"))


def data_folder(cfg: dict) -> Path:
    """自动模式的数据目录：配置里的 data_folder，相对路径相对于程序目录。"""
    p = Path(str(cfg.get("data_folder") or "source")).expanduser()
    return p if p.is_absolute() else (APP_DIR / p)


def station_xml_path(cfg: dict) -> Path | None:
    """自动模式的"指定 XML"：配置里的 station_xml，相对路径相对于程序目录；没配置时为 None。"""
    raw = str(cfg.get("station_xml") or "").strip()
    if not raw:
        return None
    p = Path(raw).expanduser()
    return p if p.is_absolute() else (APP_DIR / p)


def check_reachable(cfg: dict, timeout: float = 5.0) -> str | None:
    """抓取前先试连一次服务器：连不上就直接返回原因，避免每个台站都等到超时。"""
    u = urlsplit(cfg["url"].split(";", 1)[0])
    host, port = u.hostname, u.port or (443 if u.scheme == "https" else 80)
    if not host:
        return f"服务器地址无法解析：{cfg['url']}"
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return None
    except OSError as e:
        return f"无法连接服务器 {host}:{port}（{e}），本次跳过抓取"


def describe(cfg: dict) -> str:
    """给网页/日志看的配置摘要（不含密码）。"""
    if not is_configured(cfg):
        return "未配置服务器地址"
    tz = cfg["request_tz_hours"]
    return (f"{cfg['url']}")


# ------------------------------------------------------------------ 状态
def _state_path(state_dir: Path) -> Path:
    return Path(state_dir) / "fetch_state.json"


def load_state(state_dir: Path) -> dict:
    p = _state_path(state_dir)
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001
            pass
    return {"stations": {}, "files": [], "runs": []}


def save_state(state_dir: Path, state: dict):
    p = _state_path(state_dir)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, p)


# ------------------------------------------------------------------ 工具
def _fmt_param(t: UTCDateTime, tz_hours: float) -> str:
    return (t + tz_hours * 3600).strftime("%Y-%m-%d %H:%M:%S").replace(" ", "%20")


def build_url(cfg: dict, net: str, sta: str, beg: UTCDateTime, end: UTCDateTime) -> str:
    tz = float(cfg["request_tz_hours"])
    return (f"{cfg['url']};net={net};sta={sta};loc={cfg['loc']};cha={cfg['cha']};"
            f"beg={_fmt_param(beg, tz)};end={_fmt_param(end, tz)}")


def _day_start(t: UTCDateTime, tz_hours: float) -> UTCDateTime:
    """t 所在"文件日"（按 file_day_tz_hours 时区的自然日）的起点，返回 UTC 时刻。"""
    local = t + tz_hours * 3600
    return UTCDateTime(local.year, local.month, local.day) - tz_hours * 3600


def _day_tag(t: UTCDateTime, tz_hours: float) -> str:
    return (t + tz_hours * 3600).strftime("%Y%m%d")


def split_records(raw: bytes):
    """把 miniSEED 字节流拆成 [(记录信息, 字节片段), ...]；遇到无法解析的尾部即停止。"""
    out, off, n = [], 0, len(raw)
    buf = io.BytesIO(raw)
    while off + 48 <= n:
        try:
            info = get_record_information(buf, offset=off)
        except Exception:  # noqa: BLE001
            break
        rl = int(info.get("record_length") or 0)
        if rl <= 0 or off + rl > n:
            break
        out.append((info, raw[off:off + rl]))
        off += rl
    return out, off


def _rec_id(info: dict) -> str:
    return f"{info['network']}.{info['station']}.{info['location']}.{info['channel']}"


def _accel_channels(xml: Path | None, key: str | None = None) -> set[str]:
    if xml is None:
        return set()
    chan_meta, _ = sio.read_channel_info(xml, station_key=key)
    return {cid for cid, m in chan_meta.items() if m.get("units") and "M/S**2" in m["units"].upper()}


def _existing_channel_ends(path: Path) -> dict:
    """已有文件里各通道数据的结束时刻（只读头信息，不解码）。"""
    ends: dict[str, UTCDateTime] = {}
    if not path.exists() or path.stat().st_size == 0:
        return ends
    try:
        for tr in read(str(path), headonly=True):
            if tr.id not in ends or tr.stats.endtime > ends[tr.id]:
                ends[tr.id] = tr.stats.endtime
    except Exception:  # noqa: BLE001
        pass
    return ends


def _repair_tail(path: Path, reclen: int) -> int:
    """上次追加写入被中断时，文件末尾可能留下半条记录；截掉它，避免后续记录错位。返回截掉的字节数。"""
    if reclen <= 0 or not path.exists():
        return 0
    size = path.stat().st_size
    extra = size % reclen
    if extra:
        with open(path, "r+b") as fh:
            fh.truncate(size - extra)
    return extra


# ------------------------------------------------------------------ 抓取一个台站
def fetch_station(cfg: dict, folder: Path, key: str, xml: Path | None, st_state: dict,
                  now: UTCDateTime, session: requests.Session, cancel=None) -> dict:
    """
    抓取一个台站从上次位置到现在的数据。st_state 是该台站的状态（会被就地更新）：
        chan_end: {通道id: 已有数据的结束时刻(ISO)}，next_beg: 下一次请求的起点(ISO)
    cancel: 可选，返回 True 时在下一段请求前停下（已写入的数据和进度照常保存）。
    返回 {ok, bytes, records, error, files}。
    """
    net, sta = key.split(".", 1)
    tz_file = float(cfg["file_day_tz_hours"])
    end_all = now - float(cfg["latency_s"])
    today0 = _day_start(end_all, tz_file)
    keep = _accel_channels(xml, key) if cfg.get("accel_only", True) else set()

    chan_end = {k: UTCDateTime(v) for k, v in (st_state.get("chan_end") or {}).items()}
    today_file = folder / f"{_day_tag(end_all, tz_file)}.{key}.mseed"
    if not chan_end and today_file.exists():           # 首次运行但当天文件已存在：从文件末尾接着抓
        chan_end = _existing_channel_ends(today_file)
        if keep:
            chan_end = {k: v for k, v in chan_end.items() if k in keep}
    if st_state.get("next_beg"):
        beg = UTCDateTime(st_state["next_beg"])
    elif chan_end:
        beg = min(chan_end.values())
    else:
        beg = today0
    # 最多回补到前一天的开头：跨过午夜时先把前一天的尾巴补完整，更早的数据不再追（渲染只用最新日期的文件）
    beg = max(beg, today0 - 86400)

    res = {"ok": True, "bytes": 0, "records": 0, "error": None, "files": []}
    chunk = float(cfg["max_chunk_s"])
    n_chunks = 0
    while beg < end_all - 1 and n_chunks < int(cfg["max_chunks_per_station"]):
        if cancel and cancel():
            break                                        # 用户终止：停在两段请求之间，进度照常记下
        day_end = _day_start(beg, tz_file) + 86400
        end = min(end_all, beg + chunk, day_end)       # 请求不跨"文件日"，每段只写一个文件
        url = build_url(cfg, net, sta, beg, end)
        auth = (cfg["user"], cfg["password"]) if cfg.get("user") else None
        try:
            r = session.get(url, auth=auth, timeout=(10.0, float(cfg["timeout_s"])))
            r.raise_for_status()
        except Exception as e:  # noqa: BLE001
            res.update(ok=False, error=f"请求失败：{e}")
            break
        recs, used = split_records(r.content)
        if r.content and not recs:
            res.update(ok=False, error=f"返回内容不是 miniSEED（{len(r.content)} 字节，开头 {r.content[:60]!r}）")
            break
        # 时间核对：返回数据整体落在请求时段以外，多半是时区不一致（例如差 8 小时）
        if recs:
            t_min = min(UTCDateTime(i["starttime"]) for i, _ in recs)
            t_max = max(UTCDateTime(i["endtime"]) for i, _ in recs)
            if t_min > end + 60 or t_max < beg - 60:
                off_h = (t_min - beg) / 3600.0
                res.update(ok=False, error=(f"返回数据时间与请求时段不符（相差约 {off_h:+.1f} 小时），"
                                            "未写入；请检查 fetch_config.json 的 request_tz_hours"))
                break
        kept, seen = [], set()
        for info, blob in recs:
            cid = _rec_id(info)
            if keep and cid not in keep:
                continue
            seen.add(cid)
            r_end = UTCDateTime(info["endtime"])
            if cid in chan_end and r_end <= chan_end[cid]:
                continue                                 # 已有的数据，不重复写入
            kept.append((cid, r_end, blob))
        if not kept and seen and min(chan_end[c] for c in seen) >= end - 1:
            beg = end                                    # 这段数据之前已经抓过
            n_chunks += 1
            continue
        if kept:
            path = folder / f"{_day_tag(beg, tz_file)}.{key}.mseed"
            data = b"".join(b for _, _, b in kept)
            if len({len(b) for _, _, b in kept}) == 1:
                _repair_tail(path, len(kept[0][2]))
            with open(path, "ab") as fh:                 # 一次性写入整段，避免留下半条记录
                fh.write(data)
            for cid, r_end, _ in kept:
                if cid not in chan_end or r_end > chan_end[cid]:
                    chan_end[cid] = r_end
            res["bytes"] += len(data)
            res["records"] += len(kept)
            if str(path) not in res["files"]:
                res["files"].append(str(path))
            # 下一段从本次返回的各通道里最落后的那个接着请求（本次没出现的通道不拖住进度）
            nxt = min(chan_end[c] for c in seen)
            if nxt >= end - 1:
                beg = end
            elif nxt > beg:
                beg = nxt
            else:
                beg = end                                # 没有前进：避免原地反复请求
        else:
            if now - end >= float(cfg["gap_giveup_s"]):
                beg = end                                # 这段很久以前就没数据：当作真实空档，往后走
            else:
                break                                    # 最近的数据可能还没到，下次再试
        n_chunks += 1

    st_state["chan_end"] = {k: str(v) for k, v in chan_end.items()}
    st_state["next_beg"] = str(beg)
    st_state["last_try"] = str(now)
    if res["ok"]:
        st_state["last_ok"] = str(now)
        st_state["last_error"] = None
    else:
        st_state["last_error"] = res["error"]
    return res


# ------------------------------------------------------------------ 抓取全部台站
def fetch_all(folder: str | Path, state_dir: str | Path, cfg: dict | None = None,
              log=print, now: UTCDateTime | None = None, cancel=None) -> dict:
    """
    抓取文件夹里所有有 StationXML 的台站，返回汇总信息。now 仅供测试时模拟当前时刻。
    cancel: 可选，返回 True 时尽快停下：还没开始的台站跳过，进行中的台站在下一段请求前停下
    （正在等待的那一次请求会等到返回或超时）；summary["cancelled"] 为 True。
    """
    cfg = cfg or load_config()
    folder, state_dir = Path(folder), Path(state_dir)
    t_start = time.time()
    now = now or UTCDateTime()
    summary = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "n_stations": 0, "n_ok": 0, "n_failed": 0, "n_with_data": 0,
               "bytes": 0, "errors": {}, "elapsed_s": 0.0}
    if not is_configured(cfg):
        summary["errors"]["_config"] = "未配置服务器地址（fetch_config.json 的 url 或环境变量 JOPENWS_URL）"
        return summary
    if not folder.is_dir():
        summary["errors"]["_config"] = f"数据文件夹不存在：{folder}"
        return summary

    why = check_reachable(cfg)
    if why:
        summary["errors"]["_config"] = why
        log(f"[抓取] {why}")
        return summary

    try:
        master = sio.resolve_station_xml(station_xml_path(cfg))
    except FileNotFoundError as e:
        summary["errors"]["_config"] = f"{e}（fetch_config.json 的 station_xml）"
        log(f"[抓取] {summary['errors']['_config']}")
        return summary
    entries = sio.scan_folder(folder, station_xml=master)
    stations = {k: e["xml"] for k, e in entries.items() if e.get("xml")}
    # 只有 XML、还没有任何 mseed 的台站也要抓
    for p in folder.rglob("*.xml"):
        if master is not None and p.resolve() == master:
            continue
        k = sio.station_key_from_stem(p.stem)
        stations.setdefault(k, p)
    # 指定 XML 模式：XML 里的台站都抓（accel_only 时只抓有加速度通道的台站），并统一用这个 XML 筛选通道
    if master is not None:
        for k in sio.inventory_station_keys(master, accel_only=bool(cfg.get("accel_only", True))):
            stations[k] = master
    summary["n_stations"] = len(stations)

    with _STATE_LOCK:
        state = load_state(state_dir)
        st_states = state.setdefault("stations", {})
        for key in stations:
            st_states.setdefault(key, {})

        def _one(item):
            key, xml = item
            s = st_states[key]
            if cancel and cancel():
                return key, {"ok": True, "bytes": 0, "records": 0, "error": None, "files": [], "skipped": True}
            try:
                with requests.Session() as session:
                    return key, fetch_station(cfg, folder, key, xml, s, now, session, cancel)
            except Exception as e:  # noqa: BLE001
                s["last_error"] = f"{type(e).__name__}: {e}"
                return key, {"ok": False, "bytes": 0, "records": 0, "error": s["last_error"], "files": []}

        with ThreadPoolExecutor(max_workers=max(1, int(cfg["threads"]))) as ex:
            results = list(ex.map(_one, sorted(stations.items())))

        written = set(state.setdefault("files", []))
        summary["cancelled"] = bool(cancel and cancel())
        summary["n_skipped"] = sum(1 for _, r in results if r.get("skipped"))
        for key, r in results:
            summary["bytes"] += r["bytes"]
            if r["ok"]:
                summary["n_ok"] += 1
            else:
                summary["n_failed"] += 1
                summary["errors"][key] = r["error"]
            if r["bytes"]:
                summary["n_with_data"] += 1
            written.update(r["files"])
        state["files"] = sorted(written)
        _cleanup(cfg, state, now, log)
        summary["elapsed_s"] = round(time.time() - t_start, 1)
        state.setdefault("runs", []).append({k: summary[k] for k in
                                             ("time", "n_stations", "n_ok", "n_failed", "n_with_data", "bytes", "elapsed_s")})
        state["runs"] = state["runs"][-200:]
        save_state(state_dir, state)

    log(f"[抓取] {summary['n_ok']}/{summary['n_stations']} 个台站成功，{summary['n_with_data']} 个有新数据，"
        f"共 {summary['bytes'] / 1e6:.1f} MB，用时 {summary['elapsed_s']} s")
    for k, e in list(summary["errors"].items())[:10]:
        log(f"[抓取失败] {k}: {e}")
    return summary


def _cleanup(cfg: dict, state: dict, now: UTCDateTime, log):
    """keep_days > 0 时，删除本程序写入过的、早于 keep_days 天的 mseed 文件（不动用户原有文件）。"""
    days = int(cfg.get("keep_days") or 0)
    if days <= 0:
        return
    cutoff = _day_tag(now - days * 86400, float(cfg["file_day_tz_hours"]))
    keep = []
    for f in state.get("files", []):
        p = Path(f)
        tag = p.name.split(".")[0]
        if tag.isdigit() and len(tag) == 8 and tag < cutoff:
            try:
                p.unlink(missing_ok=True)
                log(f"[清理] 删除 {p.name}")
            except OSError as e:
                log(f"[清理失败] {p.name}: {e}")
                keep.append(f)
        else:
            keep.append(f)
    state["files"] = keep


def main():
    ap = argparse.ArgumentParser(description="从 JOpenWS 服务器增量抓取台站波形")
    ap.add_argument("--folder", default=None, help="数据目录，默认取配置里的 data_folder（source）")
    ap.add_argument("--state-dir", default=str(APP_DIR / ".render_state"))
    ap.add_argument("--config", default=None, help="配置文件，默认 fetch_config.json")
    ap.add_argument("--loop", type=float, default=0, help=">0 时每隔这么多秒抓取一次")
    ap.add_argument("--check", action="store_true", help="只显示配置（不显示密码）")
    args = ap.parse_args()
    cfg = load_config(args.config)
    folder = Path(args.folder) if args.folder else data_folder(cfg)
    if args.check:
        print(describe(cfg))
        print("数据目录:", folder)
        return
    while True:
        fetch_all(folder, args.state_dir, cfg)
        if args.loop <= 0:
            break
        time.sleep(args.loop)


if __name__ == "__main__":
    main()

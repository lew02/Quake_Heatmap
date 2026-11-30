# -*- coding: utf-8 -*-
"""
cjk_fonts.py
------------
给 matplotlib 指定中文字体
手动指定字体：环境变量 HEATMAP_FONT="Microsoft YaHei"，或命令行 --font。
"""
from __future__ import annotations

import os
import sys

from matplotlib import font_manager, rcParams

# 允许使用的字体，按优先级从上到下（只认这几个，不做其它兜底）
_PREFERRED_FAMILIES = [
    "Google Sans Flex",
    "PingFang SC",           # 苹方（macOS 自带；没有单独叫 "PingFang" 的字体名）
    "PingFang TC",
    "PingFang HK",
    "Microsoft YaHei",       # 微软雅黑（Windows 自带）
]

_PROBE_CHARS = "上海台站"


def _font_path_for(family: str) -> str | None:
    """字体名 -> 字体文件路径；找不到返回 None。"""
    try:
        return font_manager.findfont(font_manager.FontProperties(family=family),
                                      fallback_to_default=False)
    except Exception:  # noqa: BLE001  (找不到时 matplotlib 会抛 ValueError)
        return None


def _has_cjk_glyphs(font_path: str) -> bool:
    """打开字体文件，直接查字符表确认它真的含汉字（而不是名字看着像）。"""
    try:
        from matplotlib import ft2font
        face = ft2font.FT2Font(str(font_path))
    except Exception:  # noqa: BLE001
        # 打不开字体文件（比如某些 .ttc 集合字体）时不做判断，宁可放行
        return True
    try:
        return all(face.get_char_index(ord(c)) != 0 for c in _PROBE_CHARS)
    finally:
        del face


def _check(family: str) -> tuple[bool, bool]:
    """返回 (本机是否装了该字体, 是否真的含汉字)。"""
    path = _font_path_for(family)
    if not path:
        return False, False
    return True, _has_cjk_glyphs(path)


def _rebuild_font_cache() -> bool:
    """让 matplotlib 丢掉字体缓存重新扫一遍（刚装完字体时缓存可能是旧的）。"""
    loader = getattr(font_manager, "_load_fontmanager", None)
    if loader is None:
        return False
    try:
        loader(try_read_cache=False)
        return True
    except Exception:  # noqa: BLE001
        return False


def find_cjk_font(preferred: str | None = None) -> tuple[str | None, str]:
    """
    在指定的三个字体里，按优先级找一个本机装了、且确实含汉字的。
    返回 (字体名 或 None, 说明信息)；preferred（命令行/环境变量指定）优先级最高。
    """
    notes: list[str] = []
    if preferred:
        installed, ok = _check(preferred)
        if installed and ok:
            return preferred, f"使用指定的中文字体: {preferred}"
        notes.append(f"指定的字体 {preferred!r} "
                      + ("已安装但不含汉字，已跳过" if installed else "本机没装，已跳过"))

    def _try() -> tuple[str | None, str | None]:
        """返回 (选中的字体, 被跳过字体的说明)。"""
        skipped = []
        for family in _PREFERRED_FAMILIES:
            installed, ok = _check(family)
            if installed and ok:
                return family, None
            if installed and not ok:
                skipped.append(f"{family}(已安装但不含汉字，跳过)")
        return None, "、".join(skipped) if skipped else None

    family, skipped = _try()
    if family is None:
        # 可能是字体刚装上、matplotlib 的字体缓存还是旧的，重建缓存再试一次
        if _rebuild_font_cache():
            family, skipped = _try()
            if family:
                return family, "；".join(notes + [f"重建字体缓存后选中: {family}"])

    if family:
        if skipped:
            notes.append(skipped)
        return family, "；".join(notes + [f"选中的中文字体: {family}"])
    if skipped:
        notes.append(skipped)
    return None, "；".join(notes + ["指定的三个字体一个都没找到"])


def apply_cjk_font(preferred: str | None = None, verbose: bool = True) -> str | None:
    """
    设置 matplotlib 的全局字体，让图上中文正常显示。
    返回实际用上的字体名（None 表示三个字体都没有，中文会显示成方块）。
    优先顺序：显式参数 > 环境变量 HEATMAP_FONT > 内置优先级清单。
    """
    if preferred is None:
        preferred = os.environ.get("HEATMAP_FONT") or None

    family, note = find_cjk_font(preferred)

    if family is None:
        if verbose:
            print("[字体警告] " + note + "，图中的中文会显示成方块(□□□)。\n"
                  "           请安装其中任意一个字体：\n"
                  "             Google Sans Flex  https://fonts.google.com/specimen/Google+Sans+Flex\n"
                  "             苹方 PingFang       macOS 自带\n"
                  "             微软雅黑 Microsoft YaHei  Windows 自带\n"
                  "           或手动指定一个已装好的中文字体名：\n"
                  "             set HEATMAP_FONT=Microsoft\\ YaHei        (cmd)\n"
                  "             export HEATMAP_FONT='Microsoft YaHei'      (bash)\n"
                  "             或加参数 --font \"Microsoft YaHei\"\n"
                  "           查看本机可用字体：python accel_heatmap.py --list-fonts",
                  file=sys.stderr)
        return None

    # 只用选中的这个字体（不挂 DejaVu Sans 等其它字体做回退，
    # 避免缺字时又悄悄回退到无中文字形的字体上、把问题藏起来）
    rcParams["font.family"] = "sans-serif"
    rcParams["font.sans-serif"] = [family]
    # 有些中文字体没有 U+2212(数学减号)，负号会变方块，这里改用 ASCII 的 '-'
    rcParams["axes.unicode_minus"] = False

    if verbose:
        print("[字体] " + note)
    return family


def list_usable_cjk_fonts() -> list[str]:
    """列出本机装了、且实测含汉字的候选字体（给 --list-fonts 用）。"""
    return [f for f in _PREFERRED_FAMILIES if all(_check(f))]

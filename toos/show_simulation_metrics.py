#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
一键读取 simulation_results.json 并输出关键指标表格。

用法示例：
1) 默认读取 log/eval 下最新一次结果：
   python toos/show_simulation_metrics.py

2) 指定某次评估目录：
   python toos/show_simulation_metrics.py -i log/eval/pdm_lite-rift_pluto-rule-seed5

3) 指定 json 文件：
   python toos/show_simulation_metrics.py -i log/eval/pdm_lite-rift_pluto-rule-seed5/simulation_results.json

4) 查看目录下所有结果的汇总：
   python toos/show_simulation_metrics.py -i log/eval --all --no-routes
"""

from __future__ import annotations

import argparse
import ast
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence


@dataclass(frozen=True)
class MetricSpec:
    """描述一个要提取的关键指标。"""

    label: str
    path: tuple[str, ...]
    kind: str = "float"
    precision: int = 3
    default: Any = "N/A"


GLOBAL_METRICS: tuple[MetricSpec, ...] = (
    MetricSpec("status", ("_checkpoint", "global_record", "status"), kind="str"),
    MetricSpec("entry_status", ("entry_status",), kind="str"),
    MetricSpec("score_composed", ("_checkpoint", "global_record", "scores_mean", "score_composed")),
    MetricSpec("score_route", ("_checkpoint", "global_record", "scores_mean", "score_route")),
    MetricSpec("score_penalty", ("_checkpoint", "global_record", "scores_mean", "score_penalty")),
    MetricSpec("collisions_vehicle", ("_checkpoint", "global_record", "infractions", "collisions_vehicle")),
    MetricSpec("collisions_pedestrian", ("_checkpoint", "global_record", "infractions", "collisions_pedestrian")),
    MetricSpec("collisions_layout", ("_checkpoint", "global_record", "infractions", "collisions_layout")),
    MetricSpec("min_speed_infractions", ("_checkpoint", "global_record", "infractions", "min_speed_infractions")),
    MetricSpec("route_timeout", ("_checkpoint", "global_record", "infractions", "route_timeout")),
    MetricSpec("duration_game(s)", ("_checkpoint", "global_record", "meta", "duration_game")),
    MetricSpec("duration_system(s)", ("_checkpoint", "global_record", "meta", "duration_system")),
    MetricSpec("cbv_collision_count", ("_checkpoint", "global_record", "meta", "cbv_collision_count"), kind="int"),
    MetricSpec("cbv_count", ("_checkpoint", "global_record", "meta", "cbv_count"), kind="int"),
    MetricSpec("cbv_progress", ("_checkpoint", "global_record", "meta", "cbv_progress")),
    MetricSpec("ego_RTTC_mean", ("labels_values", "ego_RTTC_mean")),
    MetricSpec("ego_ACT_mean", ("labels_values", "ego_ACT_mean")),
    MetricSpec("ego_EI_mean", ("labels_values", "ego_EI_mean")),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="读取 simulation_results.json 并输出关键指标表。")
    parser.add_argument(
        "-i",
        "--input",
        default="log/eval",
        help="输入路径：可为 simulation_results.json、某次评估目录、或包含多次评估的父目录（默认 log/eval）",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="当输入为父目录时，输出其中全部 simulation_results.json（默认只取最新一个）",
    )
    parser.add_argument(
        "--no-routes",
        action="store_true",
        help="不显示逐 route 表格，只输出全局汇总",
    )
    parser.add_argument(
        "--max-routes",
        type=int,
        default=10,
        help="逐 route 表格最多显示多少条（默认 10）",
    )
    return parser.parse_args()


def deep_get(data: Any, path: Sequence[str], default: Any) -> Any:
    cur = data
    for key in path:
        if isinstance(cur, dict) and key in cur:
            cur = cur[key]
        else:
            return default
    return cur


def format_value(value: Any, spec: MetricSpec) -> str:
    if value is None:
        return str(spec.default)

    if spec.kind == "str":
        return str(value)
    if spec.kind == "int":
        try:
            return str(int(value))
        except (TypeError, ValueError):
            return str(value)

    if isinstance(value, (int, float)):
        return f"{float(value):.{spec.precision}f}"
    return str(value)


def render_table(headers: Sequence[str], rows: Sequence[Sequence[str]]) -> str:
    if not rows:
        return "(empty)"

    widths = [len(h) for h in headers]
    for row in rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(str(cell)))

    def _line(ch: str = "-") -> str:
        return "+-" + "-+-".join(ch * w for w in widths) + "-+"

    def _row(cells: Sequence[str]) -> str:
        return "| " + " | ".join(str(c).ljust(widths[i]) for i, c in enumerate(cells)) + " |"

    lines = [_line(), _row(headers), _line("=")]
    for row in rows:
        lines.append(_row(row))
    lines.append(_line())
    return "\n".join(lines)


def find_simulation_jsons(input_path: Path, select_all: bool) -> list[Path]:
    if input_path.is_file():
        if input_path.name != "simulation_results.json":
            raise FileNotFoundError(f"输入文件不是 simulation_results.json: {input_path}")
        return [input_path]

    if not input_path.exists():
        raise FileNotFoundError(f"输入路径不存在: {input_path}")

    direct = input_path / "simulation_results.json"
    if direct.exists():
        return [direct]

    candidates = sorted(
        input_path.glob("*/simulation_results.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    if not candidates:
        raise FileNotFoundError(f"在 {input_path} 下未找到 */simulation_results.json")

    return candidates if select_all else [candidates[0]]


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    labels = data.get("labels", [])
    values = data.get("values", [])
    labels_values: dict[str, Any] = {}
    for label, value in zip(labels, values):
        labels_values[label] = parse_maybe_literal(value)
    data["labels_values"] = labels_values
    return data


def parse_maybe_literal(value: Any) -> Any:
    """把字符串尽可能恢复成原始类型（float/int/list/dict），失败则保持原样。"""
    if not isinstance(value, str):
        return value
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value


def extract_global_rows(result: dict[str, Any]) -> list[list[str]]:
    rows: list[list[str]] = []
    for spec in GLOBAL_METRICS:
        value = deep_get(result, spec.path, spec.default)
        rows.append([spec.label, format_value(value, spec)])
    return rows


def extract_route_rows(result: dict[str, Any], max_rows: int) -> list[list[str]]:
    records = deep_get(result, ("_checkpoint", "records"), [])
    if not isinstance(records, list):
        return []

    rows: list[list[str]] = []
    for r in records[:max_rows]:
        score = deep_get(r, ("scores", "score_composed"), "N/A")
        duration_game = deep_get(r, ("meta", "duration_game"), "N/A")
        duration_system = deep_get(r, ("meta", "duration_system"), "N/A")
        rows.append(
            [
                str(r.get("index", "N/A")),
                str(r.get("town_name", "N/A")),
                str(r.get("route_id", "N/A")),
                str(r.get("status", "N/A")),
                f"{float(score):.3f}" if isinstance(score, (int, float)) else str(score),
                str(r.get("num_infractions", "N/A")),
                f"{float(duration_game):.3f}" if isinstance(duration_game, (int, float)) else str(duration_game),
                f"{float(duration_system):.3f}" if isinstance(duration_system, (int, float)) else str(duration_system),
            ]
        )
    return rows


def print_one_result(path: Path, result: dict[str, Any], show_routes: bool, max_routes: int) -> None:
    print(f"\n=== {path} ===")
    print("\n[Global Metrics]")
    global_headers = ["Metric", "Value"]
    print(render_table(global_headers, extract_global_rows(result)))

    if not show_routes:
        return

    route_rows = extract_route_rows(result, max_rows=max_routes)
    if route_rows:
        print("\n[Route Metrics]")
        route_headers = [
            "index",
            "town",
            "route_id",
            "status",
            "score_composed",
            "num_infractions",
            "duration_game(s)",
            "duration_system(s)",
        ]
        print(render_table(route_headers, route_rows))


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    show_routes = not args.no_routes

    json_paths = find_simulation_jsons(input_path, select_all=args.all)
    if len(json_paths) == 1:
        selected_from_dir = input_path.is_dir() and (input_path / "simulation_results.json").exists() is False
        if selected_from_dir:
            print(f"[INFO] 自动选择最新结果: {json_paths[0]}")
    else:
        print(f"[INFO] 共找到 {len(json_paths)} 个结果文件。")

    for json_path in json_paths:
        result = load_json(json_path)
        print_one_result(json_path, result, show_routes=show_routes, max_routes=args.max_routes)


if __name__ == "__main__":
    main()

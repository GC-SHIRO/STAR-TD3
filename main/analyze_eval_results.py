#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Analyze eval results produced by eval script:
- Input:
  - episode_metrics_<run_name>.jsonl  (each line: one episode record)
  - optional: detailed_trajectories_<run_name>.csv
- Output:
  - summary_metrics_<run_name>.csv
  - episode_metrics_<run_name>.csv  (jsonl -> csv)
  - (optional) traj_summary_<run_name>.csv
IDE-friendly: no CLI required.
"""

import os
import json
import argparse
import numpy as np
import pandas as pd


# ===================== IDE 开关区（不想命令行就改这里） =====================
IDE_DATA_DIR = "/home/herbertlin/桌面/work/Landing_new/evaluation_data/"
IDE_RUN_NAME = "td3lstm_80000"   # 必须与评估脚本里的 IDE_RUN_NAME 一致
IDE_USE_CLI = False             # False: IDE点运行模式；True: 使用命令行参数
# ========================================================================


def _tagged(name: str, run_name: str) -> str:
    rn = str(run_name).strip()
    if rn == "":
        return name
    base, ext = os.path.splitext(name)
    return f"{base}_{rn}{ext}"


def _read_jsonl(path: str):
    rows = []
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return rows
    with open(path, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                if isinstance(obj, dict):
                    rows.append(obj)
            except Exception as e:
                print(f"[Warn] JSONL parse error at line {ln}: {e}")
    return rows


def _safe_float(x):
    try:
        if x is None:
            return np.nan
        return float(x)
    except Exception:
        return np.nan


def _is_success(result_str: str) -> bool:
    return str(result_str).startswith("SUCCESS")


def _is_usable(result_str: str) -> bool:
    s = str(result_str)
    return s.startswith("SUCCESS") or s.startswith("FAILED")


def _compute_summary(df: pd.DataFrame):
    if df.empty:
        return pd.DataFrame([{
            "Metric": "NoData",
            "Value": np.nan
        }])

    # episode 口径：以 Result 判断可用
    results = df.get("Result", pd.Series([], dtype=str)).astype(str)
    n_all = len(df)
    n_usable = int(np.sum(results.apply(_is_usable)))
    n_success = int(np.sum(results.apply(_is_success)))

    sr_over_usable = 100.0 * n_success / max(n_usable, 1)
    sr_over_all = 100.0 * n_success / max(n_all, 1)

    def ms(col):
        if col not in df.columns:
            return (np.nan, np.nan)
        x = pd.to_numeric(df[col], errors="coerce")
        return (float(np.nanmean(x.values)), float(np.nanstd(x.values)))

    mean_time, std_time = ms("TimeSec")
    mean_steps, std_steps = ms("Steps")
    mean_herr, std_herr = ms("HorizErr_stable")
    mean_init3d, std_init3d = ms("InitDist3D")
    mean_tpm, std_tpm = ms("TimePerMeter3D")
    mean_spm, std_spm = ms("StepsPerMeter3D")
    mean_smooth, std_smooth = ms("Smoothness")

    # 稳定后 x/y/z
    mean_fx, std_fx = ms("FinalX_stable")
    mean_fy, std_fy = ms("FinalY_stable")
    mean_fz, std_fz = ms("FinalZ_stable")

    summary = [
        ("Episodes (all)", n_all),
        ("Episodes usable (SUCCESS/FAILED)", n_usable),
        ("Success count", n_success),
        ("Success Rate over usable (%)", sr_over_usable),
        ("Success Rate over all (%)", sr_over_all),

        ("Mean Time (s)", mean_time),
        ("Std Time (s)", std_time),
        ("Mean Steps", mean_steps),
        ("Std Steps", std_steps),

        ("Mean InitDist3D (m)", mean_init3d),
        ("Std InitDist3D (m)", std_init3d),

        ("Mean Stable FinalX", mean_fx),
        ("Std Stable FinalX", std_fx),
        ("Mean Stable FinalY", mean_fy),
        ("Std Stable FinalY", std_fy),
        ("Mean Stable FinalZ", mean_fz),
        ("Std Stable FinalZ", std_fz),

        ("Mean Stable HorizErr (m)", mean_herr),
        ("Std Stable HorizErr (m)", std_herr),

        ("Mean TimePerMeter3D (s/m)", mean_tpm),
        ("Std TimePerMeter3D (s/m)", std_tpm),
        ("Mean StepsPerMeter3D (steps/m)", mean_spm),
        ("Std StepsPerMeter3D (steps/m)", std_spm),

        ("Mean Smoothness", mean_smooth),
        ("Std Smoothness", std_smooth),
    ]
    return pd.DataFrame(summary, columns=["Metric", "Value"])


def main():
    # ---- CLI 兼容（但 IDE 默认不走）----
    parser = argparse.ArgumentParser("Analyze eval results (jsonl/csv) -> summary/episode csv")
    parser.add_argument("--data_dir", type=str, required=True)
    parser.add_argument("--run_name", type=str, default="")
    parser.add_argument("--also_analyze_traj", action="store_true")
    cli_args = None
    if IDE_USE_CLI:
        cli_args = parser.parse_args()
        data_dir = cli_args.data_dir
        run_name = cli_args.run_name
        analyze_traj = bool(cli_args.also_analyze_traj)
    else:
        data_dir = IDE_DATA_DIR
        run_name = IDE_RUN_NAME
        analyze_traj = True  # 你也可以改成 False

    os.makedirs(data_dir, exist_ok=True)

    ep_jsonl = os.path.join(data_dir, _tagged("episode_metrics.jsonl", run_name))
    traj_csv = os.path.join(data_dir, _tagged("detailed_trajectories.csv", run_name))

    out_ep_csv = os.path.join(data_dir, _tagged("episode_metrics.csv", run_name))
    out_summary_csv = os.path.join(data_dir, _tagged("summary_metrics.csv", run_name))
    out_traj_summary_csv = os.path.join(data_dir, _tagged("traj_summary.csv", run_name))

    print(f"[Input] episode jsonl: {ep_jsonl}")
    print(f"[Input] traj csv     : {traj_csv} (optional)")
    print(f"[Output] episode csv : {out_ep_csv}")
    print(f"[Output] summary csv : {out_summary_csv}")

    # ---- 读取 episode jsonl ----
    rows = _read_jsonl(ep_jsonl)
    if len(rows) == 0:
        print("[Error] 没读到任何 episode 记录。请确认评估脚本已写入该 jsonl。")
        return

    df = pd.DataFrame(rows)

    # 基本清洗：确保关键字段为数值
    num_cols = [
        "Episode", "Steps", "TimeSec",
        "InitX", "InitY", "InitZ", "InitDist3D",
        "FinalX_stable", "FinalY_stable", "FinalZ_stable",
        "HorizErr_stable", "FinalHeightAbs",
        "Smoothness",
        "TimePerMeter3D", "StepsPerMeter3D", "ErrRatioStable3D",
    ]
    for c in num_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    # Episode 去重：如果你续跑导致重复写入（理论不会），保留最后一条
    if "Episode" in df.columns:
        df = df.sort_values(by=["Episode"]).drop_duplicates(subset=["Episode"], keep="last")

    # 保存 episode_metrics.csv
    df.to_csv(out_ep_csv, index=False)

    # 汇总 summary
    summary_df = _compute_summary(df)
    summary_df.to_csv(out_summary_csv, index=False)

    # 可选：trajectory 汇总
    if analyze_traj and os.path.exists(traj_csv) and os.path.getsize(traj_csv) > 0:
        try:
            tdf = pd.read_csv(traj_csv)
            # 轨迹维度：按 episode 统计最大步、总时长、动作能量等（简单示例）
            for c in ["episode", "step", "time_sec", "action_x", "action_y", "action_z"]:
                if c not in tdf.columns:
                    raise ValueError(f"traj csv missing column: {c}")

            tdf["action_norm2"] = (tdf["action_x"]**2 + tdf["action_y"]**2 + tdf["action_z"]**2)
            g = tdf.groupby("episode", as_index=False).agg({
                "step": "max",
                "time_sec": "max",
                "action_norm2": "mean",
            }).rename(columns={
                "step": "MaxStep",
                "time_sec": "MaxTimeSec",
                "action_norm2": "MeanActionNorm2"
            })
            g.to_csv(out_traj_summary_csv, index=False)
            print(f"[Output] traj summary: {out_traj_summary_csv}")
        except Exception as e:
            print(f"[Warn] traj 分析失败（可忽略）：{e}")

    print("[OK] 分析完成。")


if __name__ == "__main__":
    main()

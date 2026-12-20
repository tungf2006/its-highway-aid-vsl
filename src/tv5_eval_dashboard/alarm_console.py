"""TMC Alarm Console event log and parallel 2-model timeline builders (2E)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from src.common.config import STATION_IDS

ALARM_LOG_COLUMNS: list[str] = [
    "timestamp",
    "time_str",
    "severity",
    "event_type",
    "location",
    "message",
]


def _fmt_time(ts: int) -> str:
    return f"{ts // 60:02d}:{ts % 60:02d}"


def build_alarm_event_log(
    scn_sensor: pd.DataFrame,
    scn_gt: pd.DataFrame,
    scn_pred: pd.DataFrame,
    gantry_timeline: dict[int, dict[str, float]],
    *,
    model_label: str = "California #8",
    emg_threshold_vph: float = 60.0,
) -> pd.DataFrame:
    """Build chronological TMC console log of alarms, VSL drops, shoulder violations, and waves."""
    if scn_sensor.empty:
        return pd.DataFrame(columns=ALARM_LOG_COLUMNS)

    timestamps = sorted(int(t) for t in scn_sensor["timestamp"].unique().tolist())

    sensor_by_ts: dict[int, dict[str, dict[str, float]]] = {}
    for ts, grp in scn_sensor.groupby("timestamp", sort=True):
        sensor_by_ts[int(ts)] = {
            str(r["station_id"]): {
                "speed_kmh": float(r["speed_kmh"]),
                "occupancy_pct": float(r["occupancy_pct"]),
                "emergency_lane_flow_vph": float(r["emergency_lane_flow_vph"]),
            }
            for _, r in grp.iterrows()
        }

    pred_by_ts: dict[int, dict[str, dict[str, Any]]] = {}
    if not scn_pred.empty:
        for ts, grp in scn_pred.groupby("timestamp", sort=True):
            pred_by_ts[int(ts)] = {
                str(r["pair_id"]): {
                    "pred_incident": int(r["pred_incident"]),
                    "score": float(r["score"]),
                    "upstream_station": str(r.get("upstream_station", "")),
                }
                for _, r in grp.iterrows()
            }

    gt_by_ts: dict[int, dict[str, dict[str, Any]]] = {}
    if not scn_gt.empty:
        for ts, grp in scn_gt.groupby("timestamp", sort=True):
            gt_by_ts[int(ts)] = {
                str(r["pair_id"]): {
                    "is_incident": int(r["is_incident"]),
                    "is_compression_wave": int(r["is_compression_wave"]),
                    "upstream_station": str(r["upstream_station"]),
                }
                for _, r in grp.iterrows()
            }

    events: list[dict[str, Any]] = []
    prev_alarms: set[str] = set()
    prev_vsl: dict[str, float] = {sid: 100.0 for sid in STATION_IDS}
    prev_emg_alert: set[str] = set()
    prev_wave_pairs: set[str] = set()

    for ts in timestamps:
        t_str = _fmt_time(ts)
        snap = sensor_by_ts.get(ts, {})
        preds = pred_by_ts.get(ts, {})
        gts = gt_by_ts.get(ts, {})
        cur_vsl = gantry_timeline.get(ts, {sid: 100.0 for sid in STATION_IDS})

        cur_alarms = {pid for pid, val in preds.items() if val["pred_incident"] == 1}

        # 1. Newly confirmed alarms
        for pid in sorted(cur_alarms - prev_alarms):
            gt_info = gts.get(pid, {})
            up_station = gt_info.get("upstream_station", "")
            emg_flow = float(snap.get(up_station, {}).get("emergency_lane_flow_vph", 0.0))
            vsl_txt = ""
            if up_station and cur_vsl.get(up_station, 100.0) < 100.0:
                vsl_txt = f" | VSL {up_station} → {int(round(cur_vsl[up_station]))} km/h"
            emg_txt = ""
            if emg_flow >= emg_threshold_vph:
                emg_txt = f" | Vi phạm làn khẩn cấp ({emg_flow:.0f} xe/h)"
            score = preds[pid]["score"]
            if gt_info.get("is_compression_wave", 0) == 1 and gt_info.get("is_incident", 0) == 0:
                events.append(
                    {
                        "timestamp": ts,
                        "time_str": t_str,
                        "severity": "WARNING",
                        "event_type": "WAVE_FALSE_ALARM",
                        "location": pid,
                        "message": (
                            f"[{model_label}] Báo giả do sóng nén xe tải chậm (score={score:.2f})"
                            f"{vsl_txt}{emg_txt}"
                        ),
                    }
                )
            else:
                events.append(
                    {
                        "timestamp": ts,
                        "time_str": t_str,
                        "severity": "CRITICAL",
                        "event_type": "ALARM_CONFIRMED",
                        "location": pid,
                        "message": (
                            f"[{model_label}] Xác nhận sự cố giao thông (score={score:.2f}){vsl_txt}{emg_txt}"
                        ),
                    }
                )

        # 2. Resolved alarms
        for pid in sorted(prev_alarms - cur_alarms):
            events.append(
                {
                    "timestamp": ts,
                    "time_str": t_str,
                    "severity": "RESOLVED",
                    "event_type": "ALARM_CLEARED",
                    "location": pid,
                    "message": f"[{model_label}] Cảnh báo kết thúc — đoạn đường ổn định lại",
                }
            )

        # 3. Compression waves cleanly suppressed on wave onset
        cur_wave_pairs = {
            pid
            for pid, g in gts.items()
            if g.get("is_compression_wave", 0) == 1 and g.get("is_incident", 0) == 0
        }
        for pid in sorted(cur_wave_pairs - prev_wave_pairs):
            if pid not in cur_alarms:
                events.append(
                    {
                        "timestamp": ts,
                        "time_str": t_str,
                        "severity": "INFO",
                        "event_type": "WAVE_SUPPRESSED",
                        "location": pid,
                        "message": f"[{model_label}] Phát hiện sóng nén GT — đã khử báo giả thành công",
                    }
                )

        # 4. VSL speed drops and full restoration
        dropped: list[str] = []
        for sid in STATION_IDS:
            old_lim = float(prev_vsl.get(sid, 100.0))
            new_lim = float(cur_vsl.get(sid, 100.0))
            if new_lim < old_lim:
                dropped.append(f"{sid}→{int(round(new_lim))}")
        if dropped:
            events.append(
                {
                    "timestamp": ts,
                    "time_str": t_str,
                    "severity": "WARNING",
                    "event_type": "VSL_DROP",
                    "location": ", ".join(s.split("→")[0] for s in dropped),
                    "message": f"Kích hoạt hạ tốc độ VSL: {', '.join(dropped)} km/h",
                }
            )
        elif any(v < 100.0 for v in prev_vsl.values()) and all(v >= 100.0 for v in cur_vsl.values()):
            events.append(
                {
                    "timestamp": ts,
                    "time_str": t_str,
                    "severity": "INFO",
                    "event_type": "VSL_RESTORED",
                    "location": "S00–S10",
                    "message": "Khôi phục toàn bộ 11 biển báo VSL về 100 km/h",
                }
            )

        # 5. Emergency lane violations (VN-specific signal)
        cur_emg_alert = {
            sid
            for sid, reading in snap.items()
            if float(reading.get("emergency_lane_flow_vph", 0.0)) >= emg_threshold_vph
        }
        new_emg = sorted(cur_emg_alert - prev_emg_alert)
        if new_emg:
            details = ", ".join(
                f"{sid} ({snap[sid]['emergency_lane_flow_vph']:.0f} xe/h)" for sid in new_emg[:4]
            )
            suffix = "…" if len(new_emg) > 4 else ""
            events.append(
                {
                    "timestamp": ts,
                    "time_str": t_str,
                    "severity": "WARNING",
                    "event_type": "EMERGENCY_LANE_VIOLATION",
                    "location": ", ".join(new_emg[:4]),
                    "message": f"Phát hiện xe lấn làn khẩn cấp: {details}{suffix}",
                }
            )

        prev_alarms = cur_alarms
        prev_vsl = {sid: float(cur_vsl.get(sid, 100.0)) for sid in STATION_IDS}
        prev_emg_alert = cur_emg_alert
        prev_wave_pairs = cur_wave_pairs

    return pd.DataFrame(events, columns=ALARM_LOG_COLUMNS)


def build_parallel_model_comparison_timeline(
    scn_gt: pd.DataFrame,
    pred_a: pd.DataFrame,
    pred_b: pd.DataFrame,
    *,
    label_a: str,
    label_b: str,
) -> pd.DataFrame:
    """Aggregate per-timestamp scores, alarm counts, and agreement status for 2 models."""
    del label_a, label_b
    gt_agg = (
        scn_gt.groupby("timestamp", sort=True)
        .agg(
            gt_incident_active=("is_incident", "max"),
            gt_wave_active=("is_compression_wave", "max"),
        )
        .reset_index()
    )

    def _agg_pred(df: pd.DataFrame, prefix: str) -> pd.DataFrame:
        rows: list[dict[str, Any]] = []
        for ts, grp in df.groupby("timestamp", sort=True):
            alarm_pairs = sorted(grp.loc[grp["pred_incident"] == 1, "pair_id"].astype(str).tolist())
            rows.append(
                {
                    "timestamp": int(ts),
                    f"score_{prefix}_max": float(grp["score"].max()),
                    f"alarms_{prefix}_count": len(alarm_pairs),
                    f"pairs_{prefix}": ", ".join(alarm_pairs) if alarm_pairs else "—",
                }
            )
        return pd.DataFrame(rows)

    agg_a = _agg_pred(pred_a, "a")
    agg_b = _agg_pred(pred_b, "b")

    merged = gt_agg.merge(agg_a, on="timestamp", how="outer").merge(agg_b, on="timestamp", how="outer")
    merged = merged.sort_values("timestamp").reset_index(drop=True)
    merged["gt_incident_active"] = merged["gt_incident_active"].fillna(0).astype(int)
    merged["gt_wave_active"] = merged["gt_wave_active"].fillna(0).astype(int)
    merged["score_a_max"] = merged["score_a_max"].fillna(0.0).astype(float)
    merged["score_b_max"] = merged["score_b_max"].fillna(0.0).astype(float)
    merged["alarms_a_count"] = merged["alarms_a_count"].fillna(0).astype(int)
    merged["alarms_b_count"] = merged["alarms_b_count"].fillna(0).astype(int)
    merged["pairs_a"] = merged["pairs_a"].fillna("—").astype(str)
    merged["pairs_b"] = merged["pairs_b"].fillna("—").astype(str)

    def _agreement(row: pd.Series) -> str:
        a_on = int(row["alarms_a_count"]) > 0
        b_on = int(row["alarms_b_count"]) > 0
        if a_on and b_on:
            return "BOTH_ALARM"
        if a_on:
            return "A_ONLY"
        if b_on:
            return "B_ONLY"
        return "BOTH_CLEAR"

    merged["agreement"] = merged.apply(_agreement, axis=1)
    return merged

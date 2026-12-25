"""Batch SUMO scenario runner generating 14+ E1 XML & incident metadata pairs for TV 2."""

from __future__ import annotations

import argparse
import json
import shutil
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.common.config import RAW_DATA_DIR, load_config
from src.tv1_simulation.incident_generator import IncidentEvent, run_sumo_incident_scenario
from src.tv1_simulation.network_builder import build_sumo_xml_files, compile_sumo_network

DEFAULT_BATCH_DIR: Path = RAW_DATA_DIR / "sumo_scenarios"
DEFAULT_INCIDENT_POSITIONS_M: tuple[float, ...] = (2250.0, 2750.0, 3250.0)
_INCIDENT_TEMPLATES: tuple[tuple[str, str, tuple[int, ...]], ...] = (
    ("brk1", "breakdown_1lane", (1,)),
    ("acc2", "accident_2lanes", (1, 2)),
)


@dataclass(frozen=True)
class ScenarioSpec:
    """Definition of one SUMO simulation scenario in the TV 1 batch matrix."""

    scenario_id: str
    behavior: str
    demand_level: str
    event: IncidentEvent | None = None


def build_default_scenario_matrix(
    behaviors: Sequence[str] = ("vn_standard", "vn_bad"),
    demand_levels: Sequence[str] = ("low", "medium", "high"),
    start_t: int = 900,
    end_t: int = 1800,
) -> list[ScenarioSpec]:
    """Build the standard 15-scenario matrix: 12 incident runs + 3 baseline no-incident runs."""
    specs: list[ScenarioSpec] = []
    inc_counter = 1
    for behavior in behaviors:
        for demand_idx, demand_level in enumerate(demand_levels):
            pos_m = DEFAULT_INCIDENT_POSITIONS_M[demand_idx % len(DEFAULT_INCIDENT_POSITIONS_M)]
            for short_code, incident_type, blocked_lanes in _INCIDENT_TEMPLATES:
                scenario_id = f"{behavior}_{demand_level}_{short_code}"
                event = IncidentEvent(
                    scenario_id=scenario_id,
                    incident_id=f"INC_{inc_counter:03d}",
                    incident_type=incident_type,
                    position_m=pos_m,
                    blocked_lanes=blocked_lanes,
                    start_t=start_t,
                    end_t=end_t,
                )
                specs.append(
                    ScenarioSpec(
                        scenario_id=scenario_id,
                        behavior=behavior,
                        demand_level=demand_level,
                        event=event,
                    )
                )
                inc_counter += 1

    baseline_configs: tuple[tuple[str, str], ...] = (
        ("vn_standard", "medium"),
        ("vn_bad", "medium"),
        ("vn_bad", "high"),
    )
    for behavior, demand_level in baseline_configs:
        specs.append(
            ScenarioSpec(
                scenario_id=f"{behavior}_{demand_level}_none",
                behavior=behavior,
                demand_level=demand_level,
                event=None,
            )
        )
    return specs


def run_batch_scenarios(
    output_root: Path | str = DEFAULT_BATCH_DIR,
    scenarios: Sequence[ScenarioSpec] | None = None,
    use_gui: bool = False,
    compile_network: bool = True,
    netconvert_binary: str = "netconvert",
    traci_module: Any | None = None,
    handoff_dir: Path | str | None = None,
    random_seed: int | None = None,
) -> list[dict[str, Any]]:
    """Generate SUMO XMLs, compile networks, run TraCI scenarios, and collect handoff outputs."""
    root = Path(output_root)
    root.mkdir(parents=True, exist_ok=True)
    resolved_handoff = Path(handoff_dir) if handoff_dir is not None else root / "handoff"
    resolved_handoff.mkdir(parents=True, exist_ok=True)

    resolved_seed = (
        int(load_config()["simulation"]["random_seed"]) if random_seed is None else int(random_seed)
    )

    scenario_list = list(scenarios) if scenarios is not None else build_default_scenario_matrix()
    if not scenario_list:
        raise ValueError("scenarios must contain at least one ScenarioSpec.")

    summary: list[dict[str, Any]] = []
    for spec in scenario_list:
        scenario_dir = root / spec.scenario_id
        paths = build_sumo_xml_files(
            output_dir=scenario_dir,
            behavior=spec.behavior,
            demand_level=spec.demand_level,
            random_seed=resolved_seed,
        )
        net_path = scenario_dir / "highway.net.xml"
        if compile_network:
            net_path = compile_sumo_network(
                nodes_path=paths["nodes"],
                edges_path=paths["edges"],
                output_net_path=net_path,
                netconvert_binary=netconvert_binary,
            )

        prefix = f"{spec.scenario_id}_"
        meta_path = scenario_dir / f"{spec.scenario_id}_incident_metadata.json"
        run_sumo_incident_scenario(
            sumocfg_path=paths["sumocfg"],
            event=spec.event,
            use_gui=use_gui,
            metadata_out=meta_path,
            traci_module=traci_module,
            scenario_id=spec.scenario_id,
            output_prefix=prefix,
            behavior=spec.behavior,
            demand_level=spec.demand_level,
            random_seed=resolved_seed,
        )

        e1_xml_path = scenario_dir / f"{prefix}e1_output.xml"
        if not e1_xml_path.is_file():
            raise FileNotFoundError(
                f"Expected SUMO E1 XML output was not generated for '{spec.scenario_id}': {e1_xml_path}"
            )
        handoff_meta = resolved_handoff / meta_path.name
        handoff_xml = resolved_handoff / e1_xml_path.name
        shutil.copy2(meta_path, handoff_meta)
        shutil.copy2(e1_xml_path, handoff_xml)

        summary.append(
            {
                "scenario_id": spec.scenario_id,
                "behavior": spec.behavior,
                "demand_level": spec.demand_level,
                "random_seed": resolved_seed,
                "incident_type": spec.event.incident_type if spec.event is not None else "none",
                "net_path": str(net_path) if compile_network else None,
                "e1_xml_path": str(e1_xml_path),
                "metadata_path": str(meta_path),
                "handoff_e1_xml_path": str(handoff_xml),
                "handoff_metadata_path": str(handoff_meta),
            }
        )

    manifest_path = root / "batch_manifest.json"
    manifest_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for executing the TV 1 SUMO scenario batch."""
    parser = argparse.ArgumentParser(description="Run TV 1 SUMO highway batch scenarios.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_BATCH_DIR,
        help="Root directory for generated SUMO scenario folders and handoff files.",
    )
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Launch sumo-gui instead of headless sumo.",
    )
    parser.add_argument(
        "--no-compile",
        action="store_true",
        help="Skip netconvert compilation step.",
    )
    parser.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="Optional list of scenario_id values to run instead of the full matrix.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Optional random seed overriding configs/highway_config.yaml.",
    )
    args = parser.parse_args(argv)

    matrix = build_default_scenario_matrix()
    if args.only:
        wanted = set(args.only)
        matrix = [spec for spec in matrix if spec.scenario_id in wanted]
        if not matrix:
            raise ValueError(f"No matching scenarios found for --only={sorted(wanted)}.")

    records = run_batch_scenarios(
        output_root=args.output_dir,
        scenarios=matrix,
        use_gui=args.gui,
        compile_network=not args.no_compile,
        random_seed=args.seed,
    )
    print(f"Completed {len(records)} SUMO scenario(s) in {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

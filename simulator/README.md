# Intervention simulator and planner

This folder holds the parts of the wider peat-restoration project that the planner tests in `src/` call. The layout mirrors the project's own folder, so it can be passed directly as the project root.

- Python modules for the world-model adapters, the intervention simulator, the exhaustive 343-sequence planner and the shared run context.
- `peat_sim_action_contract_v1.json`, the intervention priors (supplement Table S2), and the bare-peat profile file.
- `outputs/`, the frozen cohort, history and uncertainty files that fix the cells, decision months and reference paths.
- `data/processed/world-models/.../staging_temporal/`, the 21 fitted SVGP checkpoints (six targets, three seeds) used by the GP world model and the outer simulator.

The monthly panel and transition tables are distributed as the release asset `peat_panel_data_v1.zip`. Unzip it inside this folder so that the files land in `data/processed/final-data-spine/`.

```bash
cd simulator && unzip ../peat_panel_data_v1.zip && cd ..
export PROJECT_ROOT="$PWD/simulator"
python -I src/hre_planner_sens.py --project-root "$PROJECT_ROOT" --bundle results/hre_bundle.pt --out /tmp/check \
    --particles 64 --max-decisions 1 --cells E400000_N435000
```

The planner tests do not need the panel; the forecasting experiments and the SVGP scripts do. Module and folder names keep the project's internal naming so that every saved path still resolves.

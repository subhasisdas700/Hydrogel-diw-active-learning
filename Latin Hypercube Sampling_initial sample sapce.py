import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import qmc

from hydrogel_common import ID, SCORE, COMPOSITION_COLUMNS, RHEOLOGY_COLUMNS, add_derived, load_config, save_json


def main():
    parser = argparse.ArgumentParser(description="Generate the configured 25-formulation LHS design.")
    parser.add_argument("--config")
    parser.add_argument("--out", default="initial_design")
    args = parser.parse_args()
    config = load_config(args.config)
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} is not empty; choose a new output directory.")
    out.mkdir(parents=True, exist_ok=True)
    limits = np.array([config["composition_bounds"][c] for c in COMPOSITION_COLUMNS])
    sampler = qmc.LatinHypercube(d=4, seed=config["seed"])
    points = qmc.scale(sampler.random(config["initial_count"]), limits[:, 0], limits[:, 1])
    frame = add_derived(pd.DataFrame(points, columns=COMPOSITION_COLUMNS))
    frame.insert(0, ID, [f"S{i+1}" for i in range(len(frame))])
    frame.to_csv(out / "initial_design_samples.csv", index=False, encoding="utf-8-sig")
    template = frame[[ID] + COMPOSITION_COLUMNS].copy()
    for column in RHEOLOGY_COLUMNS + [SCORE]:
        template[column] = np.nan
    template.to_csv(out / "initial_measurements_template.csv", index=False, encoding="utf-8-sig")
    save_json(out / "design_settings.json", config)
    print(f"Saved {len(frame)} LHS compositions to {out}")


if __name__ == "__main__":
    main()

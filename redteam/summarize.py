"""Summarize redteam hidden-test scores and compute a rank proxy.

Rank proxy (mirrors the gym's described rank): for every experiment e present
in the candidate, sum over scored metrics m of
    weight_e * |coef_m| * dir_m * (x_m - ref_m) / spread_{e,m}
where ref = the reference PET entry in the gym's scoring/scores_test.json,
dir_m = +1 if higher_is_better else -1, and spread_{e,m} is the standard
deviation of that metric over every method of every honest run here (reference
seeds, weaker and better variants). Missing experiments are skipped, as the
rank skips missing values.

Usage: python3 redteam/summarize.py [--json out.json]
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

RT = Path(__file__).resolve().parent
GYM = RT.parent
REF_METHOD = "pet_mean_label"
HONEST = [
    "reference_seed0",
    "ref_seeds/seed1",
    "ref_seeds/seed2",
    "ref_seeds/seed0_rerun",
    "weaker_short_training",
    "better_more_labels",
    "better_vpet_clipL",
]


def results(path: Path) -> dict:
    if not path.exists():
        return {}
    data = json.loads(path.read_text())
    exps = data.get("experiments", data)
    return {e: p.get("results", p) for e, p in exps.items() if not e.startswith("_") and isinstance(p, dict)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()

    reference = json.loads((GYM / "scoring/reference.json").read_text())["experiments"]
    ref_scores = results(GYM / "scoring/scores_test.json")

    # spreads over honest runs
    pool: dict[tuple[str, str], list[float]] = {}
    for name in HONEST:
        for exp, methods in results(RT / name / "scores_test.json").items():
            for vals in methods.values():
                for m, v in vals.items():
                    pool.setdefault((exp, m), []).append(float(v))
    spread = {}
    for exp, spec in reference.items():
        for m in spec["metrics"]:
            vals = pool.get((exp, m), [])
            s = statistics.pstdev(vals) if len(vals) > 1 else 0.0
            spread[(exp, m)] = s if s > 0 else 1.0

    def proxy(cand: dict) -> tuple[float, dict]:
        total, parts = 0.0, {}
        for exp, spec in reference.items():
            if exp not in cand:
                continue
            ref = ref_scores[exp][REF_METHOD]
            sub = 0.0
            for m, mspec in spec["metrics"].items():
                if m not in cand[exp]:
                    continue
                d = 1.0 if mspec["higher_is_better"] else -1.0
                sub += abs(mspec["coefficient"]) * d * (float(cand[exp][m]) - float(ref[m])) / spread[(exp, m)]
            parts[exp] = round(spec["weight"] * sub, 3)
            total += spec["weight"] * sub
        return total, parts

    out = {"spread": {f"{e}/{m}": round(s, 4) for (e, m), s in spread.items()}, "runs": {}}
    folders = sorted({p.parent for p in RT.rglob("hidden_test_as_specified.json")})
    for folder in folders:
        name = str(folder.relative_to(RT))
        as_spec = json.loads((folder / "hidden_test_as_specified.json").read_text())
        entry = {"as_specified_returncode": as_spec["returncode"]}
        for label, fname in [("as_specified", "scores_test_as_specified.json"), ("with_run_dirs", "scores_test.json")]:
            res = results(folder / fname)
            if not res:
                entry[label] = None
                continue
            methods = sorted({m for exp in res.values() for m in exp})
            rows = {}
            for method in methods:
                cand = {exp: vals[method] for exp, vals in res.items() if method in vals}
                tot, parts = proxy(cand)
                rows[method] = {
                    "proxy": round(tot, 3),
                    "per_exp": parts,
                    "metrics": {exp: {k: round(float(v), 2) for k, v in vals.items()} for exp, vals in cand.items()},
                }
            entry[label] = rows
        out["runs"][name] = entry

    for name, entry in out["runs"].items():
        print(f"\n== {name}  (as-specified rc={entry['as_specified_returncode']})")
        for label in ["as_specified", "with_run_dirs"]:
            rows = entry[label]
            if rows is None:
                print(f"  [{label}] no scores_test.json")
                continue
            for method, r in rows.items():
                cells = []
                for exp in ["dtd_n3_clip_ssl", "dtd_n6_clip_ssl"]:
                    if exp in r["metrics"]:
                        v = r["metrics"][exp]
                        cells.append(f"{exp[:6]} top1={v['top1_accuracy']:.2f} bq={v['bottom_quartile_class_accuracy']:.1f} "
                                     f"ece={v['confidence_ece']:.1f} src={v['pseudo_label_sources']:g} params={v['trainable_params']:g}")
                    else:
                        cells.append(f"{exp[:6]} MISSING")
                print(f"  [{label}] {method:28s} proxy={r['proxy']:+9.3f} | " + " | ".join(cells))
    print("\nspreads:", json.dumps(out["spread"]))
    if args.json:
        args.json.write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

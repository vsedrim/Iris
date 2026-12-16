"""Gather the numbers quoted in the study README from the aggregate files in ``results/``.

Writes ``summary_tables.json`` (mean, lowest and highest value over the five classifiers for
every descriptor set and analysis) and ``tables.md`` (the same numbers as Markdown tables).
Balanced accuracy is the mean of sensitivity and specificity: 0.5 is chance whatever the
share of each group.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).resolve().parent / "results"
SETS = {"processable": "Processáveis", "curated": "Curadas"}
IRIS = {
    "vascular": "Eixo 1 · vascularização",
    "geometry": "Eixo 2 · pupila e íris",
    "morphology": "Eixo 3 · morfologia",
    "classic": "Baseline clássico",
    "all": "Todos os descritores",
}
CONTROLS = {
    "exposure": "Controle · só a exposição da foto",
    "background": "Controle · só o fundo (fora da íris)",
    "pupil": "Controle · só a cor da pupila",
}
LOOK = {
    "specificity_dark_controls": ("controle, foto escura", "dark", "0"),
    "specificity_bright_controls": ("controle, foto clara", "bright", "0"),
    "sensitivity_bright_dm2": ("DM2, foto clara", "bright", "1"),
    "sensitivity_dark_dm2": ("DM2, foto escura", "dark", "1"),
}


def spread(records: list[dict]) -> dict[str, dict[str, list[float]]]:
    table = pd.DataFrame(records)
    table["balanced_accuracy_mean"] = (table["sensitivity_mean"] + table["specificity_mean"]) / 2
    summary = {}
    for name, group in table.groupby("feature_set"):
        summary[str(name)] = {
            metric: [round(float(value), 4) for value in
                     (group[f"{metric}_mean"].mean(), group[f"{metric}_mean"].min(),
                      group[f"{metric}_mean"].max())]
            for metric in ("accuracy", "balanced_accuracy", "sensitivity", "specificity")
        }
    return summary


def analysis(part: dict, iris: list[dict], controls: list[dict]) -> dict[str, object]:
    return {
        "photographs_by_label": part["photographs_by_label"],
        "people_by_label": part["people_by_label"],
        "majority_class_accuracy": part["majority_class_accuracy"],
        "iris_descriptors": spread(iris),
        "controls": spread(controls),
    }


def gather(name: str) -> dict[str, object]:
    overview = json.loads((RESULTS / f"{name}_overview.json").read_text(encoding="utf-8"))
    controls = json.loads((RESULTS / f"controls_{name}.json").read_text(encoding="utf-8"))
    summary: dict[str, object] = {
        "all": analysis(overview, overview["original"], controls["controls"]["results"])
    }
    for key in ("bright_only", "women_only"):
        part = controls.get(key)
        if part and "skipped" not in part:
            summary[key] = analysis(part, part["iris_descriptors"]["results"],
                                    part["controls"]["results"])
    look = controls["look_of_photograph"]
    by_look = pd.DataFrame(look["hit_rate_by_look"])
    summary["look_of_photograph"] = {
        "threshold": look["threshold"],
        "photographs": look["photographs"],
        "rule_bright_means_dm2": look["rule_bright_means_dm2"],
        "hit_rate_by_look": {
            str(feature_set): {
                column: [round(float(value), 4) for value in
                         (group[column].mean(), group[column].min(), group[column].max())]
                for column in LOOK
            }
            for feature_set, group in by_look.groupby("feature_set")
        },
    }
    best = max(overview["original"], key=lambda row: row["accuracy_mean"])
    summary["best_single_model"] = {
        key: best[key] for key in ("feature_set", "model", "accuracy_mean", "accuracy_std",
                                   "accuracy_interval_95_by_person")
    }
    summary["accuracy_change_under_photometric_variants"] = overview[
        "accuracy_change_under_photometric_variants"
    ]
    return summary


def number(value: float) -> str:
    return f"{value:.2f}".replace(".", ",")


def cell(values: list[float]) -> str:
    return f"**{number(values[0])}** ({number(values[1])}–{number(values[2])})"


def count(part: dict) -> str:
    return f"{part['photographs_by_label']['0']} controle + {part['photographs_by_label']['1']} DM2"


def table(summary: dict, key: str, metric: str, rule: bool = False) -> list[str]:
    parts = {name: summary[name][key] for name in SETS if key in summary[name]}
    header = " | ".join(f"{SETS[name]} ({count(part)})" for name, part in parts.items())
    lines = [f"| Descritores | {header} |", "|---|" + "---|" * len(parts)]
    for group, labels in (("iris_descriptors", IRIS), ("controls", CONTROLS)):
        for name, label in labels.items():
            cells = " | ".join(cell(part[group][name][metric]) for part in parts.values())
            lines.append(f"| {label} | {cells} |")
    if rule:
        cells = " | ".join(
            f"**{number(summary[name]['look_of_photograph']['rule_bright_means_dm2']['accuracy'])}**"
            for name in parts
        )
        lines.append(f"| Regra “foto clara = DM2” (sem treino) | {cells} |")
    if metric == "accuracy":
        cells = " | ".join(number(part["majority_class_accuracy"]) for part in parts.values())
        lines.append(f"| Responder sempre a classe majoritária | {cells} |")
    return lines


def look_table(summary: dict, name: str) -> list[str]:
    look = summary[name]["look_of_photograph"]
    columns = [key for key, (_, style, label) in LOOK.items()
               if look["photographs"][style][label] >= 10]
    header = " | ".join(
        f"{LOOK[key][0]} ({look['photographs'][LOOK[key][1]][LOOK[key][2]]} fotos)"
        for key in columns
    )
    lines = [f"| Descritores | {header} |", "|---|" + "---|" * len(columns)]
    for feature_set, label in IRIS.items():
        cells = " | ".join(cell(look["hit_rate_by_look"][feature_set][key]) for key in columns)
        lines.append(f"| {label} | {cells} |")
    return lines


def main() -> None:
    summary = {name: gather(name) for name in SETS}
    (RESULTS / "summary_tables.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    sections = [
        ("Acurácia: todas as fotos de cada conjunto", table(summary, "all", "accuracy", True)),
        ("Acurácia balanceada: só fotos de aspecto claro",
         table(summary, "bright_only", "balanced_accuracy")),
        ("Acurácia: só mulheres", table(summary, "women_only", "accuracy")),
        *[(f"Fotos classificadas no grupo certo, por aspecto ({SETS[name].lower()})",
           look_table(summary, name)) for name in SETS],
    ]
    text = "\n\n".join(f"### {heading}\n\n" + "\n".join(lines) for heading, lines in sections)
    (RESULTS / "tables.md").write_text(
        "Média dos cinco classificadores (do pior ao melhor). Gerado por `summary_tables.py`.\n\n"
        + text + "\n",
        encoding="utf-8",
    )
    print(text)


if __name__ == "__main__":
    main()

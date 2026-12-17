"""Draw the figures of the study from the aggregate files in ``results/``.

No photograph of a person is used: the only image of an eye is synthetic.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402
from matplotlib.ticker import MaxNLocator  # noqa: E402

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"

INK = "#16324F"
SLATE = "#4A6076"
TEAL = "#0E7C86"
CORAL = "#E4572E"
AMBER = "#F2A541"
MIST = "#C9D3DF"
PAPER = "#F5F7FA"
CONTROL = "#3B6FB6"
DM2 = "#C8553D"

FEATURE_SETS = {
    "vascular": "Eixo 1 · vascularização",
    "geometry": "Eixo 2 · pupila e íris",
    "morphology": "Eixo 3 · morfologia",
    "classic": "Baseline clássico",
    "all": "Todos os descritores",
}
CONTROL_SETS = {
    "exposure": "Só a exposição da foto",
    "background": "Só o fundo (fora da íris)",
    "pupil": "Só a cor da pupila",
}
MODELS = {
    "logistic_regression": "Reg. logística",
    "svm": "SVM",
    "random_forest": "Random Forest",
    "mlp": "MLP",
    "adaboost": "AdaBoost",
}
REASONS = {
    "weak_edges": "Borda da pupila ou da íris\ncom pouco contraste",
    "glare_over_iris": "Clarão sobre a íris",
    "iris_cut_by_frame": "Íris cortada pelo quadro",
    "pupil_edge_hidden": "Borda da pupila escondida",
    "limbus_edge_hidden": "Borda da íris escondida",
    "duplicate_image": "Arquivo repetido",
    "reflection_over_iris": "Reflexo sobre a íris",
    "not_located": "Olho não localizado",
}
SETS = {"processable": "fotos processáveis", "curated": "fotos curadas"}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11,
        "text.color": INK,
        "axes.labelcolor": INK,
        "axes.edgecolor": MIST,
        "xtick.color": INK,
        "ytick.color": INK,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.facecolor": "white",
        "savefig.facecolor": "white",
        "savefig.dpi": 200,
        "savefig.bbox": "tight",
    }
)


def load(name: str):
    path = RESULTS / name
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def title(figure, text: str, subtitle: str = "") -> None:
    figure.suptitle(text, x=0.01, y=1.0, ha="left", va="bottom", fontsize=16, fontweight="bold")
    if subtitle:
        figure.text(0.01, 0.985, subtitle, ha="left", va="top", fontsize=11, color=SLATE)


def percent(value: float) -> str:
    return f"{100 * value:.0f}%"


def decimal(value: float, digits: int = 2) -> str:
    return f"{value:.{digits}f}".replace(".", ",")


def spread(records: list[dict], sets: dict[str, str], key: str = "accuracy_mean"):
    """Mean, lowest and highest value over the classifiers, for each descriptor set."""
    table = pd.DataFrame(records)
    rows = []
    for name, label in sets.items():
        values = table.loc[table["feature_set"] == name, key].dropna()
        if len(values):
            rows.append((label, float(values.mean()), float(values.min()), float(values.max())))
    return rows


# ------------------------------------------------------------------------------ illustration
def figure_illustration() -> None:
    sys.path.insert(0, str(HERE.parents[1] / "tests"))
    from synthetic import ring_light_photo

    from iris_dm2.segmentation import locate_iris, reflection_mask

    photo = ring_light_photo(sclera_left=(45, 45, 45))
    mask = reflection_mask(photo)
    result = locate_iris(photo)

    masked = photo.copy()
    masked[mask] = (230, 40, 160)
    located = photo.copy()
    contours = ((result.iris_contour, (20, 200, 120)), (result.pupil_contour, (255, 210, 40)))
    for contour, color in contours:
        cv2.polylines(located, [np.rint(contour).astype(np.int32)], True, color, 3, cv2.LINE_AA)

    figure, axes = plt.subplots(1, 3, figsize=(13, 4.1))
    captions = (
        "1 · A foto: reflexo do anel de LED sobre\na pupila e um lado do olho na sombra",
        "2 · Reflexos mascarados:\nnenhuma medida passa por eles",
        "3 · Pupila pelo canal vermelho,\nlimbo pelo lado que aparece",
    )
    for axis, image, caption in zip(axes, (photo, masked, located), captions, strict=True):
        axis.imshow(image)
        axis.set_axis_off()
        axis.set_title(caption, fontsize=11.5, loc="left", pad=8)
    title(figure, "Como o novo segmentador lê uma foto de iridologia",
          "Ilustração sintética. Nenhuma fotografia de participante é versionada.")
    figure.subplots_adjust(top=0.76, left=0.01, right=0.99, wspace=0.04)
    figure.savefig(FIGURES / "fig1_ilustracao_segmentacao.png")
    plt.close(figure)


# ------------------------------------------------------------------------------ segmentation
REVIEW_READER = "reader_z"  # the zoomed blind reading of visual_review.py
REQUIRED_DETECTION = 0.75  # share of planted errors per circle, fixed before that reading


def segmentation_counts(audit: dict, reference_from_this_method: bool) -> dict[str, int]:
    """Accepted photographs that agree with the reference, differ from it or have none.

    The reference circles are those of the new segmenter in the photographs in which the
    blind reading saw no error. For the new segmenter, an accepted photograph without
    reference is therefore one in which the reading saw an error; for any other method it is
    one that cannot be compared.
    """
    accepted = audit["accepted"]["all"]
    agrees = audit["accepted_and_right"]["all"]
    unchecked = 0 if reference_from_this_method else audit["accepted_without_reference"]["all"]
    return {
        "agrees": agrees,
        "differs": accepted - agrees - unchecked,
        "unchecked": unchecked,
        "rejected": audit["photographs"]["all"] - accepted,
    }


def planted_found(review: dict, circle: str) -> tuple[int, int, str]:
    """Planted errors in one circle that the blind reading named, in total and by size."""
    sizes = review["readers"][REVIEW_READER]["planted_errors"]["by_circle_and_size"][circle]
    found = sum(cell["naming_the_changed_circle"] for cell in sizes.values())
    planted = sum(cell["planted"] for cell in sizes.values())
    detail = " · ".join(
        f"erro de {percent(float(size))}: {cell['naming_the_changed_circle']} de {cell['planted']}"
        for size, cell in sizes.items()
    )
    return found, planted, detail


def figure_segmentation() -> None:
    old = load("segmentation_audit_committed.json")
    new = load("segmentation_audit_current.json")
    review = load("visual_check_review.json")
    if not old or not new or not review:
        return
    figure, (axis, side) = plt.subplots(
        1, 2, figsize=(15, 3.9), gridspec_kw={"width_ratios": [2.2, 1], "wspace": 0.38}
    )
    rows = (
        ("Segmentador anterior\n(commit 0efbcc8)", segmentation_counts(old, False),
         "coincidem com\no novo"),
        ("Segmentador novo", segmentation_counts(new, True), "sem erro visto"),
    )
    segments = (
        ("agrees", TEAL, "aprovadas, sem erro visto"),
        ("differs", CORAL, "aprovadas, com erro visto"),
        ("unchecked", "#F0B8A8", "aprovadas, sem círculos lidos para comparar"),
        ("rejected", MIST, "rejeitadas pelo controle de qualidade"),
    )
    for position, (_, counts, what) in enumerate(rows):
        left = 0
        for key, color, name in segments:
            value = counts[key]
            axis.barh(position, value, left=left, color=color, height=0.62,
                      label=name if position == 0 else None)
            if value >= 9:
                axis.text(left + value / 2, position, str(value), ha="center", va="center",
                          color="white" if color in (TEAL, CORAL) else INK, fontweight="bold")
            left += value
        compared = counts["agrees"] + counts["differs"]
        axis.text(left + 4, position, f"{counts['agrees']} de {compared}\n{what}",
                  va="center", fontsize=13, fontweight="bold",
                  color=TEAL if 2 * counts["agrees"] > compared else CORAL)
    axis.set_yticks(range(len(rows)), [label for label, _, _ in rows], fontsize=12)
    axis.invert_yaxis()
    axis.set_xlim(0, 272)
    axis.set_xlabel("fotografias (210 no total)")
    axis.spines["left"].set_visible(False)
    axis.tick_params(axis="y", length=0)
    axis.legend(ncol=2, frameon=False, loc="upper left", bbox_to_anchor=(0, -0.28))

    circles = (("pupil", "Pupila"), ("limbus", "Contorno\nda íris"))
    for position, (circle, _) in enumerate(circles):
        found, planted, detail = planted_found(review, circle)
        enough = found / planted >= REQUIRED_DETECTION
        side.barh(position, 1.0, color=PAPER, height=0.5)
        side.barh(position, found / planted, color=TEAL if enough else CORAL, height=0.5)
        side.text(1.04, position, f"{found} de {planted}", va="center", fontsize=13,
                  fontweight="bold", color=TEAL if enough else CORAL)
        side.text(0.0, position + 0.4, detail, va="center", fontsize=9.5, color=SLATE)
        side.plot([REQUIRED_DETECTION] * 2, [position - 0.31, position + 0.31], color=INK,
                  linestyle="--", linewidth=1.3)
    side.set_xlabel(f"tracejado: mínimo de {percent(REQUIRED_DETECTION)}, fixado antes da leitura",
                    fontsize=9.5)
    side.set_yticks(range(len(circles)), [label for _, label in circles], fontsize=12)
    side.set_ylim(1.62, -0.45)
    side.set_xlim(0, 1.32)
    side.set_xticks([0, 0.5, 1.0], ["0", "50%", "100%"])
    side.spines["left"].set_visible(False)
    side.tick_params(axis="y", length=0)
    side.set_title("Quanto essa leitura enxerga: erros plantados\nde propósito que ela apontou",
                   loc="left", fontsize=11.5, color=INK, pad=10)
    title(figure, "Segmentação antes e depois, pela leitura por IA dos círculos",
          "Leitura às cegas, ampliada, feita por IA e sem revisão de uma pessoa. No segmentador "
          "anterior, “sem erro visto” quer dizer que ele coincide\n(a até 10% do raio da íris) "
          "com os círculos do novo em que a leitura não viu erro; “com erro visto”, que não "
          "coincide. O contorno da íris não ficou validado.")
    figure.subplots_adjust(top=0.74)
    figure.savefig(FIGURES / "fig2_segmentacao_antes_depois.png")
    plt.close(figure)


# ------------------------------------------------------------------------------ curation
def figure_funnel() -> None:
    dataset = load("dataset_summary.json")
    curation = load("curation_summary.json")
    processable = load("processable_overview.json")
    if not dataset or not curation or not processable:
        return
    received = dataset["photographs_by_label"]
    repeated = dataset["repeated_files_by_label"]
    stages = (
        ("Recebidas", received["0"], received["1"]),
        ("Arquivos distintos", received["0"] - repeated["0"], received["1"] - repeated["1"]),
        ("Processáveis\n(controle de qualidade)", processable["photographs_by_label"]["0"],
         processable["photographs_by_label"]["1"]),
        ("Curadas\n(todos os requisitos)", curation["usable_by_label"]["0"],
         curation["usable_by_label"]["1"]),
    )
    total = received["0"] + received["1"]
    figure, axis = plt.subplots(figsize=(11, 4.2))
    for position, (_, control, dm2) in enumerate(stages):
        axis.barh(position, control, color=CONTROL, height=0.6,
                  label="controle" if position == 0 else None)
        axis.barh(position, dm2, left=control, color=DM2, height=0.6,
                  label="DM2 relatado" if position == 0 else None)
        axis.text(control / 2, position, str(control), ha="center", va="center", color="white",
                  fontweight="bold")
        axis.text(control + dm2 / 2, position, str(dm2), ha="center", va="center", color="white",
                  fontweight="bold")
        axis.text(control + dm2 + 3, position,
                  f"{control + dm2}  ({percent((control + dm2) / total)})",
                  va="center", fontsize=12, fontweight="bold")
    axis.set_yticks(range(len(stages)), [stage[0] for stage in stages], fontsize=11.5)
    axis.invert_yaxis()
    axis.set_xlim(0, total * 1.22)
    axis.set_xlabel("fotografias")
    axis.spines["left"].set_visible(False)
    axis.tick_params(axis="y", length=0)
    axis.legend(frameon=False, loc="lower right")
    title(figure, "Das fotos recebidas às fotos que o software consegue usar",
          "Curadoria automática, sem olhar o rótulo; cada exclusão tem motivo registrado.")
    figure.subplots_adjust(top=0.82)
    figure.savefig(FIGURES / "fig3_funil_curadoria.png")
    plt.close(figure)


def figure_reasons() -> None:
    curation = load("curation_summary.json")
    if not curation:
        return
    items = [
        (REASONS.get(key, key), value["by_label"]["0"], value["by_label"]["1"])
        for key, value in curation["unmet_requirements"].items()
        if value["photographs"] > 0
    ]
    items.sort(key=lambda item: item[1] + item[2])
    figure, axis = plt.subplots(figsize=(10.5, 0.75 * len(items) + 1.6))
    positions = np.arange(len(items))
    axis.barh(positions + 0.19, [item[1] for item in items], height=0.36, color=CONTROL,
              label=f"controle ({curation['photographs_by_label']['0']} fotos)")
    axis.barh(positions - 0.19, [item[2] for item in items], height=0.36, color=DM2,
              label=f"DM2 relatado ({curation['photographs_by_label']['1']} fotos)")
    for position, (_, control, dm2) in zip(positions, items, strict=True):
        axis.text(control + 0.6, position + 0.19, str(control), va="center", fontsize=10.5)
        axis.text(dm2 + 0.6, position - 0.19, str(dm2), va="center", fontsize=10.5)
    axis.set_yticks(positions, [item[0] for item in items])
    axis.set_xlabel("fotografias com o requisito não atendido (uma foto pode ter mais de um)")
    axis.spines["left"].set_visible(False)
    axis.tick_params(axis="y", length=0)
    axis.legend(frameon=False, loc="lower right")
    title(figure, "Por que uma foto fica de fora",
          "Motivo mais comum nas fotos de controle: pouco contraste. "
          "Nas de DM2: clarão sobre a íris.")
    figure.subplots_adjust(top=0.84)
    figure.savefig(FIGURES / "fig4_motivos_exclusao.png")
    plt.close(figure)


# ------------------------------------------------------------------------------ classification
def accuracy_table(overview: dict, sets: dict[str, str]) -> pd.DataFrame:
    table = pd.DataFrame(overview["original"])
    table = table.pivot(index="feature_set", columns="model", values="accuracy_mean")
    return table.reindex(index=[key for key in sets if key in table.index], columns=list(MODELS))


def figure_classification() -> None:
    overviews = [(label, load(f"{name}_overview.json")) for name, label in SETS.items()]
    overviews = [(label, overview) for label, overview in overviews if overview]
    if not overviews:
        return
    figure, axes = plt.subplots(1, len(overviews), figsize=(6.6 * len(overviews) + 1.2, 4.4),
                                sharey=True, squeeze=False)
    image = None
    for axis, (label, overview) in zip(axes[0], overviews, strict=True):
        table = accuracy_table(overview, FEATURE_SETS)
        image = axis.imshow(table.to_numpy(), cmap="YlGnBu", vmin=0.5, vmax=1.0, aspect="auto")
        for (row, column), value in np.ndenumerate(table.to_numpy()):
            axis.text(column, row, decimal(value), ha="center", va="center",
                      color="white" if value > 0.8 else INK, fontweight="bold")
        axis.set_xticks(range(table.shape[1]), [MODELS[m] for m in table.columns], rotation=20,
                        ha="right")
        axis.set_yticks(range(table.shape[0]), [FEATURE_SETS[f] for f in table.index])
        people = overview["people_by_label"]
        axis.set_title(
            f"{label.capitalize()}: {overview['photographs']} fotos, "
            f"{people['0'] + people['1']} pessoas\n"
            f"classe majoritária = {decimal(overview['majority_class_accuracy'])}",
            fontsize=11.5, loc="left")
        axis.tick_params(length=0)
        for spine in axis.spines.values():
            spine.set_visible(False)
    figure.subplots_adjust(top=0.76, left=0.15, right=0.91, wspace=0.05)
    figure.colorbar(image, cax=figure.add_axes((0.925, 0.11, 0.012, 0.65)),
                    label="acurácia média")
    title(figure, "Acurácia por eixo do PGC e por classificador",
          "Validação cruzada por pessoa, 5 folds × 3 sementes. "
          "Só vale lida junto com os controles.")
    figure.savefig(FIGURES / "fig5_classificacao.png")
    plt.close(figure)


def control_panels(name: str) -> list[tuple[str, list[dict], list[dict], float]]:
    """Iris descriptors and controls for all, for bright only and for women only."""
    overview = load(f"{name}_overview.json")
    controls = load(f"controls_{name}.json")
    if not overview or not controls:
        return []
    count = overview["photographs_by_label"]
    panels = [(f"Todas as {SETS[name]}\n{count['0']} controle · {count['1']} DM2",
               overview["original"], controls["controls"]["results"],
               overview["majority_class_accuracy"])]
    for key, label in (("bright_only", "Só fotos de aspecto claro"),
                       ("women_only", "Só mulheres")):
        part = controls.get(key)
        if part and "skipped" not in part:
            count = part["photographs_by_label"]
            panels.append((f"{label}\n{count['0']} controle · {count['1']} DM2",
                           part["iris_descriptors"]["results"], part["controls"]["results"],
                           part["majority_class_accuracy"]))
    return panels


def figure_controls(name: str) -> None:
    panels = control_panels(name)
    if not panels:
        return
    figure, axes = plt.subplots(1, len(panels), figsize=(5.6 * len(panels), 5.2), sharey=True,
                                squeeze=False)
    for axis, (label, iris, control, majority) in zip(axes[0], panels, strict=True):
        rows = [(*row, TEAL) for row in spread(iris, FEATURE_SETS)]
        rows += [(*row, AMBER) for row in spread(control, CONTROL_SETS)]
        positions = np.arange(len(rows))[::-1]
        for position, (_, mean, low, high, color) in zip(positions, rows, strict=True):
            axis.barh(position, mean, color=color, height=0.62)
            axis.plot([low, high], [position, position], color=INK, linewidth=1.6)
            axis.text(max(high, mean) + 0.02, position, decimal(mean), va="center",
                      fontweight="bold")
        axis.axvline(majority, color=INK, linestyle=(0, (4, 3)), linewidth=1.2)
        axis.text(majority, len(rows) - 0.42, f" classe majoritária {decimal(majority)}",
                  fontsize=9.5, va="bottom")
        axis.set_yticks(positions, [row[0] for row in rows])
        axis.set_xlim(0.4, 1.0)
        axis.set_ylim(-0.6, len(rows) + 0.25)
        axis.set_xlabel("acurácia")
        axis.set_title(label, loc="left", fontsize=12, fontweight="bold")
        axis.spines["left"].set_visible(False)
        axis.tick_params(axis="y", length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=TEAL), plt.Rectangle((0, 0), 1, 1, color=AMBER)]
    figure.legend(handles, ["descritores da íris", "controles que não usam a íris"],
                  frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(0.01, -0.07))
    title(figure, "Quanto da acurácia vem da íris?",
          f"{SETS[name].capitalize()}. Barra = média dos cinco classificadores; "
          "traço = do pior ao melhor.")
    figure.subplots_adjust(top=0.76, wspace=0.08)
    figure.savefig(FIGURES / f"fig6_controles_{name}.png")
    plt.close(figure)


def figure_acquisition() -> None:
    controls = load("controls_processable.json")
    if not controls:
        return
    panels = (
        ("whole_photograph_brightness", "Brilho médio da foto inteira (0 a 255)"),
        ("pupil_blue_minus_red", "Azul menos vermelho dentro da pupila"),
    )
    figure, axes = plt.subplots(1, 2, figsize=(12.5, 3.9))
    for axis, (key, label) in zip(axes, panels, strict=True):
        data = controls[key]
        edges = np.asarray(data["histogram"]["edges"])
        centres = (edges[:-1] + edges[1:]) / 2
        width = (edges[1] - edges[0]) * 0.45
        axis.bar(centres - width / 2, data["histogram"]["0"], width=width, color=CONTROL,
                 label="controle")
        axis.bar(centres + width / 2, data["histogram"]["1"], width=width, color=DM2,
                 label="DM2 relatado")
        axis.set_xlabel(label)
        axis.set_ylabel("fotografias")
        axis.yaxis.set_major_locator(MaxNLocator(integer=True))
        axis.set_title(f"AUC = {decimal(data['auc_dm2_versus_control'])} só com esta medida",
                       loc="left", fontsize=12, fontweight="bold")
    handles, labels = axes[0].get_legend_handles_labels()
    figure.legend(handles, labels, frameon=False, ncol=2, loc="upper right",
                  bbox_to_anchor=(0.99, 1.0))
    threshold = controls["look_of_photograph"]["threshold"]
    height = axes[0].get_ylim()[1]
    axes[0].axvline(threshold, color=INK, linestyle=(0, (4, 3)), linewidth=1.2)
    axes[0].text(threshold - 1.5, height * 0.9, "escuras", ha="right", fontsize=10, color=SLATE)
    axes[0].text(threshold + 1.5, height * 0.9, "claras", ha="left", fontsize=10, color=SLATE)
    title(figure, "Os dois grupos não foram fotografados do mesmo jeito",
          "Fotos processáveis. Duas medidas que não olham a íris já separam os grupos.")
    figure.subplots_adjust(top=0.76, wspace=0.22)
    figure.savefig(FIGURES / "fig7_aquisicao_por_grupo.png")
    plt.close(figure)


def figure_look() -> None:
    controls = load("controls_processable.json")
    if not controls or "hit_rate_by_look" not in controls["look_of_photograph"]:
        return
    look = controls["look_of_photograph"]
    cells = (
        ("specificity_dark_controls", "controle, foto escura", "dark", "0", CONTROL),
        ("specificity_bright_controls", "controle, foto clara", "bright", "0", "#9DB7DB"),
        ("sensitivity_bright_dm2", "DM2, foto clara", "bright", "1", DM2),
        ("sensitivity_dark_dm2", "DM2, foto escura", "dark", "1", "#E3AA9E"),
    )
    # A group with a handful of photographs has no rate worth drawing; it is named instead.
    drawn = [cell for cell in cells if look["photographs"][cell[2]][cell[3]] >= 10]
    left_out = [f"{look['photographs'][cell[2]][cell[3]]} fotos de {cell[1]}"
                for cell in cells if cell not in drawn]
    sets = list(FEATURE_SETS)
    figure, axis = plt.subplots(figsize=(12.5, 4.4))
    width = 0.8 / len(drawn)
    for index, (key, label, style, group, color) in enumerate(drawn):
        rows = spread(look["hit_rate_by_look"], FEATURE_SETS, key)
        positions = np.arange(len(sets)) + (index - (len(drawn) - 1) / 2) * width
        axis.bar(positions, [row[1] for row in rows], width=width * 0.92, color=color,
                 label=f"{label} ({look['photographs'][style][group]} fotos)")
        for position, row in zip(positions, rows, strict=True):
            axis.plot([position, position], [row[2], row[3]], color=INK, linewidth=1.2)
            axis.text(position, row[3] + 0.02, percent(row[1]), ha="center", fontsize=10,
                      fontweight="bold")
    axis.set_xticks(np.arange(len(sets)), [FEATURE_SETS[name] for name in sets])
    axis.set_ylim(0, 1.12)
    axis.set_yticks([0, 0.25, 0.5, 0.75, 1.0], ["0%", "25%", "50%", "75%", "100%"])
    axis.set_ylabel("fotos classificadas no grupo certo")
    axis.legend(frameon=False, ncol=len(drawn), loc="upper center", bbox_to_anchor=(0.5, -0.1))
    rule = look["rule_bright_means_dm2"]["accuracy"]
    note = f" Fora do gráfico: {', '.join(left_out)}." if left_out else ""
    title(figure, "O classificador acompanha o aspecto da foto",
          f"Fotos processáveis, predições de teste. A regra “foto clara = DM2”, sozinha, "
          f"acerta {percent(rule)}.{note}")
    figure.subplots_adjust(top=0.80)
    figure.savefig(FIGURES / "fig8_aspecto_da_foto.png")
    plt.close(figure)


# ------------------------------------------------------------------------------ headline card
def figure_summary() -> None:
    new = load("segmentation_audit_current.json")
    curation = load("curation_summary.json")
    overview = load("processable_overview.json")
    controls = load("controls_processable.json")
    if not all((new, curation, overview, controls)):
        return
    iris = max(row[1] for row in spread(overview["original"], FEATURE_SETS))
    floor = max(row[1] for row in spread(controls["controls"]["results"], CONTROL_SETS))
    read = segmentation_counts(new, True)
    cards = (
        (f"{read['agrees']} de {read['agrees'] + read['differs']}",
         "fotos aprovadas sem erro visto\nna leitura por IA (que não\nvalida o contorno da íris)",
         INK),
        (f"{curation['usable']} de {curation['photographs']}",
         "fotos atendem a todos os\nrequisitos do software", TEAL),
        (decimal(iris), "acurácia do melhor conjunto\nde descritores da íris", INK),
        (decimal(floor), "acurácia do melhor controle\nque nem olha a íris", AMBER),
    )
    figure, axis = plt.subplots(figsize=(14, 2.9))
    axis.set_axis_off()
    axis.set_xlim(0, len(cards))
    axis.set_ylim(0, 1)
    for index, (number, caption, color) in enumerate(cards):
        axis.add_patch(FancyBboxPatch((index + 0.04, 0.05), 0.92, 0.9,
                                      boxstyle="round,pad=0.0,rounding_size=0.06",
                                      facecolor=PAPER, edgecolor=MIST, linewidth=1.2))
        axis.text(index + 0.5, 0.63, number, ha="center", va="center", fontsize=27,
                  fontweight="bold", color=color)
        axis.text(index + 0.5, 0.26, caption, ha="center", va="center", fontsize=11,
                  color=SLATE)
    figure.savefig(FIGURES / "fig0_resumo.png")
    plt.close(figure)


def main() -> None:
    FIGURES.mkdir(exist_ok=True)
    figure_illustration()
    figure_segmentation()
    figure_funnel()
    figure_reasons()
    figure_classification()
    for name in SETS:
        figure_controls(name)
    figure_acquisition()
    figure_look()
    figure_summary()
    print("figures:", sorted(path.name for path in FIGURES.glob("*.png")))


if __name__ == "__main__":
    main()

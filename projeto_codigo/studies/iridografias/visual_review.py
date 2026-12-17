"""Blind second reading of the located circles, with planted errors.

``sheets`` draws the pupil and the limbus circle of every photograph as dotted lines on contact
sheets, in random order and under anonymous tile codes. Extra tiles repeat photographs in whose
circles an earlier reading saw no error, with one circle deliberately moved or resized by 15% or
25% of the iris radius. A reader who does not know which tiles were changed marks every tile, and
the share of planted errors the reader finds is the measured sensitivity of the reading.

``score`` compares the answers of each reader with the key, with the other readers and with
the first visual check, and counts the photographs in which each reading saw no error. Only
counts go to ``--output``. The table with one row per photograph goes to ``--per-photograph``
and stays outside the repository, like the sheets and the keys.
"""

from __future__ import annotations

import argparse
import json
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from iris_dm2.data import sha256_file

CIRCLE_COLUMNS = ["pupil_x", "pupil_y", "pupil_radius", "iris_x", "iris_y", "iris_radius"]
VERDICTS = ("ok", "pupil", "limbus", "both", "unsure")
PLANTED_KINDS = ("limbus_radius", "limbus_centre", "pupil_radius", "pupil_centre")
PLANTED_SIZES = (0.15, 0.25)
TOLERANCE = 0.10

TILE_WIDTH, TILE_HEIGHT = 512, 384
TILE_COLUMNS, TILE_ROWS = 3, 2
LABEL_HEIGHT = 22
LIMBUS_COLOR = (80, 255, 0)  # BGR
PUPIL_COLOR = (0, 220, 255)


def plant_error(circle: dict[str, float], kind: str, size: float, rng):
    """Copy of the circles with one of them resized or moved by ``size`` iris radii.

    Also returns what was done: ``larger`` or ``smaller`` for a radius, and for a centre the
    direction of the move in degrees (0 is right, 90 is down).
    """
    changed = dict(circle)
    step = size * circle["iris_radius"]
    if kind == "limbus_radius":
        sign = float(rng.choice([-1.0, 1.0]))
        changed["iris_radius"] += step * sign
        return changed, "larger" if sign > 0 else "smaller"
    if kind == "pupil_radius":
        # The changed pupil stays a plausible pupil: not a dot, not as large as the iris.
        signs = [
            sign
            for sign in rng.permutation([-1.0, 1.0])
            if 0.4 * circle["pupil_radius"]
            <= circle["pupil_radius"] + sign * step
            <= 0.9 * circle["iris_radius"]
        ]
        sign = float(signs[0]) if signs else 1.0
        changed["pupil_radius"] += step * sign
        return changed, "larger" if sign > 0 else "smaller"
    angle = rng.uniform(0.0, 2.0 * np.pi)
    prefix = "iris" if kind == "limbus_centre" else "pupil"
    changed[f"{prefix}_x"] += step * np.cos(angle)
    changed[f"{prefix}_y"] += step * np.sin(angle)
    return changed, f"{np.degrees(angle):.0f}"


def draw_tile(
    image_bgr: np.ndarray,
    circle: dict[str, float],
    bar_radius: float,
    tile_size: tuple[int, int] = (TILE_WIDTH, TILE_HEIGHT),
    zoom: float | None = None,
) -> np.ndarray:
    """One photograph with both circles dotted, so the true edges show between the dots.

    Without ``zoom`` the tile holds the whole photograph. With ``zoom`` it holds the square
    around the drawn limbus circle whose half-width is ``zoom`` radii of that circle. The crop
    follows the drawn circle, so a moved or resized circle does not show by its place or size
    in the tile.
    """
    tile_width, tile_height = tile_size
    height, width = image_bgr.shape[:2]
    if zoom is None:
        scale = min(tile_width / width, tile_height / height)
        size = (int(round(width * scale)), int(round(height * scale)))
        tile = np.full((tile_height, tile_width, 3), 128, dtype=np.uint8)
        left, top = (tile_width - size[0]) // 2, (tile_height - size[1]) // 2
        tile[top : top + size[1], left : left + size[0]] = cv2.resize(
            image_bgr, size, interpolation=cv2.INTER_AREA
        )
        dots, dot = (48, 32), 2
    else:
        side_x = int(round(2 * zoom * circle["iris_radius"]))
        side_y = int(round(side_x * tile_height / tile_width))
        x0 = int(round(circle["iris_x"] - side_x / 2))
        y0 = int(round(circle["iris_y"] - side_y / 2))
        crop = np.full((side_y, side_x, 3), 128, dtype=np.uint8)
        x1, y1 = max(x0, 0), max(y0, 0)
        x2, y2 = min(x0 + side_x, width), min(y0 + side_y, height)
        if x2 > x1 and y2 > y1:
            crop[y1 - y0 : y2 - y0, x1 - x0 : x2 - x0] = image_bgr[y1:y2, x1:x2]
        tile = cv2.resize(crop, (tile_width, tile_height), interpolation=cv2.INTER_AREA)
        scale = tile_width / side_x
        left, top = -x0 * scale, -y0 * scale
        dots, dot = (72, 44), 2
    for prefix, color, count in (("iris", LIMBUS_COLOR, dots[0]), ("pupil", PUPIL_COLOR, dots[1])):
        angles = np.linspace(0.0, 2.0 * np.pi, count, endpoint=False)
        xs = left + scale * (circle[f"{prefix}_x"] + circle[f"{prefix}_radius"] * np.cos(angles))
        ys = top + scale * (circle[f"{prefix}_y"] + circle[f"{prefix}_radius"] * np.sin(angles))
        for x, y in zip(xs, ys, strict=True):
            if 0 <= x < tile_width and 0 <= y < tile_height:
                point = (int(round(x)), int(round(y)))
                cv2.circle(tile, point, dot + 1, (0, 0, 0), -1, cv2.LINE_AA)
                cv2.circle(tile, point, dot, color, -1, cv2.LINE_AA)
    # Allowed error: one tenth of the iris radius.
    bar = max(2, int(round(TOLERANCE * bar_radius * scale)))
    cv2.rectangle(tile, (7, tile_height - 16), (10 + bar, tile_height - 7), (0, 0, 0), -1)
    cv2.rectangle(tile, (9, tile_height - 14), (8 + bar, tile_height - 9), (255, 255, 255), -1)
    cv2.rectangle(tile, (0, 0), (tile_width - 1, tile_height - 1), (40, 40, 40), 1)
    return tile


def make_sheets(args: argparse.Namespace) -> None:
    rng = np.random.default_rng(args.seed)
    manifest = pd.read_csv(args.manifest).set_index("sample_id")
    circles = pd.read_csv(args.circles).set_index("sample_id")[CIRCLE_COLUMNS].dropna()
    located = [sample for sample in manifest.index if sample in circles.index]
    samples = located
    if args.only:
        wanted = set(pd.read_csv(args.only)["sample_id"].astype(str))
        samples = [sample for sample in located if sample in wanted]
    tiles = [
        {"sample_id": sample, "planted_kind": "", "planted_size": 0.0, "planted_direction": ""}
        for sample in samples
    ]
    if args.planted:
        reference = pd.read_csv(args.reference).set_index("sample_id")[CIRCLE_COLUMNS]
        pool = samples
        if args.planted_from:
            listed = set(pd.read_csv(args.planted_from)["sample_id"].astype(str))
            pool = [sample for sample in located if sample in listed]
        eligible = [sample for sample in pool if sample in reference.index]
        chosen = rng.choice(eligible, size=args.planted, replace=False)
        kinds = args.planted_kinds
        for index, sample in enumerate(chosen):
            tiles.append(
                {
                    "sample_id": str(sample),
                    "planted_kind": kinds[index % len(kinds)],
                    "planted_size": PLANTED_SIZES[(index // len(kinds)) % len(PLANTED_SIZES)],
                    "planted_direction": "",
                }
            )
    tiles = [tiles[index] for index in rng.permutation(len(tiles))]

    args.output.mkdir(parents=True, exist_ok=True)
    tile_width, tile_height = args.tile
    columns, rows = args.grid
    per_sheet = columns * rows
    hashes: dict[str, str] = {}
    key_rows = []
    for start in range(0, len(tiles), per_sheet):
        sheet_number = start // per_sheet + 1
        sheet = np.full(
            (rows * (tile_height + LABEL_HEIGHT), columns * tile_width, 3), 30, dtype=np.uint8
        )
        for position, tile in enumerate(tiles[start : start + per_sheet]):
            sample = tile["sample_id"]
            code = f"{args.reader}{start + position + 1:03d}"
            path = Path(str(manifest.loc[sample, "image_path"]))
            if not path.is_absolute():
                path = args.manifest.parent / path
            image = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if image is None:
                raise FileNotFoundError(path)
            if sample not in hashes:
                hashes[sample] = sha256_file(path)
            circle = {name: float(circles.loc[sample, name]) for name in CIRCLE_COLUMNS}
            drawn = circle
            if tile["planted_kind"]:
                drawn, tile["planted_direction"] = plant_error(
                    circle, tile["planted_kind"], tile["planted_size"], rng
                )
            row, column = divmod(position, columns)
            y = row * (tile_height + LABEL_HEIGHT)
            x = column * tile_width
            cv2.putText(sheet, code, (x + 8, y + 17), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (255, 255, 255), 2, cv2.LINE_AA)
            # The bar is a tenth of the located iris radius; in a zoomed tile, of the drawn one,
            # so that its length does not tell a resized circle from the others.
            bar_radius = circle["iris_radius"] if args.zoom is None else drawn["iris_radius"]
            sheet[y + LABEL_HEIGHT : y + LABEL_HEIGHT + tile_height, x : x + tile_width] = (
                draw_tile(image, drawn, bar_radius, (tile_width, tile_height), args.zoom)
            )
            key_rows.append({"tile": code, "sheet": sheet_number, **tile,
                             "image_sha256": hashes[sample]})
        if args.jpeg:
            cv2.imwrite(str(args.output / f"sheet_{sheet_number:02d}.jpg"), sheet,
                        [cv2.IMWRITE_JPEG_QUALITY, args.jpeg])
        else:
            cv2.imwrite(str(args.output / f"sheet_{sheet_number:02d}.png"), sheet)
    key = pd.DataFrame(key_rows)
    args.key.parent.mkdir(parents=True, exist_ok=True)
    key.to_csv(args.key, index=False)
    key[["sheet", "tile"]].assign(verdict="", note="").to_csv(
        args.output / "answers_template.csv", index=False
    )
    print(f"{len(key)} tiles ({int((key['planted_kind'] != '').sum())} planted) on "
          f"{int(key['sheet'].max())} sheets in {args.output}; key in {args.key}")


def read_answers(path: Path) -> pd.DataFrame:
    files = sorted(path.glob("*.csv")) if path.is_dir() else [path]
    answers = pd.concat([pd.read_csv(file, dtype=str) for file in files], ignore_index=True)
    answers["verdict"] = answers["verdict"].fillna("").str.strip().str.lower()
    return answers[answers["verdict"] != ""].drop_duplicates("tile", keep="last")


def kappa(first: pd.Series, second: pd.Series) -> float | None:
    """Cohen's kappa of two yes/no series."""
    observed = float((first == second).mean())
    expected = float(first.mean() * second.mean() + (1 - first.mean()) * (1 - second.mean()))
    return None if expected >= 1.0 else round((observed - expected) / (1.0 - expected), 4)


def two_by_two(first_ok: pd.Series, second_ok: pd.Series) -> dict[str, object]:
    return {
        "photographs": int(len(first_ok)),
        "both_ok": int((first_ok & second_ok).sum()),
        "first_ok_second_not": int((first_ok & ~second_ok).sum()),
        "first_not_second_ok": int((~first_ok & second_ok).sum()),
        "both_not": int((~first_ok & ~second_ok).sum()),
        "agreement": round(float((first_ok == second_ok).mean()), 4),
        "kappa": kappa(first_ok, second_ok),
    }


def score_reader(key: pd.DataFrame, answers: pd.DataFrame) -> tuple[dict[str, object], pd.Series]:
    """Counts for one reader and the verdict of each photograph the reader read.

    A reader may read only part of the sheets: tiles without an answer are counted and left
    out, they are not taken for wrong answers.
    """
    table = key.merge(answers[["tile", "verdict"]], on="tile", how="left")
    table["verdict"] = table["verdict"].fillna("")
    unread = table["verdict"] == ""
    invalid = ~unread & ~table["verdict"].isin(VERDICTS)
    table = table[~unread & ~invalid]
    flagged = table["verdict"].isin(["pupil", "limbus", "both"])
    planted = table["planted_kind"] != ""
    named = table["planted_kind"].str.split("_").str[0]
    right_circle = flagged & ((table["verdict"] == "both") | (table["verdict"] == named))

    def found(mask: pd.Series) -> dict[str, int]:
        return {"planted": int(mask.sum()), "flagged": int((mask & flagged).sum()),
                "naming_the_changed_circle": int((mask & right_circle).sum()),
                "unsure": int((mask & (table["verdict"] == "unsure")).sum())}

    real = table[~planted]
    repeated = [
        group["verdict"].eq("ok").nunique() == 1
        for _, group in real.groupby("image_sha256")
        if len(group) > 1
    ]
    # A planted error measures the reading only where the located circles of the same
    # photograph, read unchanged by the same reader, showed no error.
    unchanged_ok = table["sample_id"].map(real.set_index("sample_id")["verdict"]) == "ok"

    def by_circle_and_size(mask: pd.Series) -> dict[str, dict[str, dict[str, int]]]:
        return {
            circle: {
                f"{size:.2f}": found(mask & (named == circle) & (table["planted_size"] == size))
                for size in PLANTED_SIZES
            }
            for circle in ("pupil", "limbus")
        }

    summary = {
        "tiles": int(len(key)),
        "tiles_read": int(len(table)),
        "tiles_with_invalid_answer": int(invalid.sum()),
        "planted_errors": {
            **found(planted),
            "by_size": {f"{size:.2f}": found(planted & (table["planted_size"] == size))
                        for size in PLANTED_SIZES},
            "by_kind": {kind: found(table["planted_kind"] == kind) for kind in PLANTED_KINDS},
            "by_circle_and_size": by_circle_and_size(planted),
            "by_circle_and_size_where_the_unchanged_circles_were_read_ok": by_circle_and_size(
                planted & unchanged_ok
            ),
        },
        "photographs_read": int(len(real)),
        "photographs_by_verdict": {
            verdict: int((real["verdict"] == verdict).sum()) for verdict in VERDICTS
        },
        "repeated_files": {"groups": len(repeated), "same_verdict": int(sum(repeated))},
    }
    return summary, real.set_index("sample_id")["verdict"]


def score(args: argparse.Namespace) -> None:
    if len(args.key) != len(args.answers):
        raise SystemExit("one --answers for each --key, in the same order")
    summary: dict[str, object] = {"tolerance": TOLERANCE, "readers": {}}
    verdicts = {}
    for key_path, answers_path in zip(args.key, args.answers, strict=True):
        name = key_path.stem
        key = pd.read_csv(key_path, dtype={"planted_kind": str}).fillna({"planted_kind": ""})
        summary["readers"][name], verdicts[name] = score_reader(key, read_answers(answers_path))
    table = pd.DataFrame(verdicts)
    readers = list(verdicts)
    if args.first_pass:
        first = pd.read_csv(args.first_pass, dtype=str).set_index("sample_id")["verdict"]
        table = table.reindex(first.index)
        table.insert(0, "first_check", first)
        summary["readers_versus_first_check"] = {}
        for name in readers:
            rows = table[table[name].notna()]
            summary["readers_versus_first_check"][name] = two_by_two(
                rows["first_check"] == "ok", rows[name] == "ok"
            )
    summary["between_readers"] = {}
    for first_name, second_name in combinations(readers, 2):
        rows = table[table[first_name].notna() & table[second_name].notna()]
        summary["between_readers"][f"{first_name}_versus_{second_name}"] = two_by_two(
            rows[first_name] == "ok", rows[second_name] == "ok"
        )
    # A photograph is disputed when those who read it do not all say ok or all say not ok.
    columns = [column for column in table.columns if column in readers or column == "first_check"]
    read = table[columns].notna()
    said_ok = (table[columns].eq("ok") & read).sum(axis=1)
    table["readings"] = read.sum(axis=1)
    table["disputed"] = (said_ok > 0) & (said_ok < table["readings"])
    summary["photographs"] = int(len(table))
    summary["photographs_by_number_of_readings"] = {
        str(count): int((table["readings"] == count).sum())
        for count in sorted(table["readings"].unique())
    }
    summary["disputed_photographs"] = int(table["disputed"].sum())
    summary["unanimous_ok"] = int((~table["disputed"] & (said_ok > 0)).sum())
    summary["unanimous_not_ok"] = int((~table["disputed"] & (said_ok == 0)).sum())

    # Photographs in which a reading saw no error, in the whole set and in each subset.
    labels = None
    if args.manifest:
        labels = pd.read_csv(args.manifest).set_index("sample_id")["label"].reindex(table.index)
    subsets = {"all": pd.Series(True, index=table.index)}
    for name, path, column in args.subset or []:
        flags = pd.read_csv(path).set_index("sample_id")[column].reindex(table.index)
        subsets[name] = flags.fillna(False).astype(bool)

    def counts(mask: pd.Series) -> dict[str, int]:
        by_label = {} if labels is None else {
            str(label): int((mask & (labels == label)).sum()) for label in sorted(labels.unique())
        }
        return {"all": int(mask.sum()), **by_label}

    summary["no_error_seen"] = {
        column: {
            name: {
                "photographs_read": counts(inside & read[column]),
                "in_either_circle": counts(inside & (table[column] == "ok")),
                "in_the_pupil_circle": counts(inside & table[column].isin(["ok", "limbus"])),
                "in_the_limbus_circle": counts(inside & table[column].isin(["ok", "pupil"])),
            }
            for name, inside in subsets.items()
        }
        for column in columns
    }
    complete = [column for column in columns if read[column].all()]
    summary["no_error_seen_in_any_complete_reading"] = {
        "readings": complete,
        **{name: counts(inside & table[complete].eq("ok").all(axis=1))
           for name, inside in subsets.items()},
    }
    if args.per_photograph:
        args.per_photograph.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(args.per_photograph)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    commands = parser.add_subparsers(dest="command", required=True)

    sheets = commands.add_parser("sheets", help="Draw the contact sheets and write the key")
    sheets.add_argument("--manifest", type=Path, required=True)
    sheets.add_argument("--circles", type=Path, required=True,
                        help="CSV with sample_id and the six circle columns to be read")
    sheets.add_argument("--reference", type=Path,
                        help="CSV with the sample_id of the photographs in which an earlier "
                             "reading saw no error; planted errors go only on these")
    sheets.add_argument("--only", type=Path, help="CSV with the sample_id values to include")
    sheets.add_argument("--reader", required=True, help="Prefix of the tile codes, e.g. A")
    sheets.add_argument("--seed", type=int, required=True)
    sheets.add_argument("--planted", type=int, default=0)
    sheets.add_argument("--planted-from", type=Path,
                        help="CSV with the sample_id values that may receive a planted error")
    sheets.add_argument("--planted-kinds", nargs="+", choices=PLANTED_KINDS,
                        default=list(PLANTED_KINDS))
    sheets.add_argument("--zoom", type=float,
                        help="Show only the square around the limbus circle, this many radii "
                             "to each side, instead of the whole photograph")
    sheets.add_argument("--tile", type=int, nargs=2, default=[TILE_WIDTH, TILE_HEIGHT],
                        metavar=("WIDTH", "HEIGHT"))
    sheets.add_argument("--grid", type=int, nargs=2, default=[TILE_COLUMNS, TILE_ROWS],
                        metavar=("COLUMNS", "ROWS"))
    sheets.add_argument("--jpeg", type=int, help="Write JPEG sheets of this quality, not PNG")
    sheets.add_argument("--output", type=Path, required=True, help="Folder of the sheets")
    sheets.add_argument("--key", type=Path, required=True,
                        help="CSV kept away from the reader; its file name names the reader")
    sheets.set_defaults(handler=make_sheets)

    scoring = commands.add_parser("score", help="Score the answers of one or more readers")
    scoring.add_argument("--key", type=Path, nargs="+", required=True)
    scoring.add_argument("--answers", type=Path, nargs="+", required=True,
                         help="CSV (tile, verdict) or folder of such files, one per key")
    scoring.add_argument("--first-pass", type=Path, help="CSV with sample_id and verdict")
    scoring.add_argument("--manifest", type=Path,
                         help="CSV with sample_id and label, to count each group apart")
    scoring.add_argument("--subset", nargs=3, action="append", metavar=("NAME", "CSV", "COLUMN"),
                         help="Also count inside the photographs whose COLUMN is true in CSV")
    scoring.add_argument("--per-photograph", type=Path)
    scoring.add_argument("--output", type=Path, required=True)
    scoring.set_defaults(handler=score)

    args = parser.parse_args()
    if args.command == "sheets" and args.planted and not args.reference:
        parser.error("--planted needs --reference")
    args.handler(args)


if __name__ == "__main__":
    main()

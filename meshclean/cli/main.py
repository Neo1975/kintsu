"""Riga di comando: diagnosi della mesh, voxel remesh, STL e rapporto JSON."""

import argparse
import math
import platform
import sys
import time
from pathlib import Path

from meshclean.core import diagnose, io, report, voxel
from meshclean.core.errors import MeshcleanError

# 4 volte la tolleranza "resina, standard" (0,05 mm) delle specifiche.
DEFAULT_VOXEL_MM = 0.2
# Oltre questa stima il voxel predefinito viene ingrandito, per non esaurire la memoria.
MAX_TRIANGLES = 10_000_000
# Spessore minimo stampabile in mm: punti di partenza, da tarare sulla stampante.
MIN_THICKNESS_MM = {"resin": 0.6, "filament": 1.0}
# Un foro passante fino a questo diametro è un difetto.
HOLE_LIMIT_MM = 1.0
MAX_SHOWN_WIDE_HOLES = 10


def positive_mm(text: str) -> float:
    try:
        value = float(text.replace(",", "."))
    except ValueError:
        value = math.nan
    if not (math.isfinite(value) and value > 0):
        raise argparse.ArgumentTypeError(f"serve un numero positivo in mm, non '{text}'")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="meshclean", description="Diagnosi di una mesh e ricostruzione con il voxel, fino all'STL.")
    parser.add_argument("input", type=Path, help="file GLB, glTF, OBJ, STL o PLY")
    parser.add_argument("--size", type=positive_mm, required=True, metavar="MM", help="lato maggiore del modello finito")
    parser.add_argument("--process", choices=list(MIN_THICKNESS_MM), default="resin", help="resina o filamento (predefinito: resin)")
    parser.add_argument("--diagnose", action="store_true", help="solo diagnosi e rapporto, senza voxel né STL")
    parser.add_argument("--up", choices=["y", "z"], help="asse verso l'alto nel file (predefinito: y per GLB e OBJ, z per STL e PLY)")
    parser.add_argument("--hole-limit", type=positive_mm, default=HOLE_LIMIT_MM, metavar="MM", help=f"i fori passanti fino a questo diametro sono difetti (predefinito {HOLE_LIMIT_MM:g})")
    parser.add_argument("--voxel", type=positive_mm, metavar="MM", help=f"lato del voxel (predefinito {DEFAULT_VOXEL_MM})")
    parser.add_argument("-o", "--output", type=Path, default=Path("out"), metavar="CARTELLA", help="cartella di uscita (predefinita: out)")
    return parser


def point(values: list[float]) -> str:
    return "(" + ", ".join(f"{value:.1f}" for value in values) + ")"


def show_topology(title: str, info: dict) -> None:
    x, y, z = info["size_mm"]
    through = info["through_holes"]
    print(f"\n{title}")
    print(f"  triangoli              {info['triangles']}")
    print(f"  dimensioni (mm)        {x:.2f} x {y:.2f} x {z:.2f}")
    print(f"  area (cm2)             {info['area_mm2'] / 100:.2f}")
    print(f"  volume (cm3)           {info['volume_mm3'] / 1000:.2f}{'' if info['closed'] else '  (indicativo: mesh aperta)'}")
    print(f"  spigolo mediano (mm)   {info['median_edge_mm']:.3f}")
    print(f"  componenti             {info['components']}")
    print(f"  buchi                  {info['holes']}")
    print(f"  spigoli non-manifold   {info['non_manifold_edges']}")
    print(f"  vertici strozzati      {info['pinched_vertices']}")
    print(f"  fori passanti          {'non calcolabili' if through is None else through}")


def show_holes(info: dict) -> None:
    listed = info["through_hole_list"]
    if listed:
        print(f"\nFori passanti: {info['small_through_holes']} fino a {info['through_hole_limit_mm']:g} mm, {len(listed) - info['small_through_holes']} più larghi")
        print("  diametro  larghezza  posizione (mm)")
        shown = info["small_through_holes"] + MAX_SHOWN_WIDE_HOLES
        for hole in listed[:shown]:
            mark = "  difetto" if hole["small"] else ""
            print(f"  {hole['diameter_mm']:8.2f}  {hole['width_mm']:9.2f}  {point(hole['center_mm'])}{mark}")
        if len(listed) > shown:
            print(f"  ... altri {len(listed) - shown} più larghi, nel rapporto")


def show_diagnosis(info: dict, cleaning: dict) -> None:
    show_topology("Originale", info)
    print(f"  cavità interne         {info['cavities']}")
    print(f"  gusci dentro il solido {info['inner_shells']}")
    print(f"  facce incrociate       {info['self_intersecting_faces']}")
    print(f"  facce degeneri         {info['degenerate_faces']}")
    thickness = info["thickness"]
    if thickness["min_mm"] is not None:
        print(f"  spessore (mm)          mediano {thickness['median_mm']:.2f}, 1% più sottile sotto {thickness['p1_mm']:.2f}")
        print(f"  sotto {thickness['limit_mm']:.1f} mm           {thickness['thin_area_ratio']:.2%} della superficie")
    for hole in info["largest_holes"][:3]:
        print(f"  buco                   perimetro {hole['perimeter_mm']:.2f} mm in {point(hole['center_mm'])}")
    show_holes(info)
    print("\nPulizia iniziale")
    print(f"  vertici saldati        {cleaning['vertices_before_weld']} -> {cleaning['vertices_after_weld']}")
    print(f"  facce eliminate        {cleaning['collapsed_faces_removed']} collassate, {cleaning['duplicate_faces_removed']} doppie")
    print(f"  facce raddrizzate      {cleaning['flipped_faces']}")
    if info["healthy"]:
        print("\nEsito: mesh chiusa e sana, il voxel remesh non è necessario.")
    else:
        print("\nEsito: mesh da riparare.")
        for defect in info["defects"]:
            print(f"  - {defect}")


def hole_warnings(info: dict) -> list[str]:
    warnings = []
    if info["unmeasured_through_holes"]:
        warnings.append(f"{info['unmeasured_through_holes']} fori passanti non sono stati misurati: l'elenco è incompleto.")
    if not info["through_holes_reliable"]:
        warnings.append("l'elenco dei fori passanti può contenere errori, perché la superficie attraversa sé stessa.")
    return warnings


def diagnosis_warnings(info: dict) -> list[str]:
    warnings = hole_warnings(info)
    if not info["closed"]:
        warnings.append(
            "l'originale è aperto: le parti aperte possono sparire o deformarsi nel voxel remesh. "
            "La riparazione arriva nelle fasi successive."
        )
    if info["cavities"]:
        warnings.append(f"il modello ha {info['cavities']} cavità interne: il voxel remesh le riempie.")
    thickness = info["thickness"]
    if thickness["thin_area_ratio"]:
        warnings.append(
            f"zone sotto {thickness['limit_mm']:.1f} mm: il punto più sottile ({thickness['min_mm']:.2f} mm) "
            f"è in {point(thickness['thinnest_mm'])}. Punte e bordi affilati risultano sempre sottili."
        )
    return warnings


class Session:
    """Avvisi, tempi e rapporto di un'esecuzione."""

    def __init__(self, args: argparse.Namespace):
        self.times = {}
        self.warnings = []
        self.report = {
            "input": str(args.input.resolve()),
            "system": platform.platform(),
            "parameters": {"size_mm": args.size, "process": args.process, "hole_limit_mm": args.hole_limit, "diagnose_only": args.diagnose},
            "warnings": self.warnings,
            "times_s": self.times,
        }

    def timed(self, name, function, *params):
        start = time.perf_counter()
        result = function(*params)
        self.times[name] = round(time.perf_counter() - start, 3)
        return result

    def warn(self, text: str) -> None:
        self.warnings.append(text)
        print(f"\nATTENZIONE: {text}")


def remesh(args: argparse.Namespace, session: Session, mesh, before: dict) -> None:
    size = args.voxel or DEFAULT_VOXEL_MM
    estimate = voxel.estimate_triangles(before["area_mm2"], size)
    if estimate > MAX_TRIANGLES:
        if args.voxel:
            session.warn(f"con questo voxel sono previsti circa {estimate / 1e6:.0f} milioni di triangoli.")
        else:
            size = voxel.voxel_for_triangles(before["area_mm2"], MAX_TRIANGLES)
            session.warn(f"voxel ingrandito da {DEFAULT_VOXEL_MM} a {size:.3f} mm per contenere la memoria.")
    session.report["parameters"]["voxel_mm"] = size
    print(f"\nVoxel remesh a {size:.3f} mm...", flush=True)
    result, metrics = session.timed("voxel remesh", voxel.voxel_remesh, mesh, size)
    after = session.timed("controllo finale", diagnose.topology, result)
    after.update(session.timed("fori del risultato", diagnose.through_holes, result, after, args.hole_limit))
    session.report.update(voxel=metrics, result=after)
    show_topology("Risultato", after)
    print(f"  granelli rimossi       {metrics['specks_removed']}")
    show_holes(after)

    if not after["closed"]:
        session.warn("il risultato non è chiuso.")
    if after["non_manifold_edges"]:
        session.warn("il risultato ha spigoli non-manifold.")
    if after["components"] != before["components"]:
        session.warn(
            f"le componenti passano da {before['components']} a {after['components']}: "
            "parti fuse, parti perse o cavità interne."
        )
    if None not in (before["through_holes"], after["through_holes"]) and before["through_holes"] != after["through_holes"]:
        session.warn(f"i fori passanti passano da {before['through_holes']} a {after['through_holes']}.")
    if after["small_through_holes"]:
        session.warn(f"restano {after['small_through_holes']} fori fino a {args.hole_limit:g} mm: la riparazione arriva nelle fasi successive.")
    for warning in hole_warnings(after):
        session.warn(warning)

    path = args.output / f"{args.input.stem}_voxel.stl"
    session.timed("scrittura", io.save_stl, result, path)
    session.report["output"] = str(path.resolve())
    print(f"\nScritto {path.resolve()} ({path.stat().st_size / 1e6:.1f} MB)")


def run(args: argparse.Namespace) -> None:
    session = Session(args)
    up = args.up or io.UP_AXIS.get(args.input.suffix.lower(), "y")
    raw = session.timed("lettura", io.load, args.input)
    mesh, cleaning = session.timed("normalizzazione", io.normalize, raw, args.size, up)
    del raw
    before = session.timed("diagnosi", diagnose.diagnose, mesh, MIN_THICKNESS_MM[args.process], args.hole_limit)
    session.report.update(normalization=cleaning, diagnosis=before)
    show_diagnosis(before, cleaning)
    for warning in diagnosis_warnings(before):
        session.warn(warning)
    try:
        if not args.diagnose:
            remesh(args, session, mesh, before)
    except MeshcleanError as exc:
        session.report["error"] = str(exc)
        raise
    finally:
        # La diagnosi serve soprattutto quando il resto fallisce.
        path = args.output / f"{args.input.stem}_report.json"
        report.save_report(session.report, path)
        print(f"\nRapporto {path.resolve()}")
    print("\nTempi (s)")
    for name, seconds in session.times.items():
        print(f"  {name:<20} {seconds:.2f}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        run(args)
    except (MeshcleanError, OSError) as exc:
        print(f"\nERRORE: {exc}", file=sys.stderr)
        return 1
    except MemoryError:
        print("\nERRORE: memoria esaurita. Usa un voxel più grande, per esempio --voxel 0.4", file=sys.stderr)
        return 1
    return 0

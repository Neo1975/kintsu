"""Riga di comando del prototipo M0: GLB -> voxel -> STL."""

import argparse
import math
import sys
import time
from pathlib import Path

from meshclean.core import diagnose, io, voxel
from meshclean.core.errors import MeshcleanError

# 4 volte la tolleranza "resina, standard" (0,05 mm) delle specifiche.
DEFAULT_VOXEL_MM = 0.2
# Oltre questa stima il voxel predefinito viene ingrandito, per non esaurire la memoria.
MAX_TRIANGLES = 10_000_000


def positive_mm(text: str) -> float:
    try:
        value = float(text.replace(",", "."))
    except ValueError:
        value = math.nan
    if not (math.isfinite(value) and value > 0):
        raise argparse.ArgumentTypeError(f"serve un numero positivo in mm, non '{text}'")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="meshclean", description="Prototipo M0: da GLB a STL passando per il voxel.")
    parser.add_argument("input", type=Path, help="file GLB o glTF")
    parser.add_argument("--size", type=positive_mm, required=True, metavar="MM", help="lato maggiore del modello finito")
    parser.add_argument("--voxel", type=positive_mm, metavar="MM", help=f"lato del voxel (predefinito {DEFAULT_VOXEL_MM})")
    parser.add_argument("-o", "--output", type=Path, default=Path("out"), metavar="CARTELLA", help="cartella di uscita (predefinita: out)")
    return parser


def describe(title: str, info: dict) -> None:
    x, y, z = info["size_mm"]
    print(f"\n{title}")
    print(f"  triangoli            {info['triangles']}")
    print(f"  dimensioni (mm)      {x:.2f} x {y:.2f} x {z:.2f}")
    print(f"  componenti           {info['components']}")
    print(f"  spigoli di bordo     {info['boundary_edges']}")
    print(f"  spigoli non-manifold {info['non_manifold_edges']}")
    print(f"  volume (cm3)         {info['volume_mm3'] / 1000:.2f}")


def run(args: argparse.Namespace) -> None:
    warnings = []
    times = {}

    def timed(name, function, *params):
        start = time.perf_counter()
        result = function(*params)
        times[name] = time.perf_counter() - start
        return result

    raw = timed("lettura", io.load_glb, args.input)
    mesh, _ = timed("normalizzazione", io.normalize, raw, args.size)
    before = timed("controllo iniziale", diagnose.check, mesh)
    describe("Originale", before)
    if not before["closed"]:
        warnings.append(
            "l'originale è aperto: le parti aperte possono sparire o deformarsi nel voxel remesh. "
            "La riparazione arriva nelle fasi successive."
        )

    size = args.voxel or DEFAULT_VOXEL_MM
    estimate = voxel.estimate_triangles(before["area_mm2"], size)
    if estimate > MAX_TRIANGLES:
        if args.voxel:
            warnings.append(f"con questo voxel sono previsti circa {estimate / 1e6:.0f} milioni di triangoli.")
        else:
            size = voxel.voxel_for_triangles(before["area_mm2"], MAX_TRIANGLES)
            warnings.append(f"voxel ingrandito da {DEFAULT_VOXEL_MM} a {size:.3f} mm per contenere la memoria.")
    for warning in warnings:
        print(f"\nATTENZIONE: {warning}")
    already_shown = len(warnings)
    print(f"\nVoxel remesh a {size:.3f} mm...", flush=True)
    result, remesh = timed("voxel remesh", voxel.voxel_remesh, mesh, size)
    after = timed("controllo finale", diagnose.check, result)
    describe("Risultato", after)
    print(f"  granelli rimossi     {remesh['specks_removed']}")

    if not after["closed"]:
        warnings.append("il risultato non è chiuso.")
    if after["non_manifold_edges"]:
        warnings.append("il risultato ha spigoli non-manifold.")
    if after["components"] != before["components"]:
        warnings.append(
            f"le componenti passano da {before['components']} a {after['components']}: "
            "parti fuse, parti perse o cavità interne."
        )

    path = args.output / f"{args.input.stem}_voxel.stl"
    timed("scrittura", io.save_stl, result, path)
    print("\nTempi (s)")
    for name, seconds in times.items():
        print(f"  {name:<20} {seconds:.2f}")
    for warning in warnings[already_shown:]:
        print(f"\nATTENZIONE: {warning}")
    print(f"\nScritto {path.resolve()} ({path.stat().st_size / 1e6:.1f} MB)")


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

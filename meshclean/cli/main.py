"""Riga di comando: diagnosi, riparazione, file per la stampa o la scultura e pagina di revisione."""

import argparse
import math
import re
import sys
from pathlib import Path

from meshclean.core import io
from meshclean.core.decimate import METHODS
from meshclean.core.errors import MeshcleanError
from meshclean.core.quad import MAX_QUADS
from meshclean.core.seam import CHOICES
from meshclean.review.data import choose_by_number
from meshclean.review.pictures import draw
from meshclean.review.server import open_review

from .job import DEFAULT_FLATTEN_MM, DEFAULT_VOXEL_MM, MIN_THICKNESS_MM, SCULPT_FACES, SCULPT_SIZE_MM, TOLERANCE_MM, Settings, process, rebuild
from .show import show_pictures

# Un foro passante fino a questo diametro è un difetto.
HOLE_LIMIT_MM = 1.0
# Scelte di --choose per ogni zona e per ogni foro.
NUMBERED_CHOICES = {"zone": CHOICES, "hole": ("auto", "keep", "close")}


def positive_mm(text: str) -> float:
    try:
        value = float(text.replace(",", "."))
    except ValueError:
        value = math.nan
    if not (math.isfinite(value) and value > 0):
        raise argparse.ArgumentTypeError(f"serve un numero positivo in mm, non '{text}'")
    return value


def face_count(text: str) -> int:
    if not (text.isascii() and text.isdigit() and int(text) >= 4):
        raise argparse.ArgumentTypeError(f"serve un numero intero di facce, almeno 4, non '{text}'")
    return int(text)


def numbered_choice(text: str) -> tuple[str, int, str]:
    kind, _, rest = text.partition("=")
    found = re.fullmatch(r"(zone|hole)([0-9]+)", kind)
    if not found or rest not in NUMBERED_CHOICES[found[1]]:
        raise argparse.ArgumentTypeError(f"non capisco '{text}': serve per esempio zone3=join oppure hole12=keep")
    return found[1], int(found[2]), rest


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="meshclean", description="Diagnosi e riparazione di una mesh, fino ai file per la stampa o la scultura.")
    parser.add_argument("input", type=Path, help="file GLB, glTF, OBJ, STL o PLY, oppure una cartella _review da riaprire")
    parser.add_argument("--size", type=positive_mm, metavar="MM", help="lato maggiore del modello finito. Obbligatoria per la stampa")
    parser.add_argument("--target", choices=["print", "sculpt"], default="print", help="print: un file da stampare. sculpt: il modello pulito a piena risoluzione e una base a quad, in OBJ (predefinito: print)")
    parser.add_argument("--process", choices=list(MIN_THICKNESS_MM), default="resin", help="resina o filamento (predefinito: resin)")
    parser.add_argument("--min-thickness", type=positive_mm, metavar="MM", help="segnala le pareti più sottili di così (predefinito: 0,6 a resina, 1 a filamento)")
    parser.add_argument("--diagnose", action="store_true", help="solo diagnosi e rapporto, senza riparazione né altri file")
    parser.add_argument("--review", action="store_true", help="alla fine apre nel browser la pagina per rivedere i fori")
    parser.add_argument("--pictures", action="store_true", help="salva le immagini delle zone, dei fori e dei dettagli da controllare. Con una cartella _review le rifà senza ripetere la riparazione")
    parser.add_argument("--choose", type=numbered_choice, nargs="+", default=[], metavar="N=SCELTA", help="solo con una cartella _review: salva le scelte e rifà la riparazione. I numeri sono quelli delle immagini: zone3=join, split, keep o auto; hole12=keep, close o auto")
    parser.add_argument("--format", choices=["stl", "3mf"], help="formato del file da stampare (predefinito: stl)")
    parser.add_argument("--quads", type=face_count, metavar="N", help=f"numero massimo di facce della base a quad per la scultura (predefinito: {MAX_QUADS})")
    parser.add_argument("--even-quads", action="store_true", help="quad tutti della stessa grandezza, invece che più fitti dove c'è dettaglio")
    parser.add_argument("--up", choices=["y", "z"], help="asse verso l'alto nel file (predefinito: y per GLB e OBJ, z per STL e PLY)")
    parser.add_argument("--hole-limit", type=positive_mm, default=HOLE_LIMIT_MM, metavar="MM", help=f"i fori passanti fino a questo diametro sono difetti (predefinito {HOLE_LIMIT_MM:g})")
    parser.add_argument("--gap", type=positive_mm, metavar="MM", help="dove due superfici si toccano a tratti, le unisce se il vuoto è più stretto di così e le separa se è più largo (predefinito: 0,3 a resina, 0,5 a filamento)")
    parser.add_argument("--no-seams", action="store_true", help="lascia come sono le superfici che si toccano a tratti")
    parser.add_argument("--voxel", type=positive_mm, metavar="MM", help=f"esegue comunque il voxel remesh, con questo lato. Senza, si usa solo se serve, a {DEFAULT_VOXEL_MM}")
    parser.add_argument("--reduction", choices=METHODS, help="come si riducono le facce. precise: più fedele all'originale. fast: più rapido, il metodo delle versioni precedenti (predefinito: precise per la stampa, fast per la scultura)")
    amount = parser.add_mutually_exclusive_group()
    amount.add_argument("--quality", choices=list(TOLERANCE_MM["resin"]), default="standard", help="bozza, standard o dettagliato: quanto può scostarsi la superficie quando si riducono le facce (predefinito: standard)")
    amount.add_argument("--tolerance", type=positive_mm, metavar="MM", help="scostamento ammesso, al posto di --quality")
    amount.add_argument("--faces", type=face_count, metavar="N", help="numero di facce finale, al posto della tolleranza")
    amount.add_argument("--no-decimate", action="store_true", help="non riduce le facce")
    parser.add_argument("--flatten", choices=["planes", "all"], help="toglie le ondulazioni leggere: solo dalle zone piane, o anche da quelle curve (predefinito: no)")
    parser.add_argument("--flatten-limit", type=positive_mm, metavar="MM", help=f"spostamento massimo della spianatura (predefinito: {DEFAULT_FLATTEN_MM:g})")
    parser.add_argument("-o", "--output", type=Path, default=Path("out"), metavar="CARTELLA", help="cartella di uscita (predefinita: out)")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    sculpt = args.target == "sculpt"
    if args.size is None and not sculpt and not args.input.is_dir():
        parser.error("con un file serve --size: il lato maggiore del modello finito, in mm")
    if args.format and sculpt:
        parser.error("--format vale solo per la stampa: per la scultura i file sono sempre OBJ")
    if (args.quads or args.even_quads) and (not sculpt or args.no_decimate):
        parser.error("--quads e --even-quads servono solo con --target sculpt, e senza --no-decimate")
    if args.flatten_limit and not args.flatten:
        parser.error("--flatten-limit serve solo insieme a --flatten")
    if args.gap and args.no_seams:
        parser.error("--gap non serve con --no-seams")
    if args.choose and not args.input.is_dir():
        parser.error("--choose vuole una cartella _review: i numeri di zone e fori sono quelli delle sue immagini")
    try:
        if args.input.is_dir():
            folder = args.input
            if args.choose:
                choose_by_number(folder, args.choose)
                rebuild(folder)
        else:
            settings = Settings(
                input=str(args.input.resolve()), output=str(args.output), size=args.size or SCULPT_SIZE_MM, process=args.process,
                hole_limit=args.hole_limit, voxel=args.voxel, up=args.up or io.UP_AXIS.get(args.input.suffix.lower(), "y"),
                diagnose_only=args.diagnose, review=args.review or args.pictures,
                quality=args.quality, tolerance=args.tolerance, faces=args.faces or (SCULPT_FACES if sculpt else None), decimate=not args.no_decimate, reduction=args.reduction,
                flatten=args.flatten, flatten_limit=args.flatten_limit or DEFAULT_FLATTEN_MM, min_thickness=args.min_thickness,
                format=args.format or "stl", target=args.target, size_given=args.size is not None, quads=args.quads,
                even_quads=args.even_quads, seams=not args.no_seams, gap=args.gap,
            )
            folder = process(settings)
        if args.pictures:
            show_pictures(draw(folder, print))
        # Una cartella si apre nella pagina, a meno che si chieda altro.
        if args.review or (args.input.is_dir() and not args.pictures and not args.choose):
            open_review(folder, rebuild)
    except (MeshcleanError, OSError) as exc:
        print(f"\nERRORE: {exc}", file=sys.stderr)
        return 1
    except MemoryError:
        print("\nERRORE: memoria esaurita. Usa un voxel più grande, per esempio --voxel 0.4", file=sys.stderr)
        return 1
    return 0

"""Le fasi dalla diagnosi ai file per la stampa o la scultura, con rapporto e pagina."""

import copy
import importlib.util
import platform
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from meshclean.core import decimate, diagnose, export, fill, flatten, io, quad, repair, report, seam, thickness, voxel
from meshclean.core.deviation import Reference, build_tree
from meshclean.core.errors import MeshcleanError
from meshclean.core.fit import Target, dress
from meshclean.core.footing import footing
from meshclean.core.holes import describe
from meshclean.core.quadmesh import QuadMesh
from meshclean.core.topology import cross_products
from meshclean.review import data

from .show import base_warnings, diagnosis_warnings, footing_warning, hole_warnings, pieces_warning, point, show_base, show_base_step, show_closeness, show_diagnosis, show_flattening, show_footing, show_holes, show_seam, show_thickness, show_topology

# 4 volte la tolleranza "resina, standard" (0,05 mm) delle specifiche.
DEFAULT_VOXEL_MM = 0.2
# Oltre questa stima il voxel predefinito viene ingrandito, per non esaurire la memoria.
MAX_TRIANGLES = 10_000_000
# Spessore minimo stampabile in mm: punti di partenza, da tarare sulla stampante.
MIN_THICKNESS_MM = {"resin": 0.6, "filament": 1.0}
# Vuoto minimo tra due superfici in mm: dove si toccano a tratti, sotto questo si uniscono e sopra si separano. Da tarare.
MIN_GAP_MM = {"resin": 0.3, "filament": 0.5}
# Scostamento ammesso in mm: punti di partenza, da tarare sulla stampa. A filamento 0,15 mm rovinava le scritte incise 0,3 mm.
TOLERANCE_MM = {
    "resin": {"draft": 0.10, "standard": 0.05, "detailed": 0.02},
    "filament": {"draft": 0.10, "standard": 0.05, "detailed": 0.02},
}
# Per la scultura senza --size: il modello si porta a questo lato, e la tolleranza è una quota della diagonale.
SCULPT_SIZE_MM = 100.0
SCULPT_TOLERANCE = 1e-3
# Triangoli della copia da dare al quad remesh: tra i 100 e i 200 mila delle specifiche.
SCULPT_FACES = 150_000
# Quota di facce incrociate che si può lasciare: gli slicer le uniscono. Da tarare.
MAX_CROSSED_RATIO = 1e-4
# Dopo una passata qualche foro può richiedere una nuova misura.
MAX_REPAIR_PASSES = 3
SAME_POINT_MM = 1e-3
# Spostamento massimo della spianatura.
DEFAULT_FLATTEN_MM = 0.2
# Aumento della superficie sotto lo spessore minimo che merita un avviso. Meno di così è l'errore della stima.
MAX_THINNER_RATIO = 5e-4


@dataclass
class Settings:
    """Parametri di un'esecuzione, salvati con la pagina di revisione."""

    input: str
    output: str
    size: float
    process: str
    hole_limit: float
    voxel: float | None
    up: str
    diagnose_only: bool
    review: bool  # salva la cartella di revisione, per la pagina o per le immagini
    # Con un valore predefinito: mancano nelle cartelle di revisione create dalle versioni precedenti.
    quality: str = "standard"
    tolerance: float | None = None
    faces: int | None = None
    decimate: bool = True
    reduction: str | None = None  # "precise" o "fast". Senza, dipende dallo scopo
    flatten: str | None = None  # "planes" o "all"
    flatten_limit: float = DEFAULT_FLATTEN_MM
    min_thickness: float | None = None
    format: str = "stl"
    target: str = "print"  # oppure "sculpt"
    size_given: bool = True
    quads: int | None = None
    even_quads: bool = False
    seams: bool = True  # corregge le superfici che si toccano a tratti
    gap: float | None = None

    @property
    def sculpt(self) -> bool:
        return self.target == "sculpt"

    @property
    def thickness_mm(self) -> float:
        return self.min_thickness or MIN_THICKNESS_MM[self.process]

    @property
    def gap_mm(self) -> float:
        return self.gap or MIN_GAP_MM[self.process]

    @property
    def stem(self) -> str:
        return Path(self.input).stem

    @property
    def tolerance_mm(self) -> float:
        return self.tolerance or TOLERANCE_MM[self.process][self.quality]

    @property
    def method(self) -> str:
        """Per la scultura la copia leggera è solo un punto di partenza: basta il metodo veloce."""
        return self.reduction or ("fast" if self.sculpt else "precise")

    def path(self, suffix: str) -> Path:
        return Path(self.output) / f"{self.stem}_{suffix}"


class Session:
    """Avvisi, tempi e rapporto di un'esecuzione."""

    def __init__(self, settings: Settings):
        self.times = {}
        self.warnings = []
        self.report = {
            "input": settings.input,
            "system": platform.platform(),
            "parameters": {
                "target": settings.target, "size_mm": settings.size, "process": settings.process, "hole_limit_mm": settings.hole_limit,
                "diagnose_only": settings.diagnose_only,
                "tolerance_mm": settings.tolerance_mm, "faces": settings.faces, "decimate": settings.decimate,
                "reduction": settings.method, "quads": settings.quads, "even_quads": settings.even_quads,
                "flatten": settings.flatten, "flatten_limit_mm": settings.flatten_limit, "min_thickness_mm": settings.thickness_mm,
                "seams": settings.seams, "min_gap_mm": settings.gap_mm,
            },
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
        print(f"\nATTENZIONE: {text}", flush=True)

    def show_times(self) -> None:
        print("\nTempi (s)")
        for name, seconds in self.times.items():
            print(f"  {name:<24} {seconds:.2f}")


def inspect(settings: Settings, session: Session) -> tuple:
    """Legge, normalizza, scioglie gli incroci e fa la diagnosi.

    Restituisce mesh, diagnosi e zone in cui due superfici si toccano a tratti, None se non ce ne sono.
    """
    path = Path(settings.input)
    raw = session.timed("lettura", io.load, path)
    mesh, cleaning = session.timed("normalizzazione", io.normalize, raw, settings.size, settings.up)
    del raw
    if not settings.size_given:
        settings.tolerance = settings.tolerance or SCULPT_TOLERANCE * float(np.linalg.norm(np.ptp(mesh.vertices, axis=0)))
        session.report["parameters"]["tolerance_mm"] = settings.tolerance
        print(f"\nSenza --size il lato maggiore diventa {settings.size:g} mm: le misure che seguono valgono per questa grandezza.")
    low = settings.thickness_mm
    before = session.timed("diagnosi", diagnose.inspect, mesh, low)
    if before["holes"]:
        # Si fa subito: su una superficie aperta non si contano i fori passanti né si misura il volume.
        found = {key: before[key] for key in ("holes", "boundary_edges", "largest_holes")}
        mesh, filled = session.timed("buchi", fill.fill_holes, mesh)
        before = {**session.timed("diagnosi, chiusa", diagnose.inspect, mesh, low), "opened": {**found, **filled}}
    bad = len(before["crossed_faces"]) + len(before["flat_faces"])
    # Si fa prima di misurare i fori: gli incroci ne falsano l'elenco.
    if before["through_holes"] is not None and bad + before["pinched_vertices"]:
        few = bad <= repair.MAX_UNTANGLED
        faces = [before[key] if few else before[key][:0] for key in ("crossed_faces", "flat_faces")]
        mesh, before["untangled"] = session.timed("incroci", repair.untangle, mesh, *faces)
        if not few:  # solo i vertici strozzati: per il resto serve il voxel
            before["untangled"]["spots_failed"] = bad
    choices = settings.path("choices.json")
    known, known_zones = data.load_choices(choices, settings.size)
    before.update(session.timed("fori passanti", diagnose.through_holes, mesh, before, settings.hole_limit, known))
    applied = data.mark_choices(before["through_hole_list"])
    seams = find_contacts(settings, session, mesh) if settings.seams and before["through_holes"] is not None else None
    zones = seams.zones if seams else []
    before["seams"] = {"gap_mm": settings.gap_mm, "zones": zones}
    applied_zones = data.mark_zone_choices(zones, known_zones) if settings.seams else len(known_zones)
    diagnose.set_verdict(before)
    session.report.update(normalization=cleaning, diagnosis=before)
    show_diagnosis(before, cleaning)
    if applied + applied_zones:
        print(f"\nRiprese {applied + applied_zones} scelte da {choices}")
    if applied < len(known):
        session.warn(f"{len(known) - applied} scelte salvate non corrispondono a nessun foro di questo modello.")
    if applied_zones < len(known_zones):
        session.warn(f"{len(known_zones) - applied_zones} scelte salvate non corrispondono a nessuna zona in cui due superfici si toccano a tratti.")
    for warning in diagnosis_warnings(before):
        session.warn(warning)
    return mesh, before, seams


def find_contacts(settings: Settings, session: Session, mesh) -> seam.Seams | None:
    """Zone da correggere in cui due superfici si toccano a tratti. None se non ce ne sono."""
    if importlib.util.find_spec("manifold3d") is None:
        session.warn("manca il pacchetto manifold3d: le superfici che si toccano a tratti restano come sono. Il README spiega come aggiornare l'ambiente.")
        return None
    from meshclean.core import seam_fix

    print("\nCerco le superfici che si toccano a tratti...", flush=True)
    seams = session.timed("superfici a contatto", seam.find_seams, mesh, settings.gap_mm)
    try:
        return seams and session.timed("zone da correggere", seam_fix.with_flaws, mesh, seams)
    except seam_fix.ManifoldError as exc:
        session.warn(f"le superfici che si toccano a tratti restano come sono: {exc}.")
        return None


def fix_contacts(settings: Settings, session: Session, mesh, before: dict, seams: seam.Seams) -> tuple:
    """Unisce o separa le superfici che si toccano a tratti. Restituisce la mesh e i suoi controlli, con i fori misurati di nuovo."""
    from meshclean.core import seam_fix

    print("\nCorreggo le superfici che si toccano a tratti...", flush=True)
    holes = before["through_hole_list"]
    kept = [hole for hole in holes if hole.get("chosen") and not hole["defect"]]
    try:
        result, found = session.timed("unione e separazione", seam_fix.fix_seams, mesh, seams, kept, show_seam)
    except seam_fix.ManifoldError as exc:
        session.warn(f"le superfici che si toccano a tratti restano come sono: {exc}.")
        return mesh, before
    zones = [{**zone, **outcome} for zone, outcome in zip(seams.zones, found)]
    session.report["seams"] = summary = {"zones": zones, "zones_fixed": sum(zone["done"] for zone in zones)}
    if not summary["zones_fixed"]:
        print("  nessuna zona da cambiare")
        return mesh, before
    after = session.timed("controllo delle zone", diagnose.inspect, result, None)
    if len(after["crossed_faces"]) + len(after["flat_faces"]) and after["through_holes"] is not None:
        result, summary["untangled"] = session.timed("incroci delle zone", repair.untangle, result, after["crossed_faces"], after["flat_faces"])
        after = session.timed("secondo controllo delle zone", diagnose.inspect, result, None)
    if after["through_holes"] is None or after["self_intersecting_faces"] > max(before["self_intersecting_faces"], MAX_CROSSED_RATIO * after["triangles"]):
        session.warn("la correzione delle superfici che si toccano a tratti ha creato altri difetti: restano come sono.")
        summary["discarded"] = True
        return mesh, before
    known = [{key: hole[key] for key in ("center_mm", "diameter_mm", "defect")} for hole in holes]
    after.update(session.timed("fori dopo le zone", diagnose.through_holes, result, after, settings.hole_limit, known))
    same = set()
    for hole in after["through_hole_list"]:
        if (index := hole.pop("known", None)) is not None:
            same.add(index)
            if holes[index].get("chosen"):
                hole["chosen"] = True
    # Un foro largo sparito era tra due superfici che si toccavano a tratti: di solito è giusto, ma va guardato.
    gone = [hole for index, hole in enumerate(holes) if index not in same and not hole["defect"]]
    summary.update(
        holes_before=before["through_holes"], holes_after=after["through_holes"], components_before=before["components"], components_after=after["components"],
        wide_holes_gone=[{key: hole[key] for key in ("diameter_mm", "center_mm", "axis")} for hole in gone],
    )
    after["fixed_seams"] = zones
    print(f"  zone corrette {summary['zones_fixed']} su {len(zones)}: i fori passanti passano da {before['through_holes']} a {after['through_holes']}")
    if gone:
        listed = ", ".join(point(hole["center_mm"]) for hole in sorted(gone, key=lambda hole: -hole["diameter_mm"])[:3])
        session.warn(
            f"{len(gone)} fori più larghi di {settings.hole_limit:g} mm non ci sono più, perché stavano tra superfici che si toccano a tratti. "
            f"I più larghi erano in {listed}. Se ne vuoi tenere uno, scegli «Tieni» nella pagina di revisione."
        )
    if after["components"] > before["components"]:
        session.warn(f"dopo la correzione delle superfici i pezzi separati passano da {before['components']} a {after['components']}.")
    return result, after


def close_chosen(mesh, before: dict, limit_mm: float) -> tuple:
    """Chiude i fori da chiudere. Restituisce la mesh, i fori rimasti e quelli chiusi."""
    holes = [dict(hole) for hole in before["through_hole_list"]]
    done = []
    for _ in range(MAX_REPAIR_PASSES):
        mesh, closed, failed, lost = repair.close_holes(mesh, holes)
        done += [holes[index] for index in closed]
        for index in failed:
            holes[index]["failed"] = True
        if not lost:
            break
        # Si cercano di nuovo solo gli anelli interrotti o deviati dalle facce nuove.
        for index in set(range(len(holes))) - set(closed):
            old, now = holes[index]["loop"], mesh.vertices[holes[index]["loop_index"]]
            # Le coordinate salvate per la pagina sono arrotondate: il confronto non può essere esatto.
            if index in lost or len(old) != len(now) or not np.allclose(old, now, rtol=0, atol=SAME_POINT_MM):
                del holes[index]["loop_index"]
        info = diagnose.topology(mesh)
        known = [hole for index, hole in enumerate(holes) if index not in closed]
        holes = diagnose.through_holes(mesh, info, limit_mm, known)["through_hole_list"]
        for hole in holes:
            hole.pop("known", None)
        closed = []
    left = [hole for index, hole in enumerate(holes) if index not in closed]
    for hole in left:
        hole["loop"] = np.asarray(mesh.vertices)[hole["loop_index"]]
        hole["new"] = False
    return mesh, left, done


def fix_holes(settings: Settings, session: Session, mesh, before: dict) -> tuple:
    """Riparazione locale e controllo del risultato."""
    chosen = sum(hole["defect"] for hole in before["through_hole_list"])
    if chosen:
        print(f"\nChiudo {chosen} fori passanti...", flush=True)
    result, left, closed = session.timed("riparazione", close_chosen, mesh, before, settings.hole_limit)
    after = session.timed("controllo finale", diagnose.inspect, result, None)
    # Un guscio tutto dentro il solido non cambia la forma: toglierlo equivale a fonderlo.
    # Può essere una briciola che stava dentro un tunnel appena riempito.
    swallowed = after["inner_shells"] if after["self_intersecting_faces"] == 0 else 0
    if swallowed:
        result, left = repair.drop_faces(result, left, after["inner_faces"])
        after = session.timed("secondo controllo", diagnose.inspect, result, None)
        print(f"  tolti {swallowed} gusci dentro il solido")
    unmeasured = (after["through_holes"] or 0) - len(left)
    after.update(
        through_hole_limit_mm=settings.hole_limit, through_hole_list=left, unmeasured_through_holes=max(0, unmeasured),
        through_holes_reliable=before["through_holes_reliable"] and unmeasured >= 0,
        small_through_holes=sum(hole["small"] for hole in left), hole_frame=None,
        closed_holes=[{key: hole[key] for key in ("diameter_mm", "center_mm", "axis")} for hole in closed],
    )
    diagnose.set_verdict(after)
    failed = sum(hole.get("failed", False) for hole in left)
    session.report["repair"] = {"holes_closed": len(closed), "holes_failed": failed, "inner_shells_removed": swallowed}
    print(f"  chiusi {len(closed)}" + (f", non riusciti {failed}" if failed else ""))
    if failed:
        session.warn(f"{failed} fori non si chiudono senza creare altri difetti: restano aperti. Li trovi nella pagina di revisione.")
    return result, after


def voxel_reasons(info: dict) -> list[str]:
    """Difetti che la riparazione locale non sa sistemare. Elenco vuoto: il voxel remesh non serve."""
    crossed = info["self_intersecting_faces"]
    checks = [
        (info["holes"], "la superficie è aperta"),
        (info["non_manifold_edges"], "ci sono spigoli non-manifold"),
        (info["non_orientable_shells"], "ci sono gusci senza un dentro e un fuori"),
        (info["inner_shells"], "ci sono gusci dentro un altro solido"),
        (crossed > MAX_CROSSED_RATIO * info["triangles"], f"restano {crossed} facce incrociate"),
    ]
    return [text for found, text in checks if found]


def remesh(settings: Settings, session: Session, mesh, before: dict, source, original: dict) -> tuple:
    """Voxel remesh di mesh. source e original servono a riconoscere i fori creati dal voxel."""
    size = settings.voxel or DEFAULT_VOXEL_MM
    estimate = voxel.estimate_triangles(before["area_mm2"], size)
    if estimate > MAX_TRIANGLES:
        if settings.voxel:
            session.warn(f"con questo voxel sono previsti circa {estimate / 1e6:.0f} milioni di triangoli.")
        else:
            size = voxel.voxel_for_triangles(before["area_mm2"], MAX_TRIANGLES)
            session.warn(f"voxel ingrandito da {DEFAULT_VOXEL_MM} a {size:.3f} mm per contenere la memoria.")
    session.report["parameters"]["voxel_mm"] = size
    print(f"\nVoxel remesh a {size:.3f} mm...", flush=True)
    result, metrics = session.timed("voxel remesh", voxel.voxel_remesh, mesh, size)
    after = session.timed("controllo del voxel", diagnose.topology, result)
    after.update(session.timed("fori del risultato", diagnose.through_holes, result, after, settings.hole_limit))
    session.timed("confronto dei fori", diagnose.mark_new_holes, source, original, after, size)
    session.report["voxel"] = metrics
    after.update({key: before.get(key, []) for key in ("closed_holes", "fixed_seams")})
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
    listed = after["through_hole_list"]
    # Senza i fori dell'originale non c'è un termine di paragone.
    if original["through_holes"] is not None and (new := sum(hole["new"] for hole in listed)):
        session.warn(f"{new} fori del risultato non c'erano nell'originale: il voxel remesh li crea quando fonde superfici vicine.")
    for warning in hole_warnings(after):
        session.warn(warning)
    return result, after


def smooth(settings: Settings, session: Session, mesh, info: dict) -> tuple:
    """Spianatura: restituisce la mesh spianata, i controlli aggiornati e gli spostamenti."""
    limit, curves = settings.flatten_limit, settings.flatten == "all"
    print(f"\nSpianatura delle zone piane{' e curve' if curves else ''}, entro {limit:g} mm...", flush=True)
    found = session.timed("spianatura", flatten.flatten, mesh, limit, curves)
    session.report["flattening"] = metrics = found.metrics
    vertices = diagnose.as_arrays(found.mesh)[0]
    # La topologia non cambia. I fori si misurano sugli stessi anelli.
    holes = [{**hole, **describe(vertices[hole["loop_index"]]), "loop": vertices[hole["loop_index"]]} for hole in info["through_hole_list"]]
    changes = [abs(new["diameter_mm"] - old["diameter_mm"]) for new, old in zip(holes, info["through_hole_list"])]
    metrics["holes_max_change_mm"] = max(changes, default=0.0)
    info = {**info, **found.crossings, "through_hole_list": holes, "size_mm": np.ptp(vertices, axis=0).tolist()}
    if "defects" in info:
        diagnose.set_verdict(info)
    show_flattening(metrics)
    path = settings.path("flatten.ply")
    session.timed("mappa a colori", io.save_colored_ply, found.mesh, found.shift, limit / 2, path)
    print(f"  mappa degli spostamenti in {path.resolve()}")
    return found.mesh, info, found


def check_thickness(settings: Settings, session: Session, mesh, info: dict, changed: bool) -> dict:
    """Spessori del risultato, prima di ridurre le facce. Avvisa se sono peggiorati."""
    before = session.report["diagnosis"]["thickness"]
    if not changed:
        return {**info, "thickness": before}
    vertices, faces = diagnose.as_arrays(mesh)
    after = session.timed(
        "spessori", lambda: thickness.measure(vertices, faces, cross_products(vertices, faces), build_tree(vertices, faces), settings.thickness_mm)
    )
    ratios = [found["thin_area_ratio"] for found in (before, after)]
    if ratios[1] > ratios[0] + MAX_THINNER_RATIO:
        session.warn(f"ora è sotto {settings.thickness_mm:g} mm il {ratios[1]:.2%} della superficie, prima il {ratios[0]:.2%}.")
    return {**info, "thickness": after}


def show_trial(trial: dict) -> None:
    outcome = f"scartato: {trial['rejected']}" if trial["rejected"] else "va bene"
    spots = f", {trial['protected_spots']} zone protette" if trial["protected_spots"] else ""
    print(f"  {trial['triangles']:>9} facce  99% entro {trial['p99_mm']:.4f} mm, massimo {trial['max_mm']:.3f}  {outcome}{spots}", flush=True)


def lighten(settings: Settings, session: Session, mesh, info: dict, reference: Reference, repaired=None) -> tuple:
    """Riduce le facce entro la tolleranza. repaired è la mesh entrata nel voxel remesh, se è servito.

    Il confronto è con la mesh riparata: fuori dalle zone ricostruite, da escludere, è quella originale.
    Se è stata spianata, la tolleranza vale rispetto alla mesh spianata.
    """
    tolerance = settings.tolerance_mm
    goal = f"a {settings.faces} facce" if settings.faces else f"entro {tolerance:g} mm"
    print(f"\n{'Copia leggera' if settings.sculpt else 'Decimazione'} {goal}, metodo {settings.method}...", flush=True)
    light, checks, deviation, trials = session.timed(
        "decimazione", decimate.decimate, mesh, info, reference, tolerance, settings.faces, show_trial, settings.method
    )
    method = trials[-1]["method"] if trials else settings.method
    if method != settings.method:
        print(f"  con {settings.method} non si riesce: ho usato {method}")
    session.report["decimation"] = metrics = {
        "method": method, "tolerance_mm": tolerance, "triangles_before": len(mesh.faces), "triangles_after": len(mesh.faces if light is None else light.faces),
        "deviation": deviation, "trials": trials,
    }
    if light is None:
        if trials and settings.faces:
            session.warn(f"{settings.faces} facce sono troppo poche per conservare la forma: il file resta con tutte le facce. Prova un numero più alto.")
        elif trials:
            session.warn("nessuna riduzione rispetta la tolleranza e conserva la forma: il file resta con tutte le facce.")
        else:
            print("  la mesh è già leggera: resta com'è")
    else:
        # Fori, gusci e spessori restano quelli misurati sulla mesh densa: il loro numero è stato ricontrollato.
        info = {**info, **checks}
        if "defects" in info:
            diagnose.set_verdict(info)
        print(f"  tengo {len(light.faces)} facce su {len(mesh.faces)}")
        if deviation["p99_mm"] > tolerance and not settings.sculpt:
            session.warn(f"con {len(light.faces)} facce lo scostamento è {deviation['p99_mm']:.3f} mm, oltre la tolleranza di {tolerance:g} mm.")
    if repaired is not None:
        # Per la scultura la tolleranza riguarda il riferimento denso, non la copia leggera.
        final = mesh if light is None or settings.sculpt else light
        total = session.timed("scostamento totale", lambda: Reference(repaired, only_outside=True).compare(final))
        metrics["deviation_from_original"] = total
        included = "voxel e spianatura compresi" if settings.flatten else "voxel compreso"
        print(f"  dall'originale, {included}: 99% entro {total['p99_mm']:.3f} mm, massimo {total['max_mm']:.2f}")
        # Lo spostamento della spianatura è voluto: si aggiunge a quello ammesso.
        allowed = tolerance + (session.report["flattening"]["p99_mm"] if settings.flatten else 0)
        if total["p99_mm"] > allowed:
            session.warn(f"lo scostamento dall'originale è {total['p99_mm']:.3f} mm, oltre i {allowed:.3g} mm ammessi: per ridurlo serve un voxel più piccolo.")
    return (mesh if light is None else light), info


def make_base(settings: Settings, session: Session, light, info: dict, reference: Reference) -> tuple | None:
    """Base a quad dalla copia leggera, e la stessa con tutto il dettaglio. None se non riesce: restano gli altri file."""
    print("\nBase a quad...", flush=True)
    target = Target(reference)
    try:
        base, metrics = session.timed("base a quad", quad.make_base, light, target, settings.quads, settings.even_quads, show_base_step)
    except quad.QuadError as exc:
        session.report["quads"] = {"error": str(exc)}
        session.warn(f"la base a quad non è stata fatta: {exc}. Puoi farla in Blender dalla copia leggera, come spiega il README.")
        return None
    session.report["quads"] = metrics
    show_base(metrics, info)
    for warning in base_warnings(metrics):
        session.warn(warning)
    print("\nBase con il dettaglio...", flush=True)
    detailed = session.timed("base con il dettaglio", dress, base, target)
    session.report["detailed"] = quad.check(detailed, target)
    print(f"  quad                   {len(detailed.quads)}, quattro per ognuno della base")
    show_closeness(session.report["detailed"])
    return base, detailed


@dataclass
class Built:
    """Risultato: mesh e controlli, più ciò che serve per le viste della pagina."""

    mesh: object
    info: dict
    title: str
    dense: object  # il risultato prima di ridurre le facce
    flattened: object  # la spianatura, se richiesta
    base: object = None  # la base a quad per la scultura


def build(settings: Settings, session: Session, mesh, before: dict, seams: seam.Seams | None) -> Built:
    """Dalla diagnosi ai file per la stampa o la scultura."""
    result, after, flattened = mesh, before, None
    if seams:
        result, after = fix_contacts(settings, session, mesh, before, seams)
    if before["through_holes"] is not None:
        zones = after.get("fixed_seams", [])
        result, after = fix_holes(settings, session, result, after)
        after["fixed_seams"] = zones
    reasons = voxel_reasons(after)
    remade = bool(settings.voxel or reasons)
    repaired = result if remade else None
    if remade:
        if not settings.voxel:
            print(f"\nServe il voxel remesh: {'; '.join(reasons)}.")
        result, after = remesh(settings, session, repaired, after, mesh, before)
    else:
        print("\nIl voxel remesh non serve: la superficie resta quella originale, tranne nelle zone riparate.")
    if settings.flatten:
        result, after, flattened = smooth(settings, session, result, after)
    dense = result
    changed = remade or flattened or session.report.get("repair", {}).get("holes_closed") or after.get("fixed_seams")
    after = check_thickness(settings, session, dense, after, bool(changed))
    if settings.decimate:
        reference = session.timed("riferimento", Reference, dense)
        result, after = lighten(settings, session, dense, after, reference, repaired)
    if not remade:
        show_topology("Copia leggera" if settings.sculpt and settings.decimate else "Risultato", after)
        print(f"  facce incrociate       {after['self_intersecting_faces']}")
    else:
        print("\nSpessori del risultato")
    show_thickness(after["thickness"])
    if not settings.sculpt:
        after["base"] = footing(*diagnose.as_arrays(result))
        show_footing(after["base"])
    if not remade:
        show_holes(after)
        if after["self_intersecting_faces"]:
            advice = "in quei punti il quad remesh può riuscire male" if settings.sculpt else "di solito lo slicer le unisce, controlla l'anteprima"
            session.warn(f"restano {after['self_intersecting_faces']} facce incrociate: {advice}.")
        for warning in hole_warnings(after):
            session.warn(warning)
    if not settings.sculpt:
        found = [pieces_warning(after)]
        # A resina il pezzo di solito sta sollevato sui supporti.
        if settings.process == "filament":
            found.append(footing_warning(after["base"], settings.flatten))
        for warning in filter(None, found):
            session.warn(warning)
    session.report["result"] = after
    base = detailed = None
    if settings.sculpt:
        if settings.decimate:
            base, detailed = make_base(settings, session, result, after, reference) or (None, None)
        write(settings, session, "output", dense, "reference.obj")
        if settings.decimate:
            write(settings, session, "light_copy", result, "light.obj")
        if base:
            write(settings, session, "quad_base", base, "quads.obj")
            write(settings, session, "quad_detailed", detailed, "detailed.obj")
    else:
        write(settings, session, "output", result, f"{'voxel' if remade else 'repaired'}.{settings.format}")
    return Built(result, after, "Dopo il voxel" if remade else "Dopo la riparazione", dense, flattened, base)


def write(settings: Settings, session: Session, key: str, mesh, suffix: str) -> None:
    """Scrive un risultato e ne segna il percorso nel rapporto."""
    path = settings.path(suffix)
    quads = isinstance(mesh, QuadMesh)
    faces = mesh.quads if quads else mesh.faces
    save = (lambda: export.write_obj(mesh.vertices, faces, path)) if quads else (lambda: export.save_mesh(mesh, path))
    session.timed(f"scrittura, {suffix}", save)
    session.report[key] = str(path.resolve())
    print(f"\nScritto {path.resolve()} ({len(faces)} {'quad' if quads else 'triangoli'}, {path.stat().st_size / 1e6:.1f} MB)")


def thin_view(settings: Settings, session: Session, folder: Path, mesh, info: dict) -> list[dict]:
    """Vista degli spessori, solo se c'è qualche zona sottile."""
    if not info["thickness"].get("thin_zones"):
        return []
    missing = session.timed("pagina, spessori", thickness.at_vertices, mesh, settings.thickness_mm)
    return [data.save_thin(folder, mesh, missing, info["thickness"])]


def save_result(settings: Settings, session: Session, scene: dict, before: dict, built: Built) -> None:
    folder = settings.path("review")
    views = [scene["views"][0]]
    if found := built.flattened:
        views.append(session.timed("pagina, spianatura", data.save_shifts, folder, found.mesh, found.shift, found.metrics))
    views += thin_view(settings, session, folder, built.dense, built.info)
    views.append(session.timed("pagina, risultato", data.save_view, folder, "result", built.title, built.mesh, built.info))
    if built.base:
        views.append(session.timed("pagina, base a quad", data.save_base, folder, built.base, session.report["quads"]))
    scene["views"] = views
    scene["applied"], scene["applied_zones"] = data.applied_choices({"holes": before["through_hole_list"], "zones": before["seams"]["zones"]})
    scene["noise_mm"] = noise_mm(session.report)
    data.save_scene(folder, scene)


def noise_mm(found: dict) -> float:
    """Di quanto il risultato può scostarsi dall'originale anche dove nessuno ha riparato nulla."""
    light, none = found.get("decimation", {}), {"p99_mm": 0.0, "max_mm": 0.0}
    flattened = found.get("flattening", none)["max_mm"]
    if total := light.get("deviation_from_original"):  # comprende già voxel e spianatura
        return max(total["p99_mm"], flattened)
    # Senza una misura, per il voxel si conta metà del suo lato.
    return (light.get("deviation") or none)["p99_mm"] + flattened + found.get("voxel", {"voxel_mm": 0.0})["voxel_mm"] / 2


def save_report(settings: Settings, session: Session) -> None:
    path = settings.path("report.json")
    report.save_report(session.report, path)
    print(f"\nRapporto {path.resolve()}")


def process(settings: Settings) -> Path | None:
    """Esecuzione completa. Restituisce la cartella di revisione, se richiesta."""
    session = Session(settings)
    mesh, before, seams = inspect(settings, session)
    folder = settings.path("review") if settings.review else None
    try:
        if folder:
            views = [session.timed("pagina, originale", data.save_view, folder, "original", "Originale", mesh, before)]
            if settings.diagnose_only:
                views += thin_view(settings, session, folder, mesh, before)
            scene = {"model": Path(settings.input).name, "size_mm": settings.size, "choices": settings.path("choices.json").name,
                     "views": views, "applied": None}
            data.save_scene(folder, scene)
            data.save_job(folder, asdict(settings), session.report, before["hole_frame"])
            data.save_seams(folder, seams)
        if not settings.diagnose_only:
            built = build(settings, session, mesh, before, seams)
            if folder:
                save_result(settings, session, scene, before, built)
    except MeshcleanError as exc:
        session.report["error"] = str(exc)
        raise
    finally:
        # La diagnosi serve soprattutto quando il resto fallisce.
        save_report(settings, session)
    session.show_times()
    return folder


def rebuild(folder: Path) -> None:
    """Rifà riparazione e risultati con le scelte attuali, dai dati della pagina di revisione."""
    folder = Path(folder)
    saved, original, frame = data.load_job(folder)
    # La cartella può essere stata spostata: i risultati vanno accanto a lei.
    settings = Settings(**{**saved, "output": str(folder.parent), "diagnose_only": False, "review": True})
    scene = data.load_scene(folder)
    mesh, holes = data.load_view(folder, scene["views"][0])
    session = Session(settings)
    before = copy.deepcopy(original["diagnosis"])
    zones = scene["views"][0].get("zones", [])
    before.update(through_hole_list=holes, hole_frame=frame, seams={"gap_mm": settings.gap_mm, "zones": zones})
    diagnose.set_verdict(before)
    session.report.update(normalization=original["normalization"], diagnosis=before)
    try:
        save_result(settings, session, scene, before, build(settings, session, mesh, before, data.load_seams(folder, zones)))
    except MeshcleanError as exc:
        session.report["error"] = str(exc)
        raise
    finally:
        save_report(settings, session)
    session.show_times()

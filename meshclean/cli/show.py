"""Testi della riga di comando."""

import json
from pathlib import Path

from meshclean.core.footing import ENOUGH

MAX_SHOWN_WIDE_HOLES = 10
MAX_SHOWN_BENT = 5
MAX_SHOWN_FILLED = 5
MAX_SHOWN_THIN = 5
MAX_SHOWN_SHEETS = 3
MAX_SHOWN_SEAMS = 10
MAX_SHOWN_PIECES = 3
# Parte di una zona ferma attorno ai fori da tenere che merita di essere detta.
MIN_BLOCKED = 0.05
# Se le facce sotto il modello sono meno di così, in mm2, non è una base: il modello va comunque sui supporti.
MIN_BASE_MM2 = 50
CHOICE_NAMES = {"keep": "lasciare com'è", "join": "unire", "split": "separare"}
# Un buco è ampio se il suo tappo supera questa quota della superficie.
MIN_WIDE_CAP = 1e-3
# Parte di modello che la base a quad può non raggiungere senza un avviso.
MAX_LOST_RATIO = 5e-3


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
    print(f"  buchi                  {info.get('opened', info)['holes']}")
    print(f"  spigoli non-manifold   {info['non_manifold_edges']}")
    print(f"  vertici strozzati      {info['pinched_vertices']}")
    print(f"  fori passanti          {'non calcolabili' if through is None else through}")


def show_holes(info: dict) -> None:
    listed = info["through_hole_list"]
    if listed:
        print(f"\nFori passanti: {info['small_through_holes']} fino a {info['through_hole_limit_mm']:g} mm, {len(listed) - info['small_through_holes']} più larghi")
        print("  diametro  larghezza  materiale  posizione (mm)")
        shown = info["small_through_holes"] + MAX_SHOWN_WIDE_HOLES
        for hole in listed[:shown]:
            notes = []
            if hole.get("failed"):
                notes.append("non chiuso")
            elif "new" in hole:
                notes.append("nuovo" if hole["new"] else "già nell'originale")
            elif hole["defect"] or hole.get("chosen"):
                notes.append("da chiudere" if hole["defect"] else "da tenere")
            if hole.get("chosen"):
                notes.append("scelto da te")
            wall = "-" if hole["wall_mm"] is None else f"{hole['wall_mm']:.2f}"
            print(f"  {hole['diameter_mm']:8.2f}  {hole['width_mm']:9.2f}  {wall:>9}  {point(hole['center_mm'])}  {', '.join(notes)}".rstrip())
        if len(listed) > shown:
            print(f"  ... altri {len(listed) - shown} più larghi, nel rapporto")


def show_thickness(thickness: dict) -> None:
    if thickness["min_mm"] is None:
        return
    print(f"  spessore (mm)          mediano {thickness['median_mm']:.2f}, 1% più sottile sotto {thickness['p1_mm']:.2f}")
    zones = thickness.get("thin_zones", [])
    if not zones:
        print(f"  sotto {thickness['limit_mm']:g} mm            nessuna zona")
        return
    print(f"  sotto {thickness['limit_mm']:g} mm            {'1 zona' if len(zones) == 1 else f'{len(zones)} zone'}, {thickness['thin_area_ratio']:.2%} della superficie")
    for zone in zones[:MAX_SHOWN_THIN]:
        print(f"    {zone['area_mm2']:6.1f} mm2 in {point(zone['center_mm'])}: spessore da {zone['thickness_mm']:.2f} mm")


def seam_note(zone: dict) -> str:
    """Che cosa va guardato in una zona, o che cosa ha scelto l'utente."""
    if zone["choice"] != "auto":
        return f"scelto da te: {CHOICE_NAMES[zone['choice']]}"
    if zone["held"]:
        return f"da guardare: per separarle si taglierebbero {zone['split_mm2']:.1f} mm2 di attacchi, il programma non lo fa da solo"
    return "" if zone["sure"] else "da guardare"


def show_seams(info: dict) -> None:
    """Le zone in cui due superfici si toccano a tratti."""
    if not (zones := info["zones"]):
        return
    print(f"\nSuperfici che si toccano a tratti: {'1 zona' if len(zones) == 1 else f'{len(zones)} zone'}, con un vuoto minimo di {info['gap_mm']:g} mm")
    print("  zona   mm2  fori attorno  posizione (mm)")
    for zone in zones[:MAX_SHOWN_SEAMS]:
        print(f"  {zone['number']:4}  {zone['area_mm2']:4.0f}  {zone['holes']:12}  {point(zone['center_mm'])}  {seam_note(zone)}".rstrip())
    if len(zones) > MAX_SHOWN_SEAMS:
        print(f"  ... altre {len(zones) - MAX_SHOWN_SEAMS} più piccole, nel rapporto")


def show_pictures(folder: Path) -> None:
    """Che cosa c'è nella cartella delle immagini."""
    found = json.loads((folder / "pictures.json").read_text(encoding="utf-8"))
    print(f"\nImmagini in {folder.resolve()}")
    print(f"  zone da guardare       {len(found['zones'])}" + (f", altre {found['zones_not_pictured']} sicure senza immagine" if found["zones_not_pictured"] else ""))
    print(f"  fori                   {len(found['holes'])}" + (f", altri {found['holes_not_pictured']} senza immagine" if found["holes_not_pictured"] else ""))
    if found["holes_gone_with_zones"]:
        print(f"                         altri {found['holes_gone_with_zones']}, piccoli, non ci sono più dopo la correzione delle zone")
    if not found["up_to_date"]:
        print("  Qualche scelta è cambiata dopo l'ultima riparazione: il risultato nelle immagini è quello di prima.")


def show_seam(number: int, result: dict) -> None:
    """Com'è andata la correzione di una zona."""
    if result["done"]:
        about = f"fori {result['holes_before']} -> {result['holes_after']}, aggiunti {result['added_mm3']:.2f} mm3, tolti {result['removed_mm3']:.2f}"
    else:
        about = f"non riuscita: {result['error']}" if result.get("error") else "resta com'è"
    if result["blocked"] > MIN_BLOCKED:
        about += f", ferma per il {result['blocked']:.0%} attorno ai fori da tenere"
    print(f"  zona {number:3}  {about}", flush=True)


def show_diagnosis(info: dict, cleaning: dict) -> None:
    show_topology("Originale", info)
    print(f"  cavità interne         {info['cavities']}")
    print(f"  gusci dentro il solido {info['inner_shells']}")
    print(f"  facce incrociate       {info['self_intersecting_faces']}")
    print(f"  facce degeneri         {info['degenerate_faces']}")
    if fixed := info.get("untangled"):
        print(f"  sistemati              {fixed['spots']} punti con facce incrociate o degeneri, {fixed['pinches_split']} vertici strozzati")
        print(f"                         spostamento massimo {fixed['max_shift_mm']:.3f} mm, non riusciti {fixed['spots_failed']}")
    show_thickness(info["thickness"])
    if opened := info.get("opened"):
        print(f"  buchi chiusi           {len(opened['filled'])}, frammenti aperti tolti {opened['scraps_removed']}")
        for hole in opened["filled"][:MAX_SHOWN_FILLED]:
            print(f"    perimetro {hole['perimeter_mm']:.2f} mm in {point(hole['center_mm'])}")
    show_holes(info)
    show_seams(info["seams"])
    print("\nPulizia iniziale")
    print(f"  vertici saldati        {cleaning['vertices_before_weld']} -> {cleaning['vertices_after_weld']}")
    print(f"  facce eliminate        {cleaning['collapsed_faces_removed']} collassate, {cleaning['duplicate_faces_removed']} doppie")
    print(f"  facce raddrizzate      {cleaning['flipped_faces']}")
    if info["healthy"]:
        print("\nEsito: mesh chiusa e sana.")
    else:
        print("\nEsito: mesh da riparare.")
        for defect in info["defects"]:
            print(f"  - {defect}")


def show_flattening(metrics: dict) -> None:
    if not metrics["planes"]:
        print("  zone piane             nessuna abbastanza ampia")
    else:
        print(f"  zone piane             {metrics['planes']}, il {metrics['planes_area_ratio']:.0%} della superficie, {metrics['planes_levelled']} messe in orizzontale")
        rest = ". Il resto sono soprattutto rilievi lasciati interi" if metrics["on_plane_after_ratio"] < 0.9995 else ""
        print(f"  sul piano              il {metrics['on_plane_before_ratio']:.1%} di quelle zone prima, il {metrics['on_plane_after_ratio']:.1%} dopo{rest}")
    print(f"  spostamento (mm)       medio {metrics['mean_mm']:.4f}, 99% entro {metrics['p99_mm']:.3f}, massimo {metrics['max_mm']:.3f}")
    if metrics["holes_max_change_mm"] >= 0.005:
        print(f"  fori passanti          il diametro cambia al massimo di {metrics['holes_max_change_mm']:.2f} mm")
    if bent := metrics["bent_planes"]:
        print(f"  zone quasi piane       {len(bent)}, lasciate com'erano perché servirebbe più del limite:")
        for plane in bent[:MAX_SHOWN_BENT]:
            print(f"    {plane['area_mm2'] / 100:6.1f} cm2 in {point(plane['center_mm'])}: circa {plane['needed_mm']:.2f} mm")


def show_base_step(step: dict) -> None:
    """Avanzamento della base a quad: i reticoli di partenza, quello scelto che si infittisce, il confronto dei fori."""
    if step.get("healing"):
        about = "confronto di pezzi e fori con il modello"
    elif "bent_ratio" in step:
        about = f"normali fuori posto sul {step['bent_ratio']:.1%} del modello"
    else:
        holes = "non si possono contare" if step["through_holes"] is None else step["through_holes"]
        about = f"reticolo di partenza: componenti {step['components']}, fori passanti {holes}"
    print(f"  {step['quads']:>9} quad   {about}", flush=True)


def show_base(info: dict, model: dict) -> None:
    """model: i controlli sul modello da cui viene la base."""
    small, large = info["side_range_mm"]
    print(f"  quad                   {info['quads']}" + (", il massimo ammesso: con --quads e un numero più alto si seguono altri dettagli" if info.get("limited") else ""))
    print(f"  lato dei quad (mm)     in media {info['side_mm']:.2f}, quasi tutti tra {small:.2f} e {large:.2f}")
    print(f"  vertici regolari       {info['regular_vertices_ratio']:.1%}, cioè con 4 quad attorno")
    for name, key in (("componenti", "components"), ("fori passanti", "through_holes")):
        found, wanted, note = info[key], model[key], ""
        if found is None:  # si contano solo su una superficie chiusa
            found = "non si possono contare"
        elif wanted is not None and found < wanted:
            note = f", nel modello {wanted}: i più piccoli di un quad si perdono"
        elif wanted is not None and found > wanted:
            note = f", nel modello {wanted}: dove due pareti sono vicine il reticolo può unirle o spezzarle"
        print(f"  {name:<22} {found}{note}")
    if info.get("patches"):
        print(f"  zone rifatte           {info['patches']}, dal modello: lì il reticolo aveva unito o spezzato delle pareti")
    if info.get("wrong_zones"):
        print(f"  zone da controllare    {info['wrong_zones']}: lì la base può avere un foro o un pezzo in più o in meno")
    show_closeness(info)


def show_closeness(info: dict) -> None:
    """Quanto una superficie a quad segue il modello."""
    print(f"  normali fuori posto    sul {info['bent_ratio']:.1%} del modello: lì spigoli e rilievi sono smussati")
    print(f"  distanza (mm)          media {info['mean_mm']:.3f}, 99% entro {info['p99_mm']:.3f}, massimo {info['max_mm']:.2f}")
    print(f"  facce incrociate       {info['self_intersecting_faces']}" + (", dove la parete è più sottile di un quad" if info["self_intersecting_faces"] else ""))


def base_warnings(info: dict) -> list[str]:
    warnings = []
    if not info["closed"] or info["non_manifold_edges"] or info["pinched_vertices"]:
        warnings.append("la base a quad ha ancora difetti: in Blender «Multiresolution» può dare errori in quei punti.")
    if info["lost_ratio"] > MAX_LOST_RATIO:
        more = " Con --quads e un numero più alto se ne perdono meno." if info.get("limited") else ""
        warnings.append(
            f"la base a quad non raggiunge il {info['lost_ratio']:.1%} del modello, per esempio in {point(info['max_at_mm'])}: "
            f"sono parti più sottili dei quad.{more}"
        )
    return warnings


def pieces_warning(info: dict) -> str | None:
    """Avverte se il risultato è fatto di pezzi staccati, che in stampa si separano."""
    # Il voxel remesh riempie le cavità, quindi dopo non si contano.
    pieces = info["components"] - info.get("cavities", 0) - info.get("inner_shells", 0)
    if pieces < 2:
        return None
    text = f"il risultato è fatto di {pieces} pezzi staccati, che in stampa si separano."
    if pieces == info["components"]:  # altrimenti nell'elenco ci sarebbero anche le cavità
        others = [f"uno lungo {max(piece['size_mm']):.0f} mm attorno a {point(piece['center_mm'])}" for piece in info["largest_components"][1 : 1 + MAX_SHOWN_PIECES]]
        text += f" Oltre al più grande: {'; '.join(others)}{'; e altri' if pieces > 1 + MAX_SHOWN_PIECES else ''}."
    return text + " Se devono essere attaccati, vanno uniti nel modello."


def show_footing(base: dict) -> None:
    """Quanto della base entra nel primo strato."""
    about = f"{base['area_mm2'] / 100:.1f} cm2, il {base['first_layer_ratio']:.0%} entra in un primo strato da {base['first_layer_mm']:g} mm"
    print(f"  base d'appoggio        {about if base['area_mm2'] else 'nessuna faccia piana sotto il modello'}")


def footing_warning(base: dict, flattened: str | None) -> str | None:
    """Avverte se la base ondeggia: dove sta più su del primo strato, il pezzo non aderisce al piano."""
    if base["area_mm2"] < MIN_BASE_MM2 or base["first_layer_ratio"] >= ENOUGH:
        return None
    advice = "" if flattened else " Se dovrebbe essere piana, rilancia con --flatten planes."
    if base["sink_mm"]:
        advice += f" Nello slicer puoi abbassare il modello di {base['sink_mm']:g} mm sotto il piano: così entra il {base['sunk_ratio']:.0%}."
    else:
        advice += " Nello slicer servono supporti o un raft."
    return (
        f"la base non poggia bene: in un primo strato da {base['first_layer_mm']:g} mm entra solo il {base['first_layer_ratio']:.0%} "
        f"dei suoi {base['area_mm2'] / 100:.1f} cm2, e può staccarsi dal piano.{advice}"
    )


def hole_warnings(info: dict) -> list[str]:
    warnings = []
    if info["unmeasured_through_holes"]:
        warnings.append(f"{info['unmeasured_through_holes']} fori passanti non sono stati misurati: l'elenco è incompleto.")
    if not info["through_holes_reliable"]:
        warnings.append("l'elenco dei fori passanti può contenere errori: in qualche punto la superficie si sfiora o attraversa sé stessa.")
    return warnings


def diagnosis_warnings(info: dict) -> list[str]:
    warnings = hole_warnings(info)
    if not info["closed"]:
        warnings.append("in qualche punto la superficie resta aperta: il voxel remesh può farla sparire o deformarla.")
    if opened := info.get("opened"):
        wide = [hole for hole in opened["filled"] if hole["area_mm2"] > MIN_WIDE_CAP * info["area_mm2"]]
        if wide:
            warnings.append(f"{len(wide)} buchi ampi sono chiusi con una superficie tesa, quasi piatta: controlla che la forma vada bene.")
        for sheet in opened["sheets"][:MAX_SHOWN_SHEETS]:
            warnings.append(
                f"in {point(sheet['center_mm'])} c'è un pezzo di {sheet['size_mm']:.1f} mm quasi senza spessore. "
                "È stato chiuso, ma in stampa può sparire: andrebbe ispessito nel programma di modellazione."
            )
    if info["cavities"]:
        warnings.append(f"il modello ha {info['cavities']} cavità interne. Il voxel remesh, se serve, le riempie.")
    if zones := info["thickness"].get("thin_zones"):
        limit, where = f"{info['thickness']['limit_mm']:g} mm", point(zones[0]["center_mm"])
        if len(zones) == 1:
            warnings.append(f"una zona è più sottile di {limit}, in {where}: in stampa può rompersi o mancare.")
        else:
            warnings.append(f"{len(zones)} zone sono più sottili di {limit}: in stampa possono rompersi o mancare. La più ampia è in {where}.")
    return warnings

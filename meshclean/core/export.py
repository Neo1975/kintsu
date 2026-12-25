"""Scrittura dei risultati: STL e 3MF per la stampa, OBJ per la scultura."""

import zipfile
from pathlib import Path

import numpy as np
import trimesh

# Righe scritte alla volta.
ROWS = 100_000
XML_START = '<?xml version="1.0" encoding="UTF-8"?>\n'
CONTENT_TYPES = XML_START + """<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">
<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
<Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml"/>
</Types>
"""
RELATIONS = XML_START + """<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">
<Relationship Id="model" Target="/3D/3dmodel.model" Type="http://schemas.microsoft.com/3dmanufacturing/2013/01/3dmodel"/>
</Relationships>
"""
MODEL_START = XML_START + """<model unit="millimeter" xml:lang="it" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">
<resources>
<object id="1" type="model">
<mesh>
<vertices>
"""
MODEL_END = """</triangles>
</mesh>
</object>
</resources>
<build>
<item objectid="1" transform="1 0 0 0 1 0 0 0 1 {shift}"/>
</build>
</model>
"""


def save_mesh(mesh: trimesh.Trimesh, path: Path) -> None:
    """Scrive la mesh nel formato indicato dall'estensione: .stl, .3mf o .obj."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    {".stl": save_stl, ".3mf": save_3mf, ".obj": save_obj}[path.suffix](mesh, path)


def format_rows(row: str, values: np.ndarray):
    """Una riga di testo per ogni riga di values, a blocchi per non tenere tutto in memoria."""
    for start in range(0, len(values), ROWS):
        block = values[start:start + ROWS]
        yield (row * len(block) % tuple(block.ravel().tolist())).encode()


def save_stl(mesh: trimesh.Trimesh, path: Path) -> None:
    mesh.export(path, file_type="stl")


def save_obj(mesh: trimesh.Trimesh, path: Path) -> None:
    write_obj(mesh.vertices, mesh.faces, path)


def write_obj(vertices: np.ndarray, faces: np.ndarray, path: Path) -> None:
    """Scrive un OBJ di triangoli o quad con Y verso l'alto, come lo aspettano Blender e gli altri programmi."""
    x, y, z = np.asarray(vertices, dtype=np.float32).T
    faces = np.asarray(faces)
    with open(path, "wb") as file:
        file.write(b"# meshclean, in mm\n")
        # Nove cifre bastano a ritrovare identico ogni numero a 32 bit.
        file.writelines(format_rows("v %.9g %.9g %.9g\n", np.column_stack([x, z, -y])))
        file.writelines(format_rows("f" + " %d" * faces.shape[1] + "\n", faces + 1))


def save_3mf(mesh: trimesh.Trimesh, path: Path) -> None:
    """Scrive un 3MF: a differenza dell'STL contiene l'unità di misura e i vertici in comune tra le facce."""
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    # Il formato chiede coordinate positive sul piatto: si sposta il pezzo, non la mesh.
    shift = " ".join(f"{-value:.6f}" for value in vertices.min(axis=0))
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as package:
        package.writestr("[Content_Types].xml", CONTENT_TYPES)
        package.writestr("_rels/.rels", RELATIONS)
        with package.open("3D/3dmodel.model", "w", force_zip64=True) as model:
            model.write(MODEL_START.encode())
            model.writelines(format_rows('<vertex x="%.9g" y="%.9g" z="%.9g"/>\n', vertices))
            model.write(b"</vertices>\n<triangles>\n")
            model.writelines(format_rows('<triangle v1="%d" v2="%d" v3="%d"/>\n', np.asarray(mesh.faces)))
            model.write(MODEL_END.format(shift=shift).encode())

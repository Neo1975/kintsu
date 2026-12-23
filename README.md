# meshclean

Pulizia di mesh generate con IA per la stampa 3D e la scultura.

**Stato: fase M2, primo passo (misura dei fori passanti).** Legge la mesh, la pulisce, ne fa la diagnosi, la ricostruisce con un voxel remesh e scrive un STL in mm e un rapporto JSON.
Non sceglie ancora i parametri da solo, non ripara i buchi e non riduce le facce. Il voxel remesh viene eseguito sempre, anche quando la diagnosi dice che non serve.

## Installazione su Windows 11

1. Scarica ed esegui [Miniforge per Windows](https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Windows-x86_64.exe). Lascia le opzioni predefinite.
2. Dalla pagina GitHub di questo progetto: **Code → Download ZIP**. Estrai lo ZIP, per esempio in `C:\meshclean`, in modo che `environment.yml` stia direttamente in quella cartella.
3. Dal menu Start apri **Miniforge Prompt** (non PowerShell) ed entra nella cartella:

   ```bat
   cd /d C:\meshclean
   ```

4. Crea l'ambiente, una volta sola:

   ```bat
   conda env create -f environment.yml
   ```

5. Attivalo. Va rifatto ogni volta che apri il prompt:

   ```bat
   conda activate meshclean
   ```

6. Verifica che tutto funzioni. Deve finire con `OK`:

   ```bat
   python -m unittest
   ```

Se avevi già l'ambiente della fase M0, dopo aver aggiornato i file bastano le librerie nuove:

```bat
python -m pip install libigl==2.6.3 pillow==13.0.0
```

Su Mac Intel e Linux: [Miniforge](https://github.com/conda-forge/miniforge) per il proprio sistema, poi i passi 4-6 da terminale.

## Uso

Solo diagnosi:

```bat
python -m meshclean "C:\percorso\drago.glb" --size 180 --diagnose
```

Diagnosi, voxel remesh e STL:

```bat
python -m meshclean "C:\percorso\drago.glb" --size 180
```

I risultati sono `out\drago_report.json` e `out\drago_voxel.stl`. L'originale non viene modificato; i risultati precedenti con lo stesso nome vengono sovrascritti.

| Opzione | Significato |
| --- | --- |
| `--size` | lato maggiore del modello finito, in mm. Obbligatoria |
| `--diagnose` | solo diagnosi e rapporto |
| `--process` | `resin` (predefinito) o `filament`: spessore minimo segnalato, 0,6 o 1,0 mm |
| `--hole-limit` | i fori passanti fino a questo diametro in mm sono difetti. Predefinito 1 |
| `--up` | asse verso l'alto nel file, `y` o `z`. Predefinito: `y` per GLB, glTF e OBJ, `z` per STL e PLY |
| `--voxel` | lato del voxel in mm. Predefinito 0,2, ingrandito da solo se servirebbero più di 10 milioni di triangoli |
| `-o` | cartella di uscita. Predefinita: `out` |

## Come leggere la diagnosi

| Voce | Significato |
| --- | --- |
| buchi | anelli di bordo. Zero vuol dire mesh chiusa |
| spigoli non-manifold | spigoli con più di due facce |
| vertici strozzati | due punte di superficie che si toccano in un solo vertice. Non rendono la mesh «da riparare» |
| fori passanti | come il buco di una ciambella, contati uno per uno. Fino a 1 mm di diametro sono difetti, quelli più larghi possono essere voluti |
| cavità interne | vuoti chiusi nel solido, per esempio un modello già svuotato. Il voxel remesh li riempie |
| gusci dentro il solido | superfici superflue dentro un altro solido |
| facce incrociate | facce attraversate da altre. Quelle sovrapposte ed esattamente complanari non vengono viste |
| spessore | stima su 200.000 punti, lungo la normale interna. Punte e bordi affilati risultano sempre sottili |
| facce degeneri | triangoli ad area quasi nulla. Vengono contati e non tolti, perché toglierli aprirebbe un buco |

Di ogni foro passante si misura il punto più stretto:

- **diametro**: quello del cerchio con lo stesso perimetro;
- **larghezza**: il lato corto, utile per le fessure;
- **posizione**: coordinate nel modello finito, con Z in alto e l'origine al centro della base.

Se un ponte sottile di materiale unisce due parti, il foro è lo spazio che racchiude, anche se è largo. Le misure sopra i 38 mm circa possono essere stimate per eccesso.

La mesh è «chiusa e sana» se non ha buchi, spigoli non-manifold, facce incrociate, gusci dentro il solido, fori passanti fino a 1 mm o superfici senza un dentro e un fuori.

## Limiti noti

- **Mesh aperte.** Un buco piccolo (lato fino a circa 4 voxel, misurato su una sfera) si chiude da solo. Con uno più grande la superficie sparisce: il programma si ferma con un errore e non scrive nulla. Se la mesh ha più parti e ne sparisce solo una, lo segnala il numero di componenti.
- **File pesanti.** Le facce non sono ancora ridotte: a voxel 0,2 mm un modello grande arriva a centinaia di MB. Per una prova rapida usa `--voxel 0.4`.
- **Memoria.** Circa 4 GB per 7 milioni di triangoli in uscita.

## Problemi di installazione

- `conda` non riconosciuto: stai usando PowerShell o il Prompt normale invece di Miniforge Prompt.
- `ModuleNotFoundError: openvdb`: manca `conda activate meshclean`.
- `ModuleNotFoundError: igl`: mancano le librerie della fase M1, vedi sopra.
- Per ricominciare da capo: `conda env remove -n meshclean`, poi di nuovo il passo 4.

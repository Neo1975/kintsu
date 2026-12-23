# meshclean

Pulizia di mesh generate con IA per la stampa 3D e la scultura.

**Stato: fase M0.** È un prototipo: legge un GLB, lo ricostruisce con un voxel remesh e scrive un STL in mm.
Non sceglie ancora i parametri da solo, non ripara e non riduce le facce.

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

Su Mac Intel e Linux: [Miniforge](https://github.com/conda-forge/miniforge) per il proprio sistema, poi i passi 4-6 da terminale.

## Uso

```bat
python -m meshclean "C:\percorso\drago.glb" --size 180
```

Il risultato è `out\drago_voxel.stl`. L'originale non viene modificato; un STL precedente con lo stesso nome viene sovrascritto.

| Opzione | Significato |
| --- | --- |
| `--size` | lato maggiore del modello finito, in mm. Obbligatoria |
| `--voxel` | lato del voxel in mm. Predefinito 0,2, ingrandito da solo se servirebbero più di 10 milioni di triangoli |
| `-o` | cartella di uscita. Predefinita: `out` |

## Limiti noti

- **Mesh aperte.** Un buco piccolo (lato fino a circa 4 voxel, misurato su una sfera) si chiude da solo. Con uno più grande la superficie sparisce: il programma si ferma con un errore e non scrive nulla. Se la mesh ha più parti e ne sparisce solo una, lo segnala il numero di componenti.
- **File pesanti.** Le facce non sono ancora ridotte: a voxel 0,2 mm un modello grande arriva a centinaia di MB. Per una prova rapida usa `--voxel 0.4`.
- **Memoria.** Circa 4 GB per 7 milioni di triangoli in uscita.

## Problemi di installazione

- `conda` non riconosciuto: stai usando PowerShell o il Prompt normale invece di Miniforge Prompt.
- `ModuleNotFoundError: openvdb`: manca `conda activate meshclean`.
- Per ricominciare da capo: `conda env remove -n meshclean`, poi di nuovo il passo 4.

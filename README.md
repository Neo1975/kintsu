# meshclean

Pulizia di mesh generate con IA per la stampa 3D e la scultura.

**Stato: fase M6.** Legge la mesh, la pulisce, ne fa la diagnosi, chiude i buchi della superficie, scioglie gli incroci, unisce o separa le superfici che si toccano a tratti, chiude i fori passanti scelti, su richiesta spiana le ondulazioni leggere, riduce le facce entro una tolleranza, segnala le zone troppo sottili e scrive un STL o un 3MF in mm e un rapporto JSON. Per la scultura prepara invece il modello pulito a piena risoluzione e una base a quad, in OBJ. Ricorre al voxel remesh solo se la mesh riparata ha ancora difetti gravi. Una pagina nel browser mostra fori e zone dubbie sul modello e raccoglie le scelte.
Non sceglie ancora da solo il lato del voxel.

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

Se avevi già l'ambiente di una fase precedente, dopo aver aggiornato i file bastano le librerie nuove:

```bat
python -m pip install libigl==2.6.3 pillow==13.0.0 fast-simplification==0.2.0 manifold3d==4.0.0 pyinstantmeshes==1.0.0
```

Su Mac Intel e Linux: [Miniforge](https://github.com/conda-forge/miniforge) per il proprio sistema, poi i passi 4-6 da terminale.

## Uso

Solo diagnosi:

```bat
python -m meshclean "C:\percorso\drago.glb" --size 180 --diagnose
```

Diagnosi, riparazione e file da stampare:

```bat
python -m meshclean "C:\percorso\drago.glb" --size 180
```

Lo stesso, e alla fine apre la pagina di revisione:

```bat
python -m meshclean "C:\percorso\drago.glb" --size 180 --review
```

I risultati sono `out\drago_report.json` e `out\drago_repaired.stl`, oppure `out\drago_voxel.stl` se è servito il voxel remesh. Con `--format 3mf` cambia solo l'estensione. L'originale non viene modificato; i risultati precedenti con lo stesso nome vengono sovrascritti.

| Opzione | Significato |
| --- | --- |
| `--size` | lato maggiore del modello finito, in mm. Obbligatoria per la stampa |
| `--target` | `print` (predefinito) o `sculpt`: vedi [Scultura](#scultura) |
| `--diagnose` | solo diagnosi e rapporto |
| `--review` | alla fine apre la pagina di revisione nel browser |
| `--pictures` | salva le immagini delle zone, dei fori e dei dettagli da controllare: vedi [Immagini da controllare](#immagini-da-controllare) |
| `--choose` | solo con una cartella `_review`: scrive le scelte con i numeri delle immagini e rifà la riparazione. Zone: `zone5=join`, `split`, `keep` o `auto`. Fori: `hole36=keep`, `close` o `auto` |
| `--process` | `resin` (predefinito) o `filament`: spessore minimo segnalato, 0,6 o 1,0 mm, e vuoto minimo tra due superfici, 0,3 o 0,5 mm |
| `--min-thickness` | lo spessore minimo in mm, al posto di `--process` |
| `--quality` | `draft`, `standard` (predefinito) o `detailed`: quanto può scostarsi la superficie quando si riducono le facce |
| `--tolerance` | lo scostamento ammesso in mm, al posto di `--quality` |
| `--faces` | numero di facce finale, al posto della tolleranza. Per la scultura è quello della copia leggera |
| `--quads` | solo per la scultura: numero massimo di facce della base a quad. Senza, 200.000 |
| `--even-quads` | solo per la scultura: quad tutti della stessa grandezza, invece che più fitti dove c'è dettaglio. Con `--quads` ne dà circa quel numero, senza da 10.000 a 50.000 |
| `--reduction` | come si riducono le facce: `precise` è più fedele, `fast` più rapido. Predefinito: `precise` per la stampa, `fast` per la scultura. Vedi [Decimazione](#decimazione) |
| `--no-decimate` | non riduce le facce. Per la scultura salva solo il riferimento |
| `--flatten` | `planes` spiana le zone piane, `all` toglie le ondulazioni anche da quelle curve. Senza, la superficie non viene spianata |
| `--flatten-limit` | spostamento massimo della spianatura in mm. Predefinito 0,2 |
| `--hole-limit` | i fori passanti fino a questo diametro in mm sono difetti. Predefinito 1 |
| `--gap` | vuoto minimo tra due superfici in mm, al posto di `--process`: vedi [Superfici che si toccano a tratti](#superfici-che-si-toccano-a-tratti) |
| `--no-seams` | lascia come sono le superfici che si toccano a tratti |
| `--format` | `stl` (predefinito) o `3mf`. Il 3MF pesa circa un terzo e contiene l'unità di misura, quindi lo slicer non deve indovinare la scala |
| `--up` | asse verso l'alto nel file, `y` o `z`. Predefinito: `y` per GLB, glTF e OBJ, `z` per STL e PLY |
| `--voxel` | esegue comunque il voxel remesh, con questo lato in mm. Senza, si usa solo se serve: a 0,2 mm, ingrandito da solo se servirebbero più di 10 milioni di triangoli |
| `-o` | cartella di uscita. Predefinita: `out` |

## Pagina di revisione

Con `--diagnose` si apre prima di riparare: scegli i fori e poi premi «Ripara».

- **Clic su un foro**, nell'elenco o sul modello: la vista ci va e carica la superficie a piena risoluzione. Le frecce su e giù passano al foro vicino.
- **Doppio clic sul modello**: mostra il dettaglio e le coordinate di quel punto.
- **Sezione** taglia il materiale davanti al punto scelto; il cursore sposta il taglio. Si attiva da sola se il foro è coperto. In arancione si vede l'interno del materiale.
- **Chiudi / Tieni**: i fori fino alla soglia partono da «Chiudi», gli altri da «Tieni». Un secondo clic sulla tua scelta la annulla.
- **Superfici che si toccano a tratti**: ogni zona ha un numero e un cerchietto sul modello. Prima ci sono quelle da guardare. Per ognuna si può scegliere «Automatica», «Lascia così», «Unisci» o «Separa».
- **Ripara con queste scelte** rifà la riparazione e il file da stampare, senza ripetere la diagnosi.
- **Dopo la riparazione** mostra il risultato, l'elenco dei fori chiusi e quello delle zone corrette: un clic porta sul punto riparato. Se è servito il voxel remesh la vista si chiama **Dopo il voxel**: distingue i fori già presenti nell'originale da quelli creati dal voxel remesh.
- **Spianatura**, solo con `--flatten`: mostra di quanto si è spostata la superficie. Rosso è materiale aggiunto, blu materiale tolto. Elenca anche le zone quasi piane lasciate com'erano.
- **Spessori**, solo se c'è qualche parete sotto il minimo: colora le zone sottili, dal giallo (manca poco) al rosso scuro (quasi nulla), e le elenca dalla più ampia. Un clic ci porta la vista.
- **Ho finito** chiude la revisione. Anche `Ctrl+C` nel prompt va bene: ogni scelta è già salvata.

Le scelte stanno in `out\drago_choices.json` e valgono anche per le esecuzioni successive, pure con un `--size` diverso. Un foro si riconosce dal tunnel in cui sta, anche se il suo punto più stretto viene misurato altrove. Una zona si riconosce dalla posizione: nel file c'è solo se la scelta non è quella automatica, con `keep` (lascia così), `join` (unisci) o `split` (separa).

La pagina legge i dati da `out\drago_review`, che può pesare qualche centinaio di MB e si può cancellare. Finché c'è, la pagina si riapre subito, senza rifare la diagnosi:

```bat
python -m meshclean out\drago_review
```

Tutto resta sul computer: la pagina è servita da un indirizzo locale e non usa internet.

## Immagini da controllare

Con `--pictures` il programma salva in `out\drago_pictures` le immagini di ciò che va controllato, senza aprire la pagina. Se la cartella di revisione c'è già, bastano pochi secondi per immagine e la riparazione non si ripete:

```bat
python -m meshclean out\drago_review --pictures
```

- **`zone_01.png`** e simili, una per ogni zona da guardare tra le [superfici che si toccano a tratti](#superfici-che-si-toccano-a-tratti), più quelle su cui hai fatto una scelta. Mostra dove si trova la zona, com'era e com'è da vicino, e la stessa sezione prima e dopo. Rosso è materiale aggiunto, blu materiale tolto; un alone tenue viene di solito dalla riduzione delle facce.
- **`holes_01.png`** e simili: i fori passanti del modello originale, dodici per immagine, dal più piccolo. Nell'angolo di ogni riquadro un punto rosso dice dove si trova il foro. L'anello è rosso se il foro viene chiuso, blu se viene tenuto, giallo se era da tenere ma è sparito con la correzione di una zona: se era voluto, segnalo con «Tieni» nella pagina. I forellini spariti con le zone non ci sono. Le immagini di fori sono al massimo dieci.
- **`details.png`**: tre punti prima e dopo la riduzione delle facce. Nei primi due rischia di essersi perso un disegno, per esempio una scritta o un'incisione; il terzo è quello con le sfaccettature più marcate. Nei primi due il colore è la profondità misurata: più scuro vuol dire più inciso, con la stessa scala prima e dopo. Non c'è per la scultura, né se non è cambiato nulla di visibile.
- **`pictures.json`** elenca zone, fori e dettagli con numero, misure, posizione, scelta attuale e nome dell'immagine.

Dove un particolare è coperto, la vista taglia ciò che sta davanti: in arancione si vede l'interno del materiale. Le immagini non cambiano né il modello né le scelte. A ogni esecuzione sostituiscono quelle precedenti.

Per cambiare una scelta senza aprire la pagina usa i numeri delle immagini. `join` unisce, `split` separa, `keep` lascia la zona com'era o tiene il foro, `close` lo chiude, `auto` torna alla scelta del programma:

```bat
python -m meshclean out\drago_review --choose zone5=join hole36=keep --pictures
```

Le scelte finiscono in `out\drago_choices.json`, lo stesso file della pagina. Un foro da tenere protegge tutto il vuoto in cui passa: se sta in una zona da unire, la ferma. In quel caso il programma lo dice.

## Con Claude Code

Il progetto contiene una skill per [Claude Code](https://code.claude.com/docs): Claude lancia il programma, guarda le immagini, sceglie che cosa unire, separare o tenere e controlla il risultato. Non tocca mai la geometria: scrive solo le scelte, che puoi rileggere e cambiare. Il programma funziona anche senza.

Da **Miniforge Prompt**, o dal terminale su Mac e Linux, nella cartella del progetto:

```bat
conda activate meshclean
```

```bat
claude
```

Poi chiedi con parole tue, per esempio «pulisci `C:\percorso\drago.glb`, 180 mm, resina: i fori delle corna sono voluti». Conviene dire subito la dimensione, lo scopo e i fori voluti che conosci.

**Le immagini del modello vengono inviate ad Anthropic.** Per un modello riservato usa la pagina di revisione, che resta sul tuo computer.

## Riparazione

- **Buchi della superficie**: ogni bordo aperto viene chiuso con la superficie più piccola possibile, quindi una base aperta diventa piatta. I tunnel che sbucano nella base restano aperti. La superficie già presente non si muove. Si fa subito, perché su una mesh aperta non si possono contare i fori passanti.
- **Frammenti aperti**: triangoli isolati e pezzetti senza spessore, sotto l'1% del modello, vengono tolti. Un pezzo senza spessore più grande, per esempio un mantello fatto di un solo foglio, viene segnalato: in stampa può sparire.
- **Incroci, facce ad area nulla e vertici strozzati**: si spostano pochi vertici attorno al difetto, al massimo di 0,1 mm. Si fa prima di misurare i fori, perché gli incroci ne falsano l'elenco.
- **Fori passanti da chiudere**: il tunnel viene riempito e tappato alle due bocche. Se la bocca è troppo larga o troppo lontana, il tappo sta più all'interno e fuori resta una fossetta.
- **Gusci tutti dentro il solido**: vengono tolti, senza cambiare la forma esterna.
- Fuori da queste zone la superficie resta identica, fino alla decimazione.
- Se una riparazione creerebbe un nuovo difetto, il punto resta com'era e viene segnalato: per questo da solo non fa partire il voxel remesh.

Il voxel remesh parte da solo se la superficie resta aperta anche dopo la chiusura dei buchi, ha spigoli non-manifold o gusci senza un dentro e un fuori, oppure se resta incrociato più dello 0,01% delle facce.

## Superfici che si toccano a tratti

Nelle mesh fatte con l'IA due superfici accostate, per esempio una cinghia sul corpo, in certi punti si toccano e in altri no. Restano forellini e attacchi che nessuno ha voluto. Prima di chiudere i fori il programma cerca queste zone e in ognuna traccia un confine solo: di qua le superfici sono unite, di là separate.

- **Unisce** dove il vuoto è più stretto del minimo stampabile (`--gap`): riempie la fessura in profondità e, quando può, lascia visibile il solco in superficie.
- **Separa** dove il vuoto è più largo: toglie gli attacchi isolati, e lì accanto allarga la fessura fino al minimo.
- Prova più soluzioni e tiene quella che lascia meno fori e pezzi staccati. Se nessuna migliora, la zona resta com'è.
- **Non taglia troppo da solo.** Se per separare due superfici dovesse togliere più del 10% di ciò che le tiene insieme, come in una treccia attaccata ai capelli in pochi punti, può solo riempire. La zona è segnata «da guardare» e decidi tu.
- «Da guardare» sono anche le zone in cui la scelta cambierebbe con un vuoto minimo un po' diverso. Vengono corrette lo stesso, ma conviene controllarle.
- Un foro per cui hai scelto «Tieni» non viene toccato, e nemmeno la fessura in cui passa.
- Fessure e fori con le pareti regolari non sono zone da correggere, anche se sono stretti.
- Fuori da queste zone la superficie resta identica. Si tolgono solo le bollicine chiuse nel materiale, che da fuori non si vedono.

Se così sparisce un foro più largo di `--hole-limit`, il programma lo segnala con la posizione. Su un modello da 500 mila facce la ricerca e la correzione richiedono qualche minuto.

## Spianatura

I modelli fatti con l'IA hanno spesso facce che dovrebbero essere piane e invece ondeggiano di qualche centesimo di millimetro. Con `--flatten` si correggono dopo la riparazione e prima di ridurre le facce:

```bat
python -m meshclean "C:\percorso\drago.glb" --size 180 --flatten planes --review
```

- **Zone piane** (`planes` e `all`): ogni zona va sul piano che le passa più vicino. Se è inclinata di meno di 1,5° e basta spostarla entro il limite, diventa orizzontale.
- **Superfici curve** (solo `all`): si tolgono le ondulazioni lunghe fino a circa 10 mm. Funziona meglio al centro delle superfici ampie: accanto a spigoli e dettagli, per circa 3 mm, la superficie resta com'era.
- **Nessun punto si sposta più del limite.** Un rilievo più alto del limite è considerato voluto e resta intero.
- **Spigoli, fori e dettagli** restano al loro posto. Il numero di facce, componenti e fori non cambia.
- Dove due pareti vicine si incrocerebbero, la superficie torna com'era.
- **Zone quasi piane.** Se una faccia è incurvata nel suo insieme e servirebbe più del limite, resta com'è. Il programma le elenca con lo spostamento necessario: se la vuoi piana, rilancia con un `--flatten-limit` più alto.

`all` può attenuare anche un rilievo sfumato alto pochi centesimi di millimetro, che non si distingue da un'ondulazione. Su personaggi e forme organiche controlla la vista **Spianatura** prima di stampare.

La stessa mappa a colori è salvata in `out\drago_flatten.ply`, che si apre con qualunque visualizzatore 3D. I colori sono pieni da metà del limite in su. Dopo la spianatura gli spessori vengono ricontrollati; la tolleranza della decimazione vale rispetto alla superficie spianata.

**Base d'appoggio.** Per la stampa il programma misura quanta parte della base entra nel primo strato. Lo slicer taglia ogni strato a metà altezza: con un primo strato da 0,2 mm, dove la base sta più di 0,1 mm sopra il punto più basso non viene stampato nulla. A filamento, sotto l'80% c'è un avviso. Se la base dovrebbe essere piana usa `--flatten planes`. Se sono piedi o suole, è più semplice abbassare il modello nello slicer di quanto dice l'avviso, di solito 0,1-0,2 mm: si perde solo quel velo di materiale.

## Decimazione

Alla fine le facce vengono ridotte entro una tolleranza:

| Qualità | Resina | Filamento |
| --- | --- | --- |
| `draft` | 0,10 mm | 0,10 mm |
| `standard` | 0,05 mm | 0,05 mm |
| `detailed` | 0,02 mm | 0,02 mm |

Ci sono due metodi, da scegliere con `--reduction`:

- **`precise`**, predefinito per la stampa: toglie uno spigolo alla volta, sempre quello che fa meno danno, e rifiuta quelli che creerebbero un incrocio. Scende a tappe e dopo ogni tappa gira le diagonali messe male e aggiunge un vertice dove manca. Si ferma al 60% della tolleranza: le facce restano più o meno quelle di `fast` e lo scostamento medio circa si dimezza.
- **`fast`**, quello delle versioni precedenti: toglie gli spigoli a gruppi e cerca il minimo di facce che rispetta la tolleranza. Impiega meno tempo: su un modello da 2 milioni di facce circa 40 secondi invece di 100.

Una scritta incisa può rovinarsi anche restando entro la tolleranza, perché occupa pochissima superficie. Le [immagini](#immagini-da-controllare) mostrano prima e dopo i punti più cambiati: se lì si perde qualcosa, rilancia con `--quality detailed`.

Lo scostamento si misura su 200.000 punti per verso, dal risultato all'originale e viceversa. Un tentativo è buono se:

- il 99% dei punti sta entro la tolleranza, e nessuno oltre 4 volte tanto;
- la mesh resta chiusa e manifold, senza nuove facce incrociate, con le stesse componenti e gli stessi fori passanti.

Dove la riduzione crea un difetto, per esempio tra due pareti quasi a contatto o su una briciola minuscola, la superficie resta densa solo in quel punto e il resto si riduce lo stesso. L'elenco dei tentativi indica quante sono queste zone protette. Se `precise` non trova una soluzione, o si blocca presto, il programma prosegue da solo con `fast`: il metodo usato davvero è in `decimation.method`, nel rapporto.
Se nessun tentativo è buono, il file resta con tutte le facce e il programma lo segnala.

Le zone riparate non contano come scostamento. Dopo un voxel remesh viene indicato anche lo scostamento totale, voxel ed eventuale spianatura compresi.

## Scultura

```bat
python -m meshclean "C:\percorso\drago.glb" --target sculpt
```

La mesh viene riparata come per la stampa, poi si salvano quattro OBJ, sovrapposti e in mm:

- `out\drago_detailed.obj`: **il file da scolpire**. È la base con ogni quad diviso in quattro e il dettaglio del modello già riportato sopra;
- `out\drago_quads.obj`: la sola base, chiusa e fatta solo di quad. Serve se vuoi la mesh più leggera;
- `out\drago_reference.obj`: il modello pulito a piena risoluzione, per confronto;
- `out\drago_light.obj`: una copia da circa 150.000 triangoli. Serve solo se la base non va bene e vuoi rifarla con un altro programma.

I lati dei quad seguono spigoli e curve del modello. La rete parte da circa 25.000 quad, più piccoli dove le pareti sono sottili. Poi si confrontano le normali della base con quelle del modello: dove si scostano di oltre 25 gradi i quad si dividono, al massimo due volte, e i vertici si agganciano agli spigoli. Così un rilievo basso come una cornice o una manopola non si perde, e le zone lisce restano rade. Il numero finale dipende dal dettaglio: da 50.000 a 180.000 quad nei sette modelli provati.

Per una base più leggera usa `--quads N`, che è il massimo da non superare: se non basta, si infittiscono prima le zone peggiori e il programma lo segnala. Con `--even-quads` i quad sono tutti della stessa grandezza: conviene se vuoi scolpire dettagli nuovi ovunque, anche dove ora la superficie è liscia, ma i rilievi piccoli si perdono.

Dove le pareti sono sottili o vicine, come in uno steccato o negli anelli di una cotta di maglia, il reticolo può unirle o spezzarle: si perde un foro vero o ne nasce uno finto. Alla fine il programma confronta la base con il modello zona per zona e, dove la forma non torna, mette un ritaglio del modello e ne cuce i bordi. Lì i quad sono meno regolari. Il risultato dice quante zone ha rifatto e, se qualcuna non è riuscita, quante restano da controllare. I granelli staccati più piccoli dei quad si perdono. Con `--review` la pagina ha la vista «Base a quad», con i lati disegnati e il punto più lontano dal modello.

`--size` è facoltativa: senza, il lato maggiore diventa 100 mm e la tolleranza lo 0,1% della diagonale. I limiti in mm, come quello dei fori, valgono per quella grandezza. Con `--no-decimate` si salva solo il riferimento.

In Blender (provato con la 5.3, da script):

1. Importa `drago_detailed.obj` con le opzioni predefinite: risulta dritto.
2. Aggiungi il modificatore «Multiresolution» e premi una volta «Unsubdivide». Blender ritrova la base a quad e mette il dettaglio nel livello 1. Non serve «Shrinkwrap».
3. Nel modificatore porta «Level Viewport» e «Sculpt» da 0 a 1. Blender li lascia a 0, quindi mostra solo la base, meno definita: a 1 torna la stessa superficie del file importato.
4. Se vuoi scolpire dettagli ancora più fini aggiungi un livello con «Linear», che lascia la superficie identica. «Subdivide» invece la ammorbidisce un po': sulla macchina del caffè alta 100 mm sposta gli spigoli fino a 0,1 mm, anche nel livello 1. Ogni livello moltiplica le facce per quattro.

Se la base non viene bene, seleziona la copia leggera e in «Object Data», «Remesh», «Quad» lancia «QuadriFlow Remesh» con 10-50 mila facce: è più lento e a volte lascia piccoli buchi, ma può riuscire dove l'altro sbaglia. Su Mac Intel è l'unica strada, perché `pyinstantmeshes` non ha una versione pronta.

## Come leggere la diagnosi

| Voce | Significato |
| --- | --- |
| buchi | anelli di bordo dell'originale. Zero vuol dire mesh chiusa. Le altre voci, volume e fori passanti compresi, sono misurate dopo averli chiusi |
| componenti | pezzi che non si toccano. Se il file da stampare ne ha più di uno, un avviso dice dove sono: in stampa si separano |
| spigoli non-manifold | spigoli con più di due facce |
| vertici strozzati | due punte di superficie che si toccano in un solo vertice. Non rendono la mesh «da riparare» |
| fori passanti | come il buco di una ciambella, contati uno per uno. Fino a 1 mm di diametro sono difetti, quelli più larghi possono essere voluti |
| cavità interne | vuoti chiusi nel solido, per esempio un modello già svuotato. Il voxel remesh li riempie |
| gusci dentro il solido | superfici superflue dentro un altro solido |
| facce incrociate | facce attraversate da altre. Quelle sovrapposte ed esattamente complanari non vengono viste |
| spessore | stima su 200.000 punti: da ognuno si attraversa il materiale fino alla faccia opposta |
| sotto 0,6 mm | le pareti e i fili più sottili del minimo, raggruppati in zone. Punte e spigoli non contano, perché lì lo spessore va sempre a zero. Non contano nemmeno le parti nascoste dentro un altro pezzo |
| facce degeneri | triangoli ad area quasi nulla. Vengono contati e non tolti, perché toglierli aprirebbe un buco |

Di ogni foro passante si misura il punto più stretto, cercato lungo il tunnel fino a 15 mm per lato:

- **diametro**: quello del cerchio con lo stesso perimetro;
- **larghezza**: il lato corto, utile per le fessure;
- **materiale**: lo spessore minimo del materiale attorno al foro. Se è piccolo, a chiudere il foro è solo un filo;
- **posizione**: coordinate nel modello finito, con Z in alto e l'origine al centro della base.

Se un ponte sottile di materiale unisce due parti, il foro è lo spazio che racchiude, anche se è largo. Le misure sopra i 38 mm circa possono essere stimate per eccesso.

La mesh è «chiusa e sana» se non ha buchi, spigoli non-manifold, facce incrociate, gusci dentro il solido, fori passanti fino a 1 mm o superfici senza un dentro e un fuori.

## Limiti noti

- **Zone sottili.** Vengono solo segnalate: il programma non le ispessisce. Quelle più piccole di qualche decimo di mm² possono sfuggire alla stima.
- **Buchi grandi.** Su una superficie curva il tappo resta quasi piatto, non ne continua la curvatura: il programma lo segnala. Se il bordo è molto frastagliato il tappo può incrociare la parete; in quel caso interviene il voxel remesh.
- **Superfici che non si possono chiudere**, come quelle con spigoli non-manifold sul bordo. Passano dal voxel remesh, che può farle sparire: allora il programma si ferma con un errore e non scrive nulla. Se la mesh ha più parti e ne sparisce solo una, lo segnala il numero di componenti.
- **Memoria.** Circa 4 GB per 7 milioni di triangoli in uscita.

## Problemi di installazione

- `conda` non riconosciuto: stai usando PowerShell o il Prompt normale invece di Miniforge Prompt.
- `ModuleNotFoundError: openvdb`: manca `conda activate meshclean`.
- `ModuleNotFoundError: igl` o `fast_simplification`, oppure l'avviso «manca il pacchetto» `manifold3d` o `pyinstantmeshes`: mancano le librerie delle fasi successive alla prima, vedi sopra.
- Per ricominciare da capo: `conda env remove -n meshclean`, poi di nuovo il passo 4.

## Componenti di altri

La pagina di revisione include [three.js](https://threejs.org) 0.188.0, licenza MIT, in `meshclean/review/static/vendor`.

La correzione delle superfici che si toccano a tratti usa [Manifold](https://github.com/elalish/manifold), licenza Apache 2.0. Si installa con l'ambiente e non è incluso nel progetto.

La base a quad usa [Instant Meshes](https://github.com/wjakob/instant-meshes) attraverso [pyinstantmeshes](https://github.com/greenbrettmichael/pyinstantmeshes), entrambi con licenza BSD. Si installa con l'ambiente e non è incluso nel progetto.

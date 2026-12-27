---
name: meshclean
description: Pulisce un modello 3D generato da un'IA (GLB, OBJ, STL, PLY) per la stampa 3D o per la scultura in Blender, con il programma meshclean di questo progetto. Lancia il programma, guarda le immagini delle zone dubbie e dei fori, sceglie che cosa unire, separare o tenere, e controlla il risultato. Usala ogni volta che l'utente vuole pulire, riparare, chiudere, rendere stampabile o preparare per Blender una mesh o un modello 3D, chiede di guardare zone o fori di un modello, o nomina meshclean, una cartella _review o _pictures, anche se non parla di skill. Non serve per modificare il codice del programma.
---

# Pulire un modello con meshclean

Il lavoro è diviso così: **il programma cambia la geometria, tu scegli**. Il programma trova le zone in cui due superfici si toccano a tratti e i fori passanti, prova a correggerli e fotografa quelli su cui non è sicuro. Tu guardi le immagini, capisci che cosa rappresentano e indichi la scelta. Il programma non sa che quella fila di forellini è una treccia: tu sì.

Per questo non scrivere script che spostano vertici, non usare altri programmi sulla mesh e non modificare a mano i file della cartella `_review`. Le scelte passano solo da `--choose`: restano nel file `<nome>_choices.json`, così l'utente può rileggerle, correggerle e ripetere tutto anche senza di te.

Non scrivere neanche programmi che misurano la mesh. Un modello IA ha spesso milioni di facce: un calcolo improvvisato può durare un'ora o riempire la memoria, e l'utente vede solo un terminale fermo. Le misure utili sono già nel rapporto e nelle immagini. Se non bastano per decidere, scegli la strada più sicura e di' all'utente che cosa resta incerto.

## 1. Prima di partire

Servono il file, la **dimensione** del lato maggiore in mm e lo scopo: stampa a resina, stampa a filamento o scultura. Se l'utente li ha già detti, parti. Se manca qualcosa chiedilo in una volta sola, insieme a quali fori sono voluti, se lo sa. Non inventare la dimensione: tutte le soglie sono in millimetri, quindi una dimensione sbagliata cambia tutte le decisioni.

Prima di aprire la prima immagine di' all'utente che le immagini del modello vengono inviate ad Anthropic, come tutto ciò che leggi. Se il modello è riservato, fermati e proponi la pagina locale (`--review`), che fa le stesse cose senza inviare nulla.

Controlla che l'ambiente funzioni, dalla cartella del progetto:

```bash
python -c "import openvdb, igl, manifold3d; print('ok')"
```

Se non funziona prova con `conda run --no-capture-output -n meshclean python …` e, se va, usa quella forma in tutti i comandi. Se non va neanche così, chiedi all'utente di chiudere, aprire il terminale (su Windows **Miniforge Prompt**), fare `conda activate meshclean` e rilanciare Claude Code da lì. L'installazione è nel `README.md`. Non installare pacchetti senza chiedere.

## 2. Primo giro

```bash
python -m meshclean "/percorso/drago.glb" --size 180 --pictures
```

I percorsi con la barra `/` vanno bene su Mac, Linux e Windows. Per il filamento aggiungi `--process filament`, per la scultura `--target sculpt`. Le altre opzioni sono nella tabella del `README.md`: al primo giro usa solo quelle che l'utente ha chiesto.

Può durare da mezzo minuto a più di dieci. Lancialo in background e aspetta che finisca, altrimenti il limite di tempo dei comandi lo interrompe. Se `out/<nome>_review` c'è già ed è di questo modello, puoi saltare il primo giro e rifare solo le immagini, con `python -m meshclean "out/drago_review" --pictures`. Prima però confronta `parameters` in `<nome>_report.json` con quello che serve adesso: `size_mm`, `process`, `target`, `flatten` e `tolerance_mm`, che per la qualità standard oggi è 0,05. Se qualcosa non torna, il giro è vecchio: riparti dal file del modello.

Se esiste già `out/<nome>_choices.json`, contiene scelte fatte prima, magari dall'utente nella pagina. Il programma le applica da solo. Rispettale: cambiane una solo se l'utente lo chiede.

## 3. Guardare

Leggi `out/<nome>_pictures/pictures.json`, poi apri **tutte** le immagini che elenca. Prima capisci che cos'è il modello e quali parti ha, poi decidi sulle singole zone.

**Tavole delle zone** (`zone_NN.png`). In alto dove si trova e che cosa è cambiato, in mezzo la stessa vista da vicino prima e dopo, in basso la stessa sezione prima e dopo. Rosso è materiale aggiunto, blu materiale tolto, giallo la zona. La sezione è il riquadro più sincero: fa vedere se tra le due superfici c'era una fessura cieca, un vuoto che passa da parte a parte o un semplice contatto. Un alone tenue lontano dalla fessura viene dalla riduzione delle facce: ignoralo. Se la zona è estesa, da vicino si vede solo il punto più cambiato: guarda anche il giallo e il rosso nella riga in alto.

**Tavole dei fori** (`holes_NN.png`). Ogni riquadro ha il foro visto lungo il suo asse e, nell'angolo, il modello intero con un punto rosso. Guarda sempre il punto: lo stesso forellino è un difetto tra due superfici e un dettaglio voluto in una treccia. Anello rosso: verrà chiuso. Blu: resta. Giallo: era largo ed è sparito correggendo una zona.

**Tavola dei dettagli** (`details.png`). Tre punti cambiati dalla riduzione delle facce: dove si trovano, com'erano e come sono. Nei primi due («disegno perso?») cerca scritte, graffiti e incisioni e chiediti se si riconoscono ancora; anche quando si leggono bene, il riquadro mostra il punto messo peggio. Il terzo («sfaccettature») mostra le curve più spigolose. Nei primi due il colore è la **profondità misurata** rispetto alla superficie attorno: scuro è in dentro, chiaro in fuori, con la stessa scala prima e dopo. Giudica le macchie scure: se hanno la stessa forma, il disegno c'è ancora, anche se la luce mostra qualche sfaccettatura in più. In `pictures.json`, `depth_mm` è la profondità del disegno e `kept_ratio` quanta ne resta: da 0,8 in su è conservato, sotto 0,65 è rovinato, in mezzo decidono le macchie. Se `depth_mm` è sotto 0,1 il disegno a filamento quasi non si vede comunque: dillo all'utente, e dai poco peso al numero. Il rapporto non dice se si sono rovinati, perché una scritta occupa poca superficie e resta dentro la tolleranza: lo vedi solo tu. Le sfaccettature leggere su una curva, viste così ingrandite, in stampa non si notano.

## 4. Decidere

La domanda per ogni zona è: **nell'oggetto vero, qui che cosa ci sarebbe?** Poi: stampato a questa dimensione, si vede e regge?

**Se la scelta automatica va bene, non scriverla.** È il caso più comune. Le scelte servono dove il programma ha capito male, e un elenco corto è più facile da controllare per l'utente.

| Che cosa vedi | Scelta |
| --- | --- |
| Due parti che nell'oggetto sono attaccate, con una fessura irregolare in mezzo: imbottitura e telaio, cintura e corpo, capelli e testa | l'automatico di solito ha già unito; se ha lasciato fori, `join` |
| Una decorazione appoggiata che tocca e non tocca: treccia, cordone, cinghia | `join`: diventa solida e il disegno resta |
| Due parti che devono restare staccate e il programma ha riempito il vuoto in modo visibile | `split`, se ognuna è attaccata altrove; altrimenti si stacca un pezzo |
| Un'incisione, una linea tra pannelli, un vuoto stretto ma regolare | `keep`, se il programma l'ha riempita e il dettaglio conta: i forellini sul fondo li chiude poi la riparazione |
| La sezione prima e dopo è uguale, o la differenza non si vede da fuori | niente |

Due parti unite con il solco ancora visibile, come due dita chiuse sullo stesso manico, di solito vanno bene: in stampa sono più robuste e si leggono comunque.

`split` taglia solo i contatti leggeri. Dove le parti sono attaccate in profondità non cambia nulla e la zona torna com'era in origine, fessure comprese, quindi spesso peggio dell'automatico. Se il titolo della tavola dice che si taglierebbero troppi attacchi, sceglilo solo se l'utente vuole proprio quelle parti separate.

Per i fori, la soglia automatica è solo la misura: fino a 1 mm si chiudono, gli altri restano. Correggila guardando la forma:

- **Tienilo** (`keep`) se è un occhiello, l'anello di una catena, la maglia di una rete, il vuoto di una treccia, un foro per una vite. Un indizio forte è la ripetizione: fori simili in fila o a griglia sono voluti, e vanno trattati tutti allo stesso modo, sopra e sotto la soglia. Sotto il vuoto minimo (`min_gap_mm` nell'elenco) in stampa si chiuderebbe comunque: lascialo chiudere.
- **Chiudilo** (`close`) se è una fessura storta tra due superfici che si sfiorano, anche se supera 1 mm.
- **In una zona da unire non tenere fori.** Il programma protegge un foro da tenere insieme a tutto il vuoto in cui passa, quindi basta un foro per fermare l'unione. Scegli una cosa o l'altra: se unisci una treccia alla testa, le sue aperture diventano fossette e il disegno resta.
- **Giallo**: nella maggior parte dei casi era una fessura ed è giusto così. Se era un vuoto voluto, `keep`.

**Quando non sai, chiedi.** Il caso tipico è un vuoto che può essere voluto o no: solo l'utente sa che cosa aveva in mente. Fai una domanda sola con tutti i dubbi, e per ognuno di' che cosa vedi, che cosa faresti e il percorso dell'immagine. Intanto applica le scelte sicure.

**Dettagli e base** non si correggono con le scelte ma con due opzioni:

- Un dettaglio che si leggeva e ora non si legge più: `--quality detailed`. Conserva di più e cambia solo il numero di facce, quindi usala senza chiedere e dillo alla fine. Usala anche nel dubbio, se l'utente ha chiesto di conservare scritte o disegni. Se `tolerance_mm` è già 0,02 non proporre valori più piccoli: in una prova 0,01 ha più che raddoppiato le facce senza differenze visibili. Indica all'utente `details.png` e lascia giudicare a lui.
- Il modo di ridurre le facce si sceglie con `--reduction`: lascia `precise`, che è il predefinito e il più fedele. Passa a `fast` solo se l'utente ha fretta o vuole un risultato come quello delle versioni precedenti.
- La base: in `<nome>_report.json`, `result.base.first_layer_ratio` è la parte che entra nel primo strato, e a filamento sotto 0,8 c'è un avviso. Se il pezzo dovrebbe avere una base piana, proponi `--flatten planes`. Sposta la superficie, al massimo di 0,2 mm, anche nelle altre zone piane: **serve il sì dell'utente**. Se invece poggia su piedi, suole o ruote, spianare di solito non basta. Riferisci all'utente di quanto può abbassare il modello sotto il piano nello slicer: è scritto nell'avviso e in `result.base.sink_mm`.

## 5. Applicare

Tutte le scelte in un comando solo, perché ognuno rifà la riparazione. Anche questo in background:

```bash
python -m meshclean "out/drago_review" --choose zone5=join zone13=split hole36=keep hole51=close --pictures
```

Zone: `join`, `split`, `keep`, `auto`. Fori: `keep`, `close`, `auto`. `auto` annulla una scelta. I numeri sono quelli delle immagini e non cambiano finché la cartella `_review` è la stessa. La diagnosi non si ripete e i file finali vengono riscritti.

Le opzioni invece valgono solo ripartendo dal file del modello: con una cartella `_review` vengono ignorate. Se ti servono `--quality` o `--flatten`, prima salva le scelte con `--choose`, poi rilancia il comando del primo giro con le opzioni in più: le scelte si riprendono da sole. Metti insieme tutte le opzioni, perché si rifà anche la diagnosi:

```bash
python -m meshclean "/percorso/drago.glb" --size 180 --process filament --quality detailed --flatten planes --pictures
```

## 6. Verificare

Una scelta è un tentativo, non una garanzia: `join` riempie solo i vuoti stretti, e un `split` può lasciare la zona peggio di prima. Riapri le tavole delle zone che hai cambiato e confronta con prima:

- in `pictures.json`, `done` dice se la zona è stata cambiata e `holes_after` quanti fori restano attorno; `blocked` è la parte della zona rimasta ferma per non chiudere un foro da tenere; `now` dice se un foro è `open`, `closed` o `gone`. Un foro da tenere che risulta `gone` è stato chiuso da una zona vicina;
- in `<nome>_report.json`, `result.components` è il numero di pezzi: se è aumentato, uno `split` ha staccato qualcosa;
- `details.png`: se hai cambiato la qualità o la spianatura, controlla che i dettagli siano tornati leggibili e che un'incisione bassa non sia stata spianata;
- `warnings`, sempre nel rapporto. Il più importante è quello sui **pezzi staccati**: un'ala o uno zaino che sembrano attaccati, ma sono sospesi a mezzo millimetro dal corpo, in stampa si separano. `join` aiuta solo se lì c'è una zona; altrimenti va corretto nel programma di modellazione, quindi dillo all'utente in cima al resoconto.

Se una scelta ha peggiorato le cose, rimettila su `auto`. **Al massimo tre giri** di `--choose`, il primo compreso: se dopo una zona non è ancora a posto, il programma lì non ci arriva, e altri tentativi fanno solo perdere tempo. Dillo all'utente e lascia la versione migliore.

## 7. Chiudere

Racconta all'utente, in poche righe e nella sua lingua:

- i file pronti e dove sono;
- le scelte che hai fatto, una per riga, con il motivo: «zona 5, unita: la treccia sfiorava il copricapo e lasciava 33 forellini»;
- quello su cui non sei sicuro o che non è venuto bene, con il percorso dell'immagine;
- gli avvisi del rapporto che contano per lui, per esempio pareti troppo sottili o una base che non poggia bene.

Non dire che il modello è perfetto per la stampa: di' che cosa hai controllato. L'anteprima nello slicer resta da fare a lui. Se vuole cambiare una scelta può dirtelo, oppure aprire la pagina con `python -m meshclean "out/drago_review"`.

# Dataset Guide

## Idea

Il dataset finale non duplica le immagini. Usa invece manifest CSV che collegano tre elementi:

```text
immagine rover S5Mars -> posa rover PLACES -> crop orbitale PLACES
```

Questa scelta evita copie inutili: piu' immagini rover possono condividere lo stesso crop overhead quando appartengono alla stessa posa.

## File necessari per usare il dataset

Per addestrare una baseline servono solo:

```text
s5mars/
visual_orbit/crops/orbital_map_1024/
curiosity/final_splits_with_overhead/train_general_final.csv
curiosity/final_splits_with_overhead/val_general_final.csv
curiosity/final_splits_with_overhead/test_general_final.csv
```

I file `s5mars/` e `visual_orbit/crops/` sono dati locali pesanti e non sono pensati per stare su Git.

## Recupero dei file da una riga CSV

Per ogni riga:

```text
image_relpath    -> immagine rover RGB
mask_relpath     -> mask semantica S5Mars
overhead_relpath -> crop orbitale corrispondente
```

I path sono relativi alla root del progetto.

## Split finali

Gli split finali sono in:

```text
curiosity/final_splits_with_overhead/
```

La baseline consigliata usa:

```text
train_general_final.csv
val_general_final.csv
test_general_final.csv
```

Il subset horizon e' utile come esperimento separato:

```text
train_horizon_loose_final.csv
train_horizon_strict_final.csv
val_horizon_strict_final.csv
test_horizon_strict_final.csv
```

## Numeri attuali

Dataset generale:

```text
train: 2631 immagini rover
val:    249 immagini rover
test:   250 immagini rover
```

Subset horizon:

```text
train loose:  425 immagini rover
train strict: 285 immagini rover
val strict:    16 immagini rover
test strict:   98 immagini rover
```

Crop overhead unici:

```text
246 crop orbitali 1024x1024
```

## File intermedi

I manifest intermedi in `mapping/s5mars_manifest_stage*.csv` servono solo per ricostruire la pipeline. Per allenare un modello non sono necessari.


# Diario Di Avanzamento Del Progetto

Aggiornato al 21 marzo 2026.

Questo documento riassume in modo discorsivo il lavoro svolto finora nel progetto di tesi sulla localizzazione cross-view di un rover marziano. L'obiettivo generale e' studiare e replicare, adattandola ai dati disponibili, una rete siamese per associare immagini acquisite da un rover a porzioni di mappa orbitale.

L'idea di partenza e' ispirata al paper "Planetary Rover Localisation via Surface and Orbital Image Matching", in cui una immagine ground-level del rover e una sezione bird-view della superficie vengono processate da una Siamese Neural Network. I due rami della rete condividono i pesi e producono due embedding confrontabili nello stesso spazio. La distanza euclidea tra questi embedding viene poi usata come misura di similarita': coppie corrette devono avere distanza piccola, coppie non corrispondenti devono avere distanza piu' alta.

## Obiettivo Tecnico

Il progetto cerca di costruire una baseline funzionante per il problema:

```text
immagine rover + crop orbitale -> distanza di matching
```

Il modello deve imparare che:

```text
coppia positiva:
  immagine rover e crop orbitale corrispondono alla stessa posa
  la distanza tra embedding deve essere bassa

coppia negativa:
  immagine rover e crop orbitale non corrispondono
  la distanza tra embedding deve essere alta
```

La formulazione scelta e' quindi coerente con una contrastive loss a coppie, non con una classificazione tradizionale tramite softmax.

## Costruzione Del Dataset

Una parte importante del lavoro e' stata la costruzione del dataset cross-view. Il progetto usa immagini rover dal dataset S5Mars e crop orbitali estratti dalla mappa orbitale associata all'area di Curiosity. Invece di duplicare fisicamente i dati, e' stata adottata una struttura manifest-based: i CSV finali contengono i path relativi alle immagini rover, alle mask e ai crop orbitali.

La struttura principale e':

```text
s5mars/
  immagini rover e mask semantiche.

visual_orbit/crops/orbital_map_1024/
  crop orbitali generati localmente.

mapping/final_splits_with_overhead/
  CSV finali per train, validation e test.
```

I CSV principali sono:

```text
train_general_final.csv
val_general_final.csv
test_general_final.csv
```

Ogni riga del CSV rappresenta una associazione tra una immagine rover e il crop orbitale corrispondente:

```text
image_relpath       immagine rover
overhead_relpath    crop orbitale
pose_id             identificatore della posa rover
loc_easting         coordinata metrica Est
loc_northing        coordinata metrica Nord
```

Il dataset generale contiene attualmente:

```text
train: 2631 immagini rover
val:    249 immagini rover
test:   250 immagini rover
```

Un punto emerso durante gli esperimenti e' che il numero di immagini rover e' maggiore del numero di crop orbitali unici. Nel train ci sono circa 188 crop/pose orbitali unici. Questo significa che molte immagini rover condividono lo stesso crop orbitale. Dal punto di vista del training, quindi, la diversita' reale del lato orbitale e' piu' piccola di quanto il numero totale di righe possa far pensare.

## Pipeline Per I Crop Orbitali

La pipeline dati e' stata organizzata con vari script in `scripts/`. Questi script costruiscono il manifest S5Mars, leggono le label PDS, collegano le immagini alle pose di localizzazione, applicano filtri visivi e generano gli split finali.

La pipeline indicativa e':

```powershell
python scripts/build_s5mars_manifest.py
python scripts/enrich_manifest_from_labels.py
python scripts/join_manifest_with_localization.py
python scripts/score_mask_visual_quality.py
python scripts/create_final_splits.py
python scripts/extract_orbital_crops.py
python scripts/build_preview_index.py
```

Durante il lavoro e' stato individuato un crop orbitale PNG corrotto:

```text
visual_orbit/crops/orbital_map_1024/site_28_drive_1374_pose_-1_crop1024.png
```

L'errore compariva durante il training come `image file is truncated`. Il crop e' stato eliminato e rigenerato con `scripts/extract_orbital_crops.py`. Dopo la rigenerazione e' stata fatta una verifica su tutti i crop orbitali unici usati nei CSV finali:

```text
246 crop overhead controllati
0 corrotti
0 mancanti
```

Questo passaggio e' stato utile per distinguere i problemi di dati dai problemi del modello.

## Modello Siamese Implementato

Il modello si trova in:

```text
src/model.py
```

La struttura attuale segue abbastanza da vicino la descrizione del paper. Il backbone e' MobileNetV2 pre-addestrato su ImageNet. Lo stesso encoder viene applicato sia all'immagine ground sia al crop overhead, quindi i due rami condividono pesi e bias.

Il flusso e':

```text
input image
  -> MobileNetV2 features
  -> Global Average Pooling
  -> fully-connected projector
  -> L2 normalization
  -> embedding
```

Le due immagini producono due embedding normalizzati. La rete calcola poi la distanza euclidea tra questi embedding tramite `F.pairwise_distance`.

Questo e' coerente con la parte del paper in cui si parla di:

- MobileNetV2 pre-trained;
- Global Average Pooling;
- fully-connected layers;
- L2 normalization;
- Euclidean distance;
- pairwise contrastive loss.

Una differenza ancora presente e' che il paper cita anche livelli di dropout dopo i fully-connected layers, mentre il modello attuale non li include ancora. Questa e' una delle prossime modifiche candidate, soprattutto perche' gli esperimenti hanno mostrato overfitting.

## Evoluzione Del Dataset PyTorch

Il dataset PyTorch e' implementato in:

```text
src/dataset.py
```

All'inizio il dataset caricava solo coppie positive: per ogni riga del CSV veniva restituita l'immagine rover insieme al crop orbitale corretto. Questo era sufficiente per controllare che i file venissero letti correttamente, ma non era sufficiente per allenare una rete con contrastive loss, perche' la loss richiede sia esempi positivi sia esempi negativi.

Il dataset e' stato quindi trasformato in un dataset contrastivo. Ora, per ogni riga originale, vengono creati due sample:

```text
sample positivo:
  ground = immagine rover della riga
  overhead = crop orbitale corretto
  label = 1.0

sample negativo:
  ground = immagine rover della riga
  overhead = crop orbitale di un'altra posa
  label = 0.0
```

Di conseguenza:

```text
len(dataset) = numero_righe_csv * 2
```

Ogni sample restituisce anche informazioni utili per il debug, come `pose_id`, `overhead_pose_id`, `ground_path`, `overhead_path`, `easting` e `northing`.

## Problema Delle Coppie Negative

Un punto importante emerso durante la discussione e' che non basta scegliere una riga con `pose_id` diverso per ottenere una vera coppia negativa. I crop orbitali sono grandi e possono sovrapporsi. Due pose diverse ma vicine possono generare crop differenti che includono comunque la posizione del rover. In quel caso il dataset produrrebbe una falsa negativa:

```text
label = 0
ma il crop contiene ancora, almeno parzialmente, l'area corretta
```

Questo e' problematico per la contrastive loss, perche' il modello riceve l'istruzione di allontanare embedding che in realta' potrebbero essere geograficamente correlati.

Per ridurre questo problema, il negative sampling e' stato modificato. Ora una negativa deve soddisfare:

```text
pose_id diverso
distanza metrica tra le pose >= min_negative_distance
```

La distanza viene calcolata usando `loc_easting` e `loc_northing`:

```text
sqrt((easting_a - easting_b)^2 + (northing_a - northing_b)^2)
```

Il valore di default e':

```text
min_negative_distance = 100 metri
```

In training la negativa viene scelta casualmente tra candidati validi, mentre in validation viene scelta in modo deterministico. Questa scelta serve a mantenere la validation riproducibile: se anche la validation campionasse random, le metriche cambierebbero leggermente a ogni epoca per motivi non legati al modello.

## Training E Loss

Il training e' implementato in:

```text
src/train_crossview.py
```

La loss implementata e' la pairwise contrastive loss:

```text
L = l * d^2 + (1 - l) * max(m - d, 0)^2
```

Dove:

```text
l = 1 per coppie positive
l = 0 per coppie negative
d = distanza euclidea tra gli embedding
m = margin
```

Se la coppia e' positiva, la loss spinge la distanza verso zero. Se la coppia e' negativa, la loss penalizza il modello solo quando la distanza e' minore del margin.

Oltre alla loss, viene calcolata una accuracy semplice usando una soglia sulla distanza:

```text
distanza <= 0.5 -> predizione positiva
distanza > 0.5  -> predizione negativa
```

Questa metrica e' utile come indicazione iniziale, ma non e' ancora una metrica finale di localizzazione. Poiche' gli embedding sono L2-normalizzati, la distanza puo' variare in un range piu' ampio, e la soglia 0.5 potrebbe non essere ottimale per questo dataset.

## Validation E Checkpoint

Lo script di training e' stato esteso per includere una validation dopo ogni epoca. Il loop ora segue questa struttura:

```text
per ogni epoca:
  allena sul train set
  valuta sul validation set
  stampa metriche train e val
  salva checkpoint
```

Durante la validation il modello viene messo in `eval()` e viene usato `torch.no_grad()`. Non vengono quindi aggiornati i pesi.

Lo script salva:

```text
last.pt
epoch_XXX.pt
best.pt
```

`last.pt` contiene l'ultimo checkpoint disponibile. `epoch_XXX.pt` mantiene uno snapshot per ogni epoca. `best.pt` viene sovrascritto ogni volta che la validation loss migliora, quindi rappresenta il miglior modello osservato secondo la validation.

Ogni checkpoint contiene:

```python
{
    "epoch": ...,
    "model_state_dict": ...,
    "optimizer_state_dict": ...,
    "train_loss": ...,
    "train_acc": ...,
    "val_loss": ...,
    "val_acc": ...,
    "val_pos_dist": ...,
    "val_neg_dist": ...,
    "args": ...
}
```

## Diagnostica Sulle Distanze

Dopo i primi risultati e' stato chiaro che la sola accuracy non bastava a capire cosa stesse succedendo. Per questo sono state aggiunte due metriche:

```text
val_pos_dist
val_neg_dist
```

Queste indicano rispettivamente la distanza media delle coppie positive e delle coppie negative in validation.

L'interpretazione desiderata e':

```text
val_pos_dist < val_neg_dist
```

Se invece le due distanze sono quasi uguali, il modello non sta separando correttamente positive e negative. Se la differenza e' molto piccola, anche una soglia diversa potrebbe non essere sufficiente.

## Esecuzione Su Colab E Lightning AI

In locale il training su CPU e' risultato troppo lento. Per questo e' stato configurato un workflow su Colab e successivamente provato anche su Lightning AI.

Per Colab e' stato creato un archivio:

```text
mars_crossview_training_data.tar
```

L'archivio contiene solo i dati necessari al training:

```text
s5mars/
mapping/final_splits_with_overhead/
visual_orbit/crops/orbital_map_1024/
```

La dimensione e' circa:

```text
1.61 GB
```

Il motivo dell'archivio e' evitare di leggere migliaia di immagini direttamente da Google Drive, cosa che rendeva il training molto lento. Il notebook copia il tar in `/content`, lo estrae in `/content/mars_data` e poi lancia il training leggendo da disco locale temporaneo.

Il notebook nel repository e':

```text
notebook/MarsCrossViewLocalization.ipynb
```

Il notebook e' stato aggiornato per:

- montare Google Drive;
- clonare o aggiornare il repo;
- copiare ed estrarre il tar solo se i dati non sono gia' presenti in `/content`;
- lanciare il training con path espliciti;
- salvare i checkpoint su Drive.

Su Lightning AI e' stato verificato che lo script funziona se le cartelle dati sono presenti nella root del progetto oppure se si passa correttamente `--root-dir`.

## Esperimenti E Risultati

### Sanity Check Iniziale

Prima del training vero e' stato eseguito un controllo su un batch. Il modello riceveva correttamente:

```text
ground:   [batch, 3, 224, 224]
overhead: [batch, 3, 224, 224]
label:    [batch]
```

La rete produceva una distanza per ogni coppia, e la contrastive loss restituiva uno scalare valido. Questo ha confermato che dataset, modello e loss erano collegati correttamente.

### Primo Training Da 3 Epoche

Un primo training breve su GPU ha dato:

```text
Epoch 1/3 - loss: 0.2039 - acc: 0.7085
Epoch 2/3 - loss: 0.1392 - acc: 0.8298
Epoch 3/3 - loss: 0.1066 - acc: 0.8794
```

Questo risultato era positivo come sanity check: il modello riusciva effettivamente a ottimizzare sul training set.

### Training Da 20 Epoche Con Validation

Successivamente e' stato lanciato un training da 20 epoche con validation. I risultati hanno mostrato un forte overfitting:

```text
Epoch 1/20  - train_loss: 0.2066 - train_acc: 0.7007 - val_loss: 0.2815 - val_acc: 0.5000
Epoch 10/20 - train_loss: 0.0256 - train_acc: 0.9812 - val_loss: 0.3759 - val_acc: 0.4883
Epoch 20/20 - train_loss: 0.0107 - train_acc: 0.9941 - val_loss: 0.3564 - val_acc: 0.4991
```

Il modello impara molto bene il train set, ma la validation resta circa al livello casuale. Questo significa che la rete, nella configurazione attuale, non sta generalizzando su pose non viste.

### Diagnostica Distanze Prima Del Nuovo Negative Sampling

Le distanze medie in validation erano:

```text
Epoch 1/3 - val_pos_dist: 0.5533 - val_neg_dist: 0.5712
Epoch 2/3 - val_pos_dist: 0.5173 - val_neg_dist: 0.5281
Epoch 3/3 - val_pos_dist: 0.4863 - val_neg_dist: 0.4946
```

Il segnale e' nella direzione giusta, perche' `val_pos_dist` e' leggermente minore di `val_neg_dist`, ma la differenza e' molto piccola. Questo spiega perche' la validation accuracy resta vicina a 0.5.

### Diagnostica Dopo Negative Sampling Con Distanza Minima

Dopo aver introdotto negative random con distanza minima 100m:

```text
Epoch 1/3 - train_loss: 0.1831 - train_acc: 0.7297 - val_loss: 0.2788 - val_acc: 0.5024 - val_pos_dist: 0.6518 - val_neg_dist: 0.6724
Epoch 2/3 - train_loss: 0.1096 - train_acc: 0.8660 - val_loss: 0.3356 - val_acc: 0.5328 - val_pos_dist: 0.7368 - val_neg_dist: 0.7320
Epoch 3/3 - train_loss: 0.0977 - train_acc: 0.8767 - val_loss: 0.3612 - val_acc: 0.4976 - val_pos_dist: 0.7923 - val_neg_dist: 0.7981
```

Il nuovo sampling cambia il comportamento, ma non risolve la generalizzazione. Le distanze positive e negative restano troppo vicine e la validation accuracy rimane sostanzialmente casuale.

## Interpretazione Dei Risultati

Il risultato piu' importante finora e' che la pipeline tecnica funziona, ma la generalizzazione non e' ancora soddisfacente.

Il modello e' capace di imparare il training set:

```text
train_acc arriva fino a circa 0.99
train_loss scende molto
```

Pero' non riesce ancora a distinguere correttamente le coppie positive e negative in validation:

```text
val_acc resta circa 0.50
val_pos_dist e val_neg_dist sono quasi sovrapposte
```

Questo suggerisce che il problema non e' semplicemente un bug nel training loop, ma riguarda la difficolta' del task, la dimensione effettiva del dataset, la qualita' delle negative e la capacita' del modello di imparare feature cross-view robuste.

## Limiti Attuali

I principali limiti identificati sono:

1. Pochi crop orbitali unici rispetto al numero di immagini rover.
2. Molte immagini rover condividono lo stesso crop, quindi il modello puo' memorizzare pattern specifici.
3. Le immagini rover sono prospettiche, mentre i crop orbitali sono top-down.
4. Le positive sono poche e le negative possono essere ambigue.
5. Il projector non include ancora dropout, anche se il paper lo menziona.
6. La metrica di accuracy a soglia 0.5 potrebbe non essere sufficiente.
7. Non sono ancora state implementate metriche retrieval/top-k, che sarebbero piu' vicine al problema finale di localizzazione.

## Prossimi Passi Consigliati

Il prossimo passo piu' naturale e' aggiungere regolarizzazione al modello, in particolare dropout nel projector fully-connected, come indicato anche dalla descrizione del paper. In parallelo ha senso ridurre il learning rate, ad esempio provando:

```text
lr = 5e-5
```

Un'altra prova utile e' congelare inizialmente MobileNetV2 e allenare solo il projector. Questo puo' evitare che il backbone pre-addestrato venga adattato troppo velocemente a un dataset piccolo.

In seguito si puo' estendere il negative pool usando crop orbitali non accoppiati a immagini rover. Questi crop non possono generare positive, ma possono essere usati come negative addizionali. Questo aumenterebbe la varieta' del lato orbitale e potrebbe ridurre l'overfitting.

Infine sara' necessario passare da una semplice binary accuracy a una valutazione piu' vicina alla localizzazione:

```text
top-1 accuracy
top-5 accuracy
rank del crop corretto
retrieval tra molti crop candidati
```

Il test set deve rimanere inutilizzato fino alla fine, dopo aver scelto architettura e iperparametri sulla validation.

## Stato Attuale

In sintesi, ad oggi sono stati completati:

```text
dataset manifest-based
crop overhead associati alle pose
rete siamese MobileNetV2
contrastive loss
generazione coppie positive/negative
negative sampling con distanza minima
training loop
validation loop
checkpoint last/epoch/best
diagnostica distanze positive/negative
setup Colab e Lightning AI
```

Il progetto e' quindi in una fase in cui la pipeline sperimentale e' funzionante, ma il modello base mostra overfitting e non generalizza ancora in modo soddisfacente. La prossima fase dovra' concentrarsi su regolarizzazione, miglioramento delle negative e valutazione retrieval.


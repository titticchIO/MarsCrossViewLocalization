import os
import csv
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


def get_transform(is_train):
    # MobileNetV2 pre-addestrata si aspetta la normalizzazione in stile ImageNet.
    normalize = transforms.Normalize(
        mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
    )
    base_transform = transforms.Compose(
        [
            # Porta sia immagini rover sia crop orbitali alla dimensione fissa usata dal modello.
            transforms.Resize(
                (224, 224)
            ),  # Forza brutalmente il riquadro senza pensare alle proporzioni
            # Converte l'immagine PIL RGB in tensore float con forma [canali, altezza, larghezza].
            transforms.ToTensor(),
            # Centra e scala ogni canale RGB usando le statistiche ImageNet.
            normalize,
        ]
    )

    # Ground e overhead usano per ora la stessa pipeline di preprocessing.
    return base_transform, base_transform


class MarsCrossViewDataset(Dataset):
    def __init__(
        self,
        csv_file,
        root_dir,
        is_train=False,
        include_negatives=True,
        cache_manifest=None,
    ):
        self.data = pd.read_csv(csv_file)
        self.is_train = is_train
        self.root_dir = root_dir
        self.include_negatives = include_negatives
        self.cache_manifest = cache_manifest
        self.cache_paths = self._load_cache_manifest(cache_manifest)
        self.ground_transform, self.overhead_transform = get_transform(is_train)
        self.crops_ids = self.data["crop_id"].astype(str).tolist()
        self.easting = self.data["easting"].tolist()
        self.northing = self.data["northing"].tolist()
        self.loc_site = self.data["loc_site"].tolist()

    def _load_cache_manifest(self, cache_manifest):
        if not cache_manifest:
            return {}

        cache_paths = {}
        with open(cache_manifest, "r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                cache_paths[row["original_relpath"]] = row["cache_relpath"]
        return cache_paths

    def _resolve_image_path(self, relpath):
        if relpath in self.cache_paths:
            return self.cache_paths[relpath]
        return os.path.join(self.root_dir, relpath)

    def __len__(self):
        if self.include_negatives:
            return len(self.data) * 2
        return len(self.data)

    def _get_negative_index(self, base_index):
        # Indice della riga di partenza: la foto rover resta quella di base,
        # mentre il crop orbitale verra' preso da un'altra riga.
        base_crop_id = self.crops_ids[base_index]

        # Scorriamo le righe successive in modo deterministico.
        # Questa strategia va bene per validation/test, perche' produce sempre
        # gli stessi negativi e quindi metriche confrontabili tra run diverse.
        for offset in range(1, len(self.data)):
            # Il modulo (%) fa ripartire la ricerca dall'inizio del dataset
            # quando arriviamo oltre l'ultima riga.
            candidate_index = (base_index + offset) % len(self.data)

            # Un negativo deve riferirsi a una posizione/crop diversa dalla base.
            # Nella versione Perseverance questa condizione andra' basata su crop_id.
            if self.crops_ids[candidate_index] != base_crop_id:
                return candidate_index

        # Se non troviamo nessuna riga diversa, non possiamo costruire coppie negative.
        raise ValueError(
            "Cannot build a negative pair: all rows have the same crop_id."
        )

    def __getitem__(self, index):
        # Con include_negatives=True ogni riga del CSV produce due sample:
        # indice pari = coppia positiva, indice dispari = coppia negativa.
        if self.include_negatives:
            # Due indici consecutivi condividono la stessa foto rover di base:
            # dataset[0] e dataset[1] usano entrambi la riga 0, dataset[2] e
            # dataset[3] usano entrambi la riga 1, e cosi' via.
            base_index = index // 2
            is_positive = index % 2 == 0
        else:
            # Se i negativi sono disattivati, ogni riga genera solo la coppia corretta.
            base_index = index
            is_positive = True

        # Riga base: contiene la foto rover e il crop orbitale corretto.
        row = self.data.iloc[base_index]
        overhead_row = row
        if not is_positive:
            # Per una coppia negativa teniamo la foto rover della riga base,
            # ma prendiamo il crop orbitale da un'altra riga.
            overhead_row = self.data.iloc[self._get_negative_index(base_index)]

        # Path della foto rover e del crop orbitale usato nella coppia.
        ground_path = self._resolve_image_path(row["image_relpath"])
        overhead_path = self._resolve_image_path(overhead_row["crop_relpath"])

        # Metadati della riga base e del crop orbitale scelto.
        crop_id = row["crop_id"]
        overhead_crop_id = overhead_row["crop_id"]
        easting = row["easting"]
        northing = row["northing"]
        loc_site = row["loc_site"]
        # Label: 1.0 per coppia corretta, 0.0 per coppia negativa.
        label = torch.tensor(1.0 if is_positive else 0.0, dtype=torch.float32)

        # Carichiamo entrambe le immagini e le forziamo in RGB.
        front_img = Image.open(ground_path).convert("RGB")
        overhead_img = Image.open(overhead_path).convert("RGB")

        # Applichiamo resize, conversione a tensore e normalizzazione ImageNet.
        ground_tensor = self.ground_transform(front_img)
        overhead_tensor = self.overhead_transform(overhead_img)

        # Il training usa soprattutto ground, overhead e label; gli altri campi
        # restano utili per debug, controlli e metriche.
        return {
            "ground": ground_tensor,
            "overhead": overhead_tensor,
            "label": label,
            "crop_id": crop_id,
            "overhead_crop_id": overhead_crop_id,
            "ground_path": ground_path,
            "overhead_path": overhead_path,
            "easting": easting,
            "northing": northing,
            "loc_site": loc_site,
        }


if __name__ == "__main__":
    dataset = MarsCrossViewDataset(
        csv_file="perseverance/1_dataset/mapping/perseverance_splits/train_precise.csv",
        root_dir=".",
        is_train=True,
        include_negatives=True,
        cache_manifest="cache/perseverance_images_manifest.csv",
    )

    positive_sample = dataset[0]
    negative_sample = dataset[1]

    print("--- TEST DATASET PERSEVERANCE ---")
    print(f"Dataset length:         {len(dataset)}")
    print(f"Rows in CSV:            {len(dataset.data)}")

    print("\n--- POSITIVE SAMPLE [0] ---")
    print(f"Label:                  {positive_sample['label'].item()}")
    print(f"Crop ID:                {positive_sample['crop_id']}")
    print(f"Overhead Crop ID:       {positive_sample['overhead_crop_id']}")
    print(f"Is matching crop:       {positive_sample['crop_id'] == positive_sample['overhead_crop_id']}")
    print(f"Ground Tensor Shape:    {positive_sample['ground'].shape}")
    print(f"Overhead Tensor Shape:  {positive_sample['overhead'].shape}")
    print(f"Easting:                {positive_sample['easting']}")
    print(f"Northing:               {positive_sample['northing']}")
    print(f"Site:                   {positive_sample['loc_site']}")

    print("\n--- NEGATIVE SAMPLE [1] ---")
    print(f"Label:                  {negative_sample['label'].item()}")
    print(f"Crop ID:                {negative_sample['crop_id']}")
    print(f"Overhead Crop ID:       {negative_sample['overhead_crop_id']}")
    print(f"Is different crop:      {negative_sample['crop_id'] != negative_sample['overhead_crop_id']}")
    print(f"Ground Tensor Shape:    {negative_sample['ground'].shape}")
    print(f"Overhead Tensor Shape:  {negative_sample['overhead'].shape}")

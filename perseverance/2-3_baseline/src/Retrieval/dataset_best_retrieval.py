import os
import csv
import math
import random
import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from torchvision import transforms


Image.MAX_IMAGE_PIXELS = None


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


def extract_ground_patches(
    image,
    num_patches=5,
    top_ratio=0.10,
    bottom_ratio=0.95,
    patch_aspect_ratio=1.6,
):
    # I mosaic rover sono molto orizzontali: li dividiamo in viste piu' strette
    # invece di schiacciare tutto il panorama in un singolo 224x224.
    if num_patches < 1:
        raise ValueError("num_patches must be >= 1")

    width, height = image.size
    top = int(height * top_ratio)
    bottom = int(height * bottom_ratio)
    top = max(0, min(top, height - 1))
    bottom = max(top + 1, min(bottom, height))

    vertical_crop = image.crop((0, top, width, bottom))
    crop_width, crop_height = vertical_crop.size
    patch_width = int(crop_height * patch_aspect_ratio)
    patch_width = max(1, min(patch_width, crop_width))

    if num_patches == 1 or crop_width == patch_width:
        left_positions = [max(0, (crop_width - patch_width) // 2)] * num_patches
    else:
        max_left = crop_width - patch_width
        left_positions = [
            round(max_left * patch_index / (num_patches - 1))
            for patch_index in range(num_patches)
        ]

    patches = []
    for left in left_positions:
        right = left + patch_width
        patches.append(vertical_crop.crop((left, 0, right, crop_height)))
    return patches


def _float_matches(left, right, tolerance=1e-6):
    return abs(float(left) - float(right)) <= tolerance


def load_ground_patch_manifest(
    ground_patch_manifest,
    num_patches=None,
    top_ratio=None,
    bottom_ratio=None,
    patch_aspect_ratio=None,
):
    # Manifest opzionale con patch rover gia' precomputate in cache.
    if not ground_patch_manifest:
        return {}

    patch_groups = {}
    with open(ground_patch_manifest, "r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            if num_patches is not None and int(row["num_patches"]) != num_patches:
                continue
            if top_ratio is not None and not _float_matches(row["top_ratio"], top_ratio):
                continue
            if bottom_ratio is not None and not _float_matches(row["bottom_ratio"], bottom_ratio):
                continue
            if patch_aspect_ratio is not None and not _float_matches(
                row["patch_aspect_ratio"], patch_aspect_ratio
            ):
                continue

            patch_relpath = row.get("patch_relpath") or row.get("cache_relpath")
            if not patch_relpath:
                continue

            original_relpath = row["original_relpath"]
            patch_index = int(row["patch_index"])
            patch_groups.setdefault(original_relpath, []).append(
                (patch_index, patch_relpath)
            )

    patch_paths = {}
    for original_relpath, patches in patch_groups.items():
        patches = sorted(patches, key=lambda item: item[0])
        if num_patches is not None and len(patches) != num_patches:
            continue
        patch_paths[original_relpath] = [patch_relpath for _, patch_relpath in patches]
    return patch_paths


class MarsCrossViewDataset(Dataset):
    def __init__(
        self,
        csv_file,
        root_dir,
        is_train=False,
        include_negatives=True,
        cache_manifest=None,
        min_negative_distance=100.0,
        negative_sampling_attempts=100,
        hard_negative_prob=1.0,
        ground_mode="single",
        num_ground_patches=5,
        ground_patch_top=0.10,
        ground_patch_bottom=0.95,
        ground_patch_aspect_ratio=1.6,
        ground_patch_manifest=None,
    ):
        # CSV dello split: ogni riga collega una foto rover al suo crop orbitale corretto.
        self.data = pd.read_csv(csv_file)
        # is_train decide se alcune scelte devono essere randomiche, ad esempio i negativi.
        self.is_train = is_train
        # Cartella radice del progetto, usata per risolvere i path relativi del CSV.
        self.root_dir = root_dir
        # Se True il dataset restituisce sia coppie positive sia coppie negative.
        self.include_negatives = include_negatives
        # Distanza minima, in metri, tra posizione corretta e crop negativo preferito.
        self.min_negative_distance = min_negative_distance
        # Numero massimo di tentativi random prima di passare alla ricerca deterministica.
        self.negative_sampling_attempts = negative_sampling_attempts
        # Probabilita' di usare un hard negative pre-generato quando la coppia e' negativa.
        # A 1.0 mantiene il comportamento precedente: se il CSV ha hard negatives, li usa sempre.
        self.hard_negative_prob = hard_negative_prob
        if ground_mode not in {"single", "multipatch"}:
            raise ValueError("ground_mode must be 'single' or 'multipatch'.")
        if num_ground_patches < 1:
            raise ValueError("num_ground_patches must be >= 1.")
        if not 0.0 <= ground_patch_top < ground_patch_bottom <= 1.0:
            raise ValueError("ground patch ratios must satisfy 0 <= top < bottom <= 1.")
        if ground_patch_aspect_ratio <= 0:
            raise ValueError("ground_patch_aspect_ratio must be > 0.")
        self.ground_mode = ground_mode
        self.num_ground_patches = num_ground_patches
        self.ground_patch_top = ground_patch_top
        self.ground_patch_bottom = ground_patch_bottom
        self.ground_patch_aspect_ratio = ground_patch_aspect_ratio
        self.ground_patch_paths = load_ground_patch_manifest(
            ground_patch_manifest=ground_patch_manifest,
            num_patches=num_ground_patches,
            top_ratio=ground_patch_top,
            bottom_ratio=ground_patch_bottom,
            patch_aspect_ratio=ground_patch_aspect_ratio,
        )
        # Manifest opzionale delle immagini gia' ridimensionate in cache.
        self.cache_manifest = cache_manifest
        self.cache_paths = self._load_cache_manifest(cache_manifest)
        # Trasformazioni applicate alle immagini prima di passarle alla rete.
        self.ground_transform, self.overhead_transform = get_transform(is_train)
        # Liste gia' estratte dal dataframe per rendere piu' semplice e veloce
        # il controllo dei negativi.
        self.crops_ids = self.data["crop_id"].astype(str).tolist()
        self.easting = self.data["easting"].tolist()
        self.northing = self.data["northing"].tolist()
        self.loc_site = self.data["loc_site"].tolist()
        self.has_hard_negative_crops = "hard_negative_crop_relpath" in self.data.columns

    def _load_cache_manifest(self, cache_manifest):
        # Se non viene passato un manifest, le immagini verranno lette dai path originali.
        if not cache_manifest:
            return {}

        # Il manifest collega ogni path originale al corrispondente file in cache.
        cache_paths = {}
        with open(cache_manifest, "r", newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                cache_paths[row["original_relpath"]] = row["cache_relpath"]
        return cache_paths

    def _resolve_image_path(self, relpath):
        # Se esiste una versione in cache, usiamo quella per evitare di aprire
        # immagini enormi durante il training.
        if relpath in self.cache_paths:
            return self.cache_paths[relpath]
        # Altrimenti torniamo al file originale indicato nel CSV.
        return os.path.join(self.root_dir, relpath)

    def _load_ground_tensor(self, relpath):
        if self.ground_mode == "single":
            ground_path = self._resolve_image_path(relpath)
            with Image.open(ground_path) as front_img:
                return self.ground_transform(front_img.convert("RGB")), ground_path

        cached_patch_paths = self.ground_patch_paths.get(relpath)
        if cached_patch_paths:
            patch_tensors = []
            for patch_relpath in cached_patch_paths:
                patch_path = os.path.join(self.root_dir, patch_relpath)
                with Image.open(patch_path) as patch_img:
                    patch_tensors.append(self.ground_transform(patch_img.convert("RGB")))
            return torch.stack(patch_tensors, dim=0), "|".join(cached_patch_paths)

        ground_path = os.path.join(self.root_dir, relpath)
        with Image.open(ground_path) as front_img:
            patches = extract_ground_patches(
                image=front_img.convert("RGB"),
                num_patches=self.num_ground_patches,
                top_ratio=self.ground_patch_top,
                bottom_ratio=self.ground_patch_bottom,
                patch_aspect_ratio=self.ground_patch_aspect_ratio,
            )
        patch_tensors = [self.ground_transform(patch) for patch in patches]
        return torch.stack(patch_tensors, dim=0), ground_path

    def __len__(self):
        if self.include_negatives:
            return len(self.data) * 2
        return len(self.data)

    def _distance_between_rows(self, first_index, second_index):
        # Coordinate rover delle due righe, ricavate dallo split/manifest.
        first_easting = self.easting[first_index]
        first_northing = self.northing[first_index]
        second_easting = self.easting[second_index]
        second_northing = self.northing[second_index]

        # Se manca una coordinata non possiamo stimare la distanza in modo affidabile.
        if any(pd.isna(value) for value in [first_easting, first_northing, second_easting, second_northing]):
            return None

        # Distanza euclidea nel sistema metrico easting/northing.
        delta_easting = first_easting - second_easting
        delta_northing = first_northing - second_northing
        return math.sqrt(delta_easting**2 + delta_northing**2)

    def _is_valid_negative(self, base_index, candidate_index):
        # Non basta cambiare riga: il crop negativo deve essere diverso da quello corretto.
        if self.crops_ids[candidate_index] == self.crops_ids[base_index]:
            return False
        # Evitiamo anche lo stesso sito, per ridurre negativi troppo ambigui o vicini.
        if self.loc_site[candidate_index] == self.loc_site[base_index]:
            return False

        # Quando le coordinate sono disponibili, imponiamo una distanza minima.
        distance = self._distance_between_rows(base_index, candidate_index)
        if distance is None:
            # Se la distanza non e' calcolabile, accettiamo comunque il negativo
            # purche' abbia superato i controlli su crop e sito.
            return True
        return distance >= self.min_negative_distance

    def _get_fallback_negative_index(self, base_index):
        # Fallback piu' permissivo: serve solo se la distanza minima non permette
        # di trovare nessun candidato.
        base_crop_id = self.crops_ids[base_index]
        base_site = self.loc_site[base_index]

        for offset in range(1, len(self.data)):
            candidate_index = (base_index + offset) % len(self.data)
            if (
                self.crops_ids[candidate_index] != base_crop_id
                and self.loc_site[candidate_index] != base_site
            ):
                return candidate_index

        raise ValueError(
            "Cannot build a negative pair: all rows have the same crop_id or loc_site."
        )

    def _get_negative_index(self, base_index):
        if len(self.data) < 2:
            raise ValueError("Cannot build a negative pair: dataset has fewer than two rows.")

        # Indice della riga di partenza: la foto rover resta quella di base,
        # mentre il crop orbitale verra' preso da un'altra riga.
        if self.is_train:
            # In training scegliamo negativi random: ogni epoca puo' vedere
            # crop sbagliati diversi per la stessa immagine rover.
            for _ in range(self.negative_sampling_attempts):
                candidate_index = random.randrange(len(self.data))
                if self._is_valid_negative(base_index, candidate_index):
                    return candidate_index

        # Scorriamo le righe successive in modo deterministico.
        # Questa strategia va bene per validation/test, perche' produce sempre
        # gli stessi negativi e quindi metriche confrontabili tra run diverse.
        for offset in range(1, len(self.data)):
            # Il modulo (%) fa ripartire la ricerca dall'inizio del dataset
            # quando arriviamo oltre l'ultima riga.
            candidate_index = (base_index + offset) % len(self.data)

            # Un negativo deve riferirsi a una posizione/crop diversa dalla base.
            # Inoltre preferiamo siti diversi e distanza metrica sufficiente.
            if self._is_valid_negative(base_index, candidate_index):
                return candidate_index

        # Se la regola con distanza minima e' troppo restrittiva, proviamo almeno
        # a trovare un crop su un sito diverso.
        return self._get_fallback_negative_index(base_index)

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
        hard_negative_relpath = None
        hard_negative_crop_id = None
        if not is_positive:
            if (
                self.has_hard_negative_crops
                and random.random() < self.hard_negative_prob
                and pd.notna(row["hard_negative_crop_relpath"])
                and str(row["hard_negative_crop_relpath"]).strip()
            ):
                # Con una certa probabilita' usiamo il crop hard negative gia' generato.
                hard_negative_relpath = row["hard_negative_crop_relpath"]
                hard_negative_crop_id = row.get("hard_negative_crop_id", "hard_negative")
            else:
                # Altrimenti teniamo la foto rover della riga base,
                # ma prendiamo il crop orbitale da un'altra riga.
                overhead_row = self.data.iloc[self._get_negative_index(base_index)]

        # Path della foto rover e del crop orbitale usato nella coppia.
        ground_tensor, ground_path = self._load_ground_tensor(row["image_relpath"])
        if hard_negative_relpath is not None:
            overhead_path = self._resolve_image_path(hard_negative_relpath)
        else:
            overhead_path = self._resolve_image_path(overhead_row["crop_relpath"])

        # Metadati della riga base e del crop orbitale scelto.
        crop_id = row["crop_id"]
        overhead_crop_id = hard_negative_crop_id if hard_negative_crop_id is not None else overhead_row["crop_id"]
        easting = row["easting"]
        northing = row["northing"]
        loc_site = row["loc_site"]
        # Label: 1.0 per coppia corretta, 0.0 per coppia negativa.
        label = torch.tensor(1.0 if is_positive else 0.0, dtype=torch.float32)

        with Image.open(overhead_path) as overhead_img:
            overhead_tensor = self.overhead_transform(overhead_img.convert("RGB"))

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
        min_negative_distance=100.0,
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

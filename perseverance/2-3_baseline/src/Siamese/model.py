import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2


class MobileNetV2Encoder(nn.Module):
    def __init__(
        self,
        embedding_dim=256,
        pretrained=True,
        dropout=0.3,
        trainable_backbone_layers=4,
    ):
        super().__init__()

        # Se pretrained=True carichiamo MobileNetV2 con pesi ImageNet.
        # Se pretrained=False la backbone parte da pesi casuali.
        weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
        backbone = mobilenet_v2(weights=weights)

        self.trainable_backbone_layers = trainable_backbone_layers
        # Usiamo solo la parte convoluzionale di MobileNetV2 come estrattore di feature.
        self.features = backbone.features

        if self.trainable_backbone_layers < 0:
            raise ValueError("trainable_backbone_layers must be >= 0.")
        if self.trainable_backbone_layers > len(self.features):
            raise ValueError(
                f"trainable_backbone_layers must be <= {len(self.features)} "
                "for MobileNetV2."
            )

        # Di base congeliamo tutti i blocchi della backbone.
        self._frozen_feature_blocks = list(self.features)
        for param in self.features.parameters():
            param.requires_grad = False

        # Poi riattiviamo solo gli ultimi blocchi, cosi' il fine-tuning resta controllato.
        if self.trainable_backbone_layers > 0:
            trainable_blocks = list(self.features)[-self.trainable_backbone_layers :]
            self._frozen_feature_blocks = list(self.features)[
                : -self.trainable_backbone_layers
            ]
            for block in trainable_blocks:
                for param in block.parameters():
                    param.requires_grad = True
        # Global Average Pooling: riduce la feature map a un vettore da 1280 valori.
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        # Projector: trasforma le feature MobileNet in un embedding compatto.
        # Il dropout aiuta a ridurre overfitting durante il training.
        self.projector = nn.Sequential(
            nn.Linear(1280, embedding_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(embedding_dim, embedding_dim),
        )

    def train(self, mode=True):
        super().train(mode)
        if mode:
            # I blocchi congelati restano in eval anche durante il training:
            # cosi' le BatchNorm non aggiornano le loro statistiche interne.
            for block in self._frozen_feature_blocks:
                block.eval()
        return self

    def forward(self, x):
        # Estrae feature visive con MobileNetV2.
        x = self.features(x)
        # Riassume ogni canale della feature map con una media globale.
        x = self.pool(x)
        # Converte [batch, canali, 1, 1] in [batch, canali].
        x = torch.flatten(x, 1)
        # Porta le feature nello spazio degli embedding.
        x = self.projector(x)
        # Normalizzazione L2: gli embedding finiscono su una ipersfera di raggio 1,
        # rendendo piu' stabile il confronto tramite distanza euclidea.
        embedding = F.normalize(x, p=2, dim=1)
        return embedding


class CrossViewSiameseNetwork(nn.Module):
    def __init__(
        self,
        embedding_dim=256,
        pretrained=True,
        dropout=0.3,
        trainable_backbone_layers=4,
    ):
        super().__init__()

        # Rete siamese con pesi condivisi: la stessa encoder processa sia
        # l'immagine rover sia il crop orbitale.
        self.encoder = MobileNetV2Encoder(
            embedding_dim, pretrained, dropout, trainable_backbone_layers
        )

    def forward_once(self, x):
        # Passaggio singolo attraverso l'encoder condiviso.
        return self.encoder(x)

    def forward(self, ground, overhead):
        # Calcola l'embedding dell'immagine rover.
        ground_embedding = self.forward_once(ground)
        # Calcola l'embedding del crop orbitale usando gli stessi pesi.
        overhead_embedding = self.forward_once(overhead)

        # Distanza euclidea tra embedding: valori piccoli indicano match migliori.
        distance = F.pairwise_distance(ground_embedding, overhead_embedding, p=2)

        # Restituiamo sia gli embedding sia la distanza per training, debug e metriche.
        return {
            "ground_embedding": ground_embedding,
            "overhead_embedding": overhead_embedding,
            "distance": distance,
        }

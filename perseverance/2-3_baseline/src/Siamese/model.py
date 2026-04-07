import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import MobileNet_V2_Weights, mobilenet_v2


class MobileNetV2Encoder(nn.Module):
    def __init__(self, embedding_dim=256, pretrained=True, dropout=0.3):
        super().__init__()

        # Se pretrained=True carichiamo MobileNetV2 con pesi ImageNet.
        # Se pretrained=False la backbone parte da pesi casuali.
        weights = MobileNet_V2_Weights.DEFAULT if pretrained else None
        backbone = mobilenet_v2(weights=weights)

        # Usiamo solo la parte convoluzionale di MobileNetV2 come estrattore di feature.
        self.features = backbone.features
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
    def __init__(self, embedding_dim=256, pretrained=True, dropout=0.3):
        super().__init__()

        # Rete siamese con pesi condivisi: la stessa encoder processa sia
        # l'immagine rover sia il crop orbitale.
        self.encoder = MobileNetV2Encoder(embedding_dim, pretrained, dropout)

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

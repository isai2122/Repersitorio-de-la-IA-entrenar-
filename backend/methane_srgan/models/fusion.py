"""
Modulo de Fusion Multi-Fuente — INNOVACION CLAVE.

Fusiona datos de multiples satelites e infraestructura:
  - Sentinel-5P: CH4 columnar (7km, la entrada principal)
  - Sentinel-2: RGB/NIR alta resolucion (10m, textura terrestre)
  - Mapas de infraestructura: tuberias, estaciones de compresion
  - Datos de viento: GFS/NOAA (campo vectorial)
  - Topografia: DEM (modelo de elevacion digital)

NASA y GHGSat NO hacen esta fusion multi-fuente.
Esto permite al modelo "saber" donde estan las tuberias
y usar texturas de alta resolucion como guia.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Dict


# ================================================================
#  Cross-Modal Attention — Atencion entre modalidades
#  CH4 baja res atendiende a Sentinel-2 alta res
# ================================================================
class CrossModalAttention(nn.Module):
    """
    Atencion cruzada: CH4 features (query) atienden a
    features de alta resolucion de S2 (key, value).

    Permite que la red "mire" la textura terrestre de S2
    para decidir donde hay infraestructura y plumas.
    """
    def __init__(self, ch4_dim: int, aux_dim: int, out_dim: int,
                 num_heads: int = 4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = out_dim // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Conv2d(ch4_dim, out_dim, 1)
        self.k_proj = nn.Conv2d(aux_dim, out_dim, 1)
        self.v_proj = nn.Conv2d(aux_dim, out_dim, 1)
        self.out_proj = nn.Conv2d(out_dim, out_dim, 1)

        self.norm_q = nn.GroupNorm(1, ch4_dim)
        self.norm_kv = nn.GroupNorm(1, aux_dim)

    def forward(self, ch4_feat: torch.Tensor,
                aux_feat: torch.Tensor) -> torch.Tensor:
        """
        ch4_feat: [B, C1, H, W] features de CH4
        aux_feat: [B, C2, H', W'] features auxiliares (puede ser != size)
        """
        B, C, H, W = ch4_feat.shape
        ch4_n = self.norm_q(ch4_feat)
        aux_n = self.norm_kv(aux_feat)

        # Alinear resolucion auxiliar a CH4
        if aux_n.shape[2:] != (H, W):
            aux_n = F.interpolate(aux_n, size=(H, W), mode='bilinear',
                                  align_corners=False)

        q = self.q_proj(ch4_n)
        k = self.k_proj(aux_n)
        v = self.v_proj(aux_n)

        # Reshape para multi-head attention
        C_out = q.shape[1]
        q = q.reshape(B, self.num_heads, self.head_dim, H * W)
        k = k.reshape(B, self.num_heads, self.head_dim, H * W)
        v = v.reshape(B, self.num_heads, self.head_dim, H * W)

        # Attention con linear complexity via kernel trick
        q = F.elu(q, alpha=1.0) + 1
        k = F.elu(k, alpha=1.0) + 1
        kv = torch.einsum('bhdn,bhen->bhde', k, v)
        qkv = torch.einsum('bhdn,bhde->bhen', q, kv)
        normalizer = torch.einsum('bhdn,bhd->bhn',
                                  q, k.sum(dim=-1)).unsqueeze(2)
        out = qkv / (normalizer + 1e-6)
        out = out.reshape(B, C_out, H, W)

        return ch4_feat + self.out_proj(out)


# ================================================================
#  Infrastructure Encoder — Codifica mapas de infraestructura
# ================================================================
class InfrastructureEncoder(nn.Module):
    """
    Codifica mapas binarios de infraestructura (tuberias, estaciones)
    en features que guian la super-resolucion.

    Input: mapa binario [B, 1, H, W] con 1=infraestructura, 0=fondo
    Output: features [B, C, H, W]
    """
    def __init__(self, out_channels: int = 32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(16, out_channels, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        # Distance transform: generar campo de distancia a infraestructura
        self.dist_conv = nn.Sequential(
            nn.Conv2d(1, 8, 5, padding=2),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(8, out_channels, 3, padding=1),
        )

    def forward(self, infra_map: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(infra_map)
        # Simular distance transform con convolucion
        dist_feat = self.dist_conv(infra_map)
        return feat + dist_feat


# ================================================================
#  Wind Field Encoder — Codifica campo de viento vectorial
# ================================================================
class WindFieldEncoder(nn.Module):
    """
    Codifica campo de viento (U, V) en features utiles
    para guiar la forma de la pluma.

    Input: [B, 2, H, W] — wind_u, wind_v
    Output: [B, C, H, W]
    """
    def __init__(self, out_channels: int = 32):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(2, 16, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(16, out_channels, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )
        # Derivar velocidad y direccion como features adicionales
        self.derived = nn.Sequential(
            nn.Conv2d(2, out_channels, 1),  # speed + direction
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, wind_uv: torch.Tensor) -> torch.Tensor:
        feat = self.encoder(wind_uv)
        # Calcular velocidad y direccion
        u, v = wind_uv[:, 0:1], wind_uv[:, 1:2]
        speed = torch.sqrt(u**2 + v**2 + 1e-8)
        direction = torch.atan2(v, u)
        derived = self.derived(torch.cat([speed, direction], dim=1))
        return feat + derived


# ================================================================
#  Sentinel-2 Feature Extractor — Alta resolucion (10m)
# ================================================================
class S2FeatureExtractor(nn.Module):
    """
    Extrae features de Sentinel-2 RGB/NIR (10m).
    Estas features de textura de alta resolucion guian la SR.

    Input: [B, C_s2, H_s2, W_s2] — bandas S2 (4 = R,G,B,NIR)
    Output: [B, C_out, H_s2, W_s2]
    """
    def __init__(self, in_channels: int = 4, out_channels: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(64, out_channels, 3, padding=1),
        )

    def forward(self, s2: torch.Tensor) -> torch.Tensor:
        return self.net(s2)


# ================================================================
#  Multi-Source Fusion Module — Orquestador principal
# ================================================================
class MultiSourceFusion(nn.Module):
    """
    Fusiona todas las fuentes de datos en un tensor de features
    que alimenta al generador SRGAN.

    Flujo:
    1. Extraer features de cada fuente
    2. Alinear resoluciones
    3. Cross-modal attention: CH4 atiende a cada auxiliar
    4. Fusionar via concatenacion + convolucion

    Esto es LO QUE HACE SUPERIOR al sistema:
    NASA solo usa CH4. Nosotros usamos CH4 + textura + infraestructura + viento.
    """
    def __init__(self, ch4_channels: int = 64,
                 use_s2: bool = True,
                 use_infra: bool = True,
                 use_wind: bool = True,
                 aux_dim: int = 32):
        super().__init__()
        self.use_s2 = use_s2
        self.use_infra = use_infra
        self.use_wind = use_wind

        total_aux = 0

        if use_s2:
            self.s2_encoder = S2FeatureExtractor(4, aux_dim)
            self.s2_attn = CrossModalAttention(ch4_channels, aux_dim,
                                                ch4_channels)
            total_aux += aux_dim

        if use_infra:
            self.infra_encoder = InfrastructureEncoder(aux_dim)
            self.infra_attn = CrossModalAttention(ch4_channels, aux_dim,
                                                   ch4_channels)
            total_aux += aux_dim

        if use_wind:
            self.wind_encoder = WindFieldEncoder(aux_dim)
            self.wind_attn = CrossModalAttention(ch4_channels, aux_dim,
                                                  ch4_channels)
            total_aux += aux_dim

        # Fusion final: combinar CH4 features + todas las cross-attentions
        if total_aux > 0:
            self.fusion = nn.Sequential(
                nn.Conv2d(ch4_channels + total_aux, ch4_channels, 1),
                nn.LeakyReLU(0.2, inplace=True),
                nn.Conv2d(ch4_channels, ch4_channels, 3, padding=1),
            )
        else:
            self.fusion = nn.Identity()

        # Gate aprendido: controla cuanto pesan los auxiliares
        self.gate = nn.Parameter(torch.tensor(0.1))

    def forward(self, ch4_feat: torch.Tensor,
                s2: Optional[torch.Tensor] = None,
                infra_map: Optional[torch.Tensor] = None,
                wind_uv: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        ch4_feat: [B, C, H, W] — features de CH4 del generador
        s2: [B, 4, H_s2, W_s2] — Sentinel-2 RGBN (opcional)
        infra_map: [B, 1, H_i, W_i] — mapa binario infraestructura (opcional)
        wind_uv: [B, 2, H_w, W_w] — campo de viento U,V (opcional)
        """
        aux_feats = []
        attended = ch4_feat

        if self.use_s2 and s2 is not None:
            s2_feat = self.s2_encoder(s2)
            attended = self.s2_attn(attended, s2_feat)
            # Alinear a tamanio de CH4
            s2_aligned = F.interpolate(s2_feat, size=ch4_feat.shape[2:],
                                        mode='bilinear', align_corners=False)
            aux_feats.append(s2_aligned)

        if self.use_infra and infra_map is not None:
            infra_feat = self.infra_encoder(infra_map)
            attended = self.infra_attn(attended, infra_feat)
            infra_aligned = F.interpolate(infra_feat, size=ch4_feat.shape[2:],
                                           mode='bilinear', align_corners=False)
            aux_feats.append(infra_aligned)

        if self.use_wind and wind_uv is not None:
            wind_feat = self.wind_encoder(wind_uv)
            attended = self.wind_attn(attended, wind_feat)
            wind_aligned = F.interpolate(wind_feat, size=ch4_feat.shape[2:],
                                          mode='bilinear', align_corners=False)
            aux_feats.append(wind_aligned)

        if aux_feats:
            combined = torch.cat([attended] + aux_feats, dim=1)
            fused = self.fusion(combined)
            return ch4_feat + self.gate * fused
        else:
            return ch4_feat

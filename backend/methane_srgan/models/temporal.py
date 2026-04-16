"""
Modulo Temporal — ConvLSTM para super-resolucion multi-frame.

La pluma de gas se mueve con el viento. Usando MULTIPLES frames
(dias consecutivos), la red puede:
  1. Rastrear el movimiento de la pluma
  2. Acumular informacion de multiples observaciones (reduce ruido)
  3. Inferir partes ocultas por nubes en un frame usando otros frames
  4. Estimar velocidad y direccion de la pluma

NASA usa frames individuales. Nosotros usamos SECUENCIAS.
Esto es fundamentalmente superior para reducir incertidumbre.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List


# ================================================================
#  ConvLSTM Cell — Celda recurrente convolucional
# ================================================================
class ConvLSTMCell(nn.Module):
    """
    Celula ConvLSTM: combina LSTM (memoria temporal)
    con convoluciones (procesamiento espacial).
    """
    def __init__(self, input_dim: int, hidden_dim: int,
                 kernel_size: int = 3):
        super().__init__()
        self.hidden_dim = hidden_dim
        pad = kernel_size // 2
        # 4 gates: input, forget, cell candidate, output
        self.conv = nn.Conv2d(
            input_dim + hidden_dim, 4 * hidden_dim,
            kernel_size, padding=pad, bias=True
        )
        self._init_weights()

    def _init_weights(self):
        # Inicializacion que favorece "recordar" (forget gate bias > 0)
        nn.init.xavier_uniform_(self.conv.weight)
        if self.conv.bias is not None:
            nn.init.zeros_(self.conv.bias)
            # Bias del forget gate = 1 (recordar por defecto)
            n = self.hidden_dim
            self.conv.bias.data[n:2*n].fill_(1.0)

    def forward(self, x: torch.Tensor,
                state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
                ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """
        x: [B, C_in, H, W]
        state: (h, c) cada uno [B, C_hidden, H, W]
        """
        B, _, H, W = x.shape
        if state is None:
            h = torch.zeros(B, self.hidden_dim, H, W, device=x.device)
            c = torch.zeros(B, self.hidden_dim, H, W, device=x.device)
        else:
            h, c = state

        combined = torch.cat([x, h], dim=1)
        gates = self.conv(combined)

        i, f, g, o = gates.chunk(4, dim=1)
        i = torch.sigmoid(i)  # input gate
        f = torch.sigmoid(f)  # forget gate
        g = torch.tanh(g)     # cell candidate
        o = torch.sigmoid(o)  # output gate

        c_next = f * c + i * g
        h_next = o * torch.tanh(c_next)

        return h_next, (h_next, c_next)


# ================================================================
#  ConvLSTM Stack — Multiples capas ConvLSTM
# ================================================================
class ConvLSTMStack(nn.Module):
    """
    Stack de capas ConvLSTM para procesamiento temporal profundo.
    """
    def __init__(self, input_dim: int, hidden_dims: list,
                 kernel_size: int = 3):
        super().__init__()
        self.n_layers = len(hidden_dims)
        self.cells = nn.ModuleList()
        for i, h_dim in enumerate(hidden_dims):
            in_dim = input_dim if i == 0 else hidden_dims[i - 1]
            self.cells.append(ConvLSTMCell(in_dim, h_dim, kernel_size))

    def forward(self, x_seq: torch.Tensor,
                states: Optional[List] = None
                ) -> Tuple[torch.Tensor, List]:
        """
        x_seq: [B, T, C, H, W] — secuencia temporal
        states: lista de (h, c) para cada capa

        Returns:
            output: [B, T, C_hidden, H, W] — output de ultima capa
            states: estados finales
        """
        B, T, C, H, W = x_seq.shape

        if states is None:
            states = [None] * self.n_layers

        outputs = []
        for t in range(T):
            x_t = x_seq[:, t]
            new_states = []
            for i, cell in enumerate(self.cells):
                x_t, state = cell(x_t, states[i])
                new_states.append(state)
            states = new_states
            outputs.append(x_t)

        output = torch.stack(outputs, dim=1)
        return output, states


# ================================================================
#  Temporal Fusion Module — Fusiona frames temporales
# ================================================================
class TemporalFusionModule(nn.Module):
    """
    Modulo completo de fusion temporal.

    Flujo:
    1. ConvLSTM procesa secuencia de frames
    2. Temporal Attention selecciona frames mas relevantes
    3. Fusion produce un unico feature map mejorado

    Input: secuencia de N frames LR
    Output: feature map fusionado (mejor que cualquier frame individual)
    """
    def __init__(self, feat_dim: int = 64, hidden_dim: int = 64,
                 n_lstm_layers: int = 2):
        super().__init__()
        self.feat_dim = feat_dim

        # ConvLSTM para procesamiento temporal
        self.lstm = ConvLSTMStack(
            feat_dim,
            [hidden_dim] * n_lstm_layers,
            kernel_size=3
        )

        # Temporal Attention: peso adaptativo para cada frame
        self.temporal_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(hidden_dim, hidden_dim // 4),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim // 4, 1),
        )

        # Proyeccion de salida
        self.out_proj = nn.Sequential(
            nn.Conv2d(hidden_dim, feat_dim, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        )

        # Gate para controlar mezcla temporal vs single-frame
        self.gate = nn.Parameter(torch.tensor(0.5))

    def forward(self, feat_seq: torch.Tensor,
                single_feat: Optional[torch.Tensor] = None
                ) -> torch.Tensor:
        """
        feat_seq: [B, T, C, H, W] — secuencia de features
        single_feat: [B, C, H, W] — feature del frame actual (opcional)

        Returns: [B, C, H, W] — feature fusionado
        """
        B, T, C, H, W = feat_seq.shape

        # ConvLSTM
        lstm_out, _ = self.lstm(feat_seq)  # [B, T, hidden, H, W]

        # Temporal attention weights
        weights = []
        for t in range(T):
            w = self.temporal_attn(lstm_out[:, t])  # [B, 1]
            weights.append(w)
        weights = torch.cat(weights, dim=1)  # [B, T]
        weights = F.softmax(weights, dim=1)  # Normalizar

        # Weighted fusion
        fused = torch.zeros(B, lstm_out.shape[2], H, W,
                            device=feat_seq.device)
        for t in range(T):
            fused += weights[:, t:t+1, None, None].expand_as(
                lstm_out[:, t]) * lstm_out[:, t]

        # Proyectar
        fused = self.out_proj(fused)

        # Mezclar con single frame si disponible
        if single_feat is not None:
            fused = self.gate * fused + (1 - self.gate) * single_feat

        return fused


# ================================================================
#  Temporal Consistency Module — Enforce coherencia entre frames
# ================================================================
class TemporalConsistencyModule(nn.Module):
    """
    Asegura que las predicciones SR sean temporalmente coherentes.
    Usa optical flow estimado por viento para alinear frames.
    """
    def __init__(self, channels: int = 64):
        super().__init__()
        # Estimador de flow basado en features
        self.flow_net = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels, channels // 2, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(channels // 2, 2, 3, padding=1),  # dx, dy
            nn.Tanh(),  # Normalizado a [-1, 1]
        )

    def forward(self, feat_t0: torch.Tensor,
                feat_t1: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Alinea feat_t0 a feat_t1 usando flow estimado.
        Returns: (feat_t0_warped, flow)
        """
        B, C, H, W = feat_t0.shape

        # Estimar flow
        combined = torch.cat([feat_t0, feat_t1], dim=1)
        flow = self.flow_net(combined)  # [B, 2, H, W]

        # Escalar flow
        flow = flow * 0.1  # Limitar desplazamiento

        # Crear grid para warping
        grid_y, grid_x = torch.meshgrid(
            torch.linspace(-1, 1, H, device=feat_t0.device),
            torch.linspace(-1, 1, W, device=feat_t0.device),
            indexing='ij'
        )
        grid = torch.stack([grid_x, grid_y], dim=-1).unsqueeze(0)
        grid = grid.expand(B, -1, -1, -1)

        # Aplicar flow
        flow_perm = flow.permute(0, 2, 3, 1)  # [B, H, W, 2]
        warped_grid = grid + flow_perm
        feat_warped = F.grid_sample(feat_t0, warped_grid, mode='bilinear',
                                     padding_mode='border', align_corners=True)

        return feat_warped, flow

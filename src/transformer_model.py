import math

import torch
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):

    def __init__(
        self,
        d_model=64,
        max_seq_len=60,
        dropout=0.1
    ):

        super().__init__()

        if d_model % 2 != 0:
            raise ValueError(
                "d_model must be even."
            )

        self.d_model = int(d_model)
        self.max_seq_len = int(max_seq_len)

        position = torch.arange(
            max_seq_len,
            dtype=torch.float32
        ).unsqueeze(1)

        div_term = torch.exp(
            torch.arange(
                0,
                d_model,
                2,
                dtype=torch.float32
            )
            * (-math.log(10000.0) / d_model)
        )

        pe = torch.zeros(
            max_seq_len,
            d_model,
            dtype=torch.float32
        )

        pe[:, 0::2] = torch.sin(
            position * div_term
        )

        pe[:, 1::2] = torch.cos(
            position * div_term
        )

        # Shape: (1, max_seq_len, d_model)
        pe = pe.unsqueeze(0)

        # Fixed positional information.
        # Stored in state_dict but not trainable.
        self.register_buffer(
            "pe",
            pe,
            persistent=True
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, x):

        seq_len = x.size(1)

        if seq_len > self.max_seq_len:
            raise ValueError(
                "Sequence exceeds maximum length."
            )

        positional_values = self.pe[
            :, :seq_len, :
        ].to(dtype=x.dtype)

        x = x + positional_values

        return self.dropout(x)


class RegimeAdaptiveTransformer(nn.Module):

    def __init__(
        self,
        input_dim=52,
        d_model=64,
        nhead=4,
        num_layers=2,
        dim_feedforward=128,
        dropout=0.1,
        max_seq_len=60,
        head_hidden_dim=32,
        output_dim=1
    ):

        super().__init__()

        if d_model % nhead != 0:
            raise ValueError(
                "d_model must be divisible by nhead."
            )

        self.input_dim = int(input_dim)
        self.d_model = int(d_model)
        self.nhead = int(nhead)
        self.num_layers = int(num_layers)
        self.max_seq_len = int(max_seq_len)
        self.output_dim = int(output_dim)

        self.head_dim = d_model // nhead

        # ---------------------------------------------------
        # Input projection: 52 -> 64
        # ---------------------------------------------------

        self.input_projection = nn.Linear(
            input_dim,
            d_model
        )

        # ---------------------------------------------------
        # Fixed sinusoidal positional encoding
        # ---------------------------------------------------

        self.positional_encoding = (
            SinusoidalPositionalEncoding(
                d_model=d_model,
                max_seq_len=max_seq_len,
                dropout=dropout
            )
        )

        # ---------------------------------------------------
        # Transformer Encoder
        #
        # Each sample is processed independently.
        # Attention is across the temporal dimension.
        # ---------------------------------------------------

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True
        )

        self.encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(d_model),
            enable_nested_tensor=False
        )

        # ---------------------------------------------------
        # Regression head: 64 -> 32 -> 1
        # ---------------------------------------------------

        self.regression_head = nn.Sequential(

            nn.Linear(
                d_model,
                head_hidden_dim
            ),

            nn.GELU(),

            nn.Dropout(dropout),

            nn.Linear(
                head_hidden_dim,
                output_dim
            )
        )

        # Independent initialization of cloned layers.
        self.reset_parameters()

    def reset_parameters(self):

        for module in self.modules():

            if isinstance(module, nn.Linear):

                nn.init.xavier_uniform_(
                    module.weight
                )

                if module.bias is not None:
                    nn.init.zeros_(
                        module.bias
                    )

            elif isinstance(
                module,
                nn.MultiheadAttention
            ):

                if module.in_proj_weight is not None:

                    nn.init.xavier_uniform_(
                        module.in_proj_weight
                    )

                if module.in_proj_bias is not None:

                    nn.init.zeros_(
                        module.in_proj_bias
                    )

            elif isinstance(
                module,
                nn.LayerNorm
            ):

                if module.weight is not None:
                    nn.init.ones_(
                        module.weight
                    )

                if module.bias is not None:
                    nn.init.zeros_(
                        module.bias
                    )

    def validate_input(self, x):

        if x.ndim != 3:

            raise ValueError(
                "Expected input shape "
                "(batch, sequence, features)."
            )

        if x.size(1) != self.max_seq_len:

            raise ValueError(
                f"Expected {self.max_seq_len} "
                f"timesteps, got {x.size(1)}."
            )

        if x.size(2) != self.input_dim:

            raise ValueError(
                f"Expected {self.input_dim} "
                f"features, got {x.size(2)}."
            )

    def encode(self, x):

        self.validate_input(x)

        # (B, 60, 52) -> (B, 60, 64)
        x = self.input_projection(x)

        # Add temporal position information.
        x = self.positional_encoding(x)

        # Bidirectional attention within historical window.
        # No future target data enters this window.
        x = self.encoder(x)

        return x

    def forward(self, x):

        # (B, 60, 64)
        encoded = self.encode(x)

        # Last-token pooling: (B, 64)
        pooled = encoded[:, -1, :]

        # Unbounded continuous return prediction: (B, 1)
        prediction = self.regression_head(pooled)

        return prediction

    def forward_with_intermediates(self, x):

        self.validate_input(x)

        projected = self.input_projection(x)

        positioned = self.positional_encoding(
            projected
        )

        encoded = self.encoder(positioned)

        pooled = encoded[:, -1, :]

        prediction = self.regression_head(
            pooled
        )

        return {
            "input": x,
            "projected": projected,
            "positioned": positioned,
            "encoded": encoded,
            "pooled": pooled,
            "prediction": prediction
        }

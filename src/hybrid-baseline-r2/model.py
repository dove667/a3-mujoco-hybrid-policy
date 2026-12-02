"""A3-sized ACT with sample-level sparse visual routing and decoder FiLM."""
import copy

import torch
from torch import nn
from torch.nn import functional as F

from lerobot.policies.act.modeling_act import ACTPolicy


class VisualExperts(nn.Module):
    def __init__(self, linear1, linear2, dropout, dimension, experts, top_k):
        super().__init__()
        self.experts = nn.ModuleList(
            nn.Sequential(copy.deepcopy(linear1), nn.ReLU(),
                          copy.deepcopy(dropout), copy.deepcopy(linear2))
            for _ in range(experts)
        )
        for expert in self.experts:
            expert[0].reset_parameters()
            expert[3].reset_parameters()
        self.router = nn.Linear(3 * dimension, experts)
        self.top_k = top_k
        self.aux_loss = None

    def forward(self, tokens, task):
        # ACT's encoder uses (sequence, batch, channels), with latent and state first.
        visual = tokens[2:]
        logits = self.router(torch.cat((task, tokens[1], visual.mean(0)), dim=-1)).float()
        if self.training:
            logits = logits + 0.1 * torch.randn_like(logits)
        selected, indices = logits.topk(self.top_k, dim=-1)
        gates = selected.softmax(-1)
        output = torch.zeros_like(visual)
        for expert_id, expert in enumerate(self.experts):
            batch_ids, slots = torch.where(indices == expert_id)
            if batch_ids.numel():
                contribution = expert(visual.index_select(1, batch_ids))
                contribution = contribution * gates[batch_ids, slots].to(contribution.dtype)[None, :, None]
                output = output.index_add(1, batch_ids, contribution.to(output.dtype))

        if self.training:
            probability = logits.softmax(-1)
            frequency = F.one_hot(indices, num_classes=len(self.experts)).float().mean((0, 1))
            balance = len(self.experts) * (frequency * probability.mean(0)).sum()
            entropy = -(probability * logits.log_softmax(-1)).sum(-1).mean()
            weights = torch.stack([expert[0].weight.flatten() for expert in self.experts])
            # FP32 cosine similarity between distinct experts' first projections.
            with torch.autocast(device_type=weights.device.type, enabled=False):
                unit = F.normalize(weights.float(), dim=1)
                overlap = unit @ unit.T
                overlap = overlap - torch.diag_embed(overlap.diagonal())
                orthogonal = overlap.square().sum() / (len(self.experts) * (len(self.experts) - 1))
            self.aux_loss = 0.01 * balance - 0.001 * entropy + 0.001 * orthogonal
        return output


class RoutedEncoderLayer(nn.Module):
    def __init__(self, layer, config, experts, top_k):
        super().__init__()
        self.layer = layer
        self.moe = VisualExperts(layer.linear1, layer.linear2, layer.dropout,
                                 config.dim_model, experts, top_k)

    def forward(self, tokens, pos_embed, task):
        layer = self.layer
        query = tokens + pos_embed
        attended = layer.self_attn(query, query, value=tokens, need_weights=False)[0]
        hidden = layer.norm1(tokens + layer.dropout1(attended))
        shared = layer.linear2(layer.dropout(layer.activation(layer.linear1(hidden[:2]))))
        routed = self.moe(hidden, task)
        return layer.norm2(hidden + layer.dropout2(torch.cat((shared, routed), dim=0)))


class Encoder(nn.Module):
    def __init__(self, original, config, experts, top_k):
        super().__init__()
        self.layers = nn.ModuleList(
            RoutedEncoderLayer(layer, config, experts, top_k) for layer in original.layers
        )
        self.norm = original.norm
        self.task = None
        self.intermediate = []

    def forward(self, x, pos_embed=None):
        self.intermediate = []
        for index, layer in enumerate(self.layers):
            x = layer(x, pos_embed, self.task)
            if index + 1 < len(self.layers):
                self.intermediate.append(x)
        return self.norm(x)


class ConditionedDecoder(nn.Module):
    def __init__(self, original, config, multi_scale):
        super().__init__()
        self.layers = original.layers
        self.norm = original.norm
        dimension = config.dim_model
        self.film = nn.ModuleList(
            nn.Sequential(nn.Linear(dimension, 128), nn.SiLU(), nn.Linear(128, 2 * dimension))
            for _ in self.layers
        )
        for head in self.film:
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)
        self.intermediate_attention = nn.ModuleList(
            nn.MultiheadAttention(dimension, config.n_heads, dropout=config.dropout)
            for _ in range(min(len(self.layers), config.n_encoder_layers - 1) if multi_scale else 0)
        )
        self.task = None
        self.intermediate = []

    def forward(self, x, encoder_out, decoder_pos_embed=None, encoder_pos_embed=None):
        for index, (layer, head) in enumerate(zip(self.layers, self.film, strict=True)):
            gamma, beta = head(self.task).unsqueeze(0).chunk(2, dim=-1)
            query = (1 + gamma) * (x + decoder_pos_embed) + beta
            x = layer.norm1(x + layer.dropout1(
                layer.self_attn(query, query, value=x, need_weights=False)[0]
            ))
            query = x + decoder_pos_embed
            if index < len(self.intermediate_attention):
                features = self.intermediate[index][2:]
                attention = self.intermediate_attention[index]
                query = query + attention(query, features + encoder_pos_embed[2:],
                                          features, need_weights=False)[0]
            attended = layer.multihead_attn(
                query, encoder_out + encoder_pos_embed, encoder_out, need_weights=False
            )[0]
            x = layer.norm2(x + layer.dropout2(attended))
            x = layer.norm3(x + layer.dropout3(layer.linear2(layer.dropout(
                layer.activation(layer.linear1(x))
            ))))
        return self.norm(x)


class A3Policy(ACTPolicy):
    def __init__(self, config, experts=4, top_k=2):
        if (config.pre_norm or not config.use_vae or config.env_state_feature
                or config.feedforward_activation != "relu"):
            raise ValueError("Expected post-norm A3 ACT with VAE and joint state")
        if experts != 0 and (experts < 2 or not 1 <= top_k <= experts):
            raise ValueError("Use at least two experts and a valid top_k")
        super().__init__(config)
        self.task_embedding = nn.Embedding(2, config.dim_model)
        if experts:
            self.model.encoder = Encoder(self.model.encoder, config, experts, top_k)
        self.model.decoder = ConditionedDecoder(self.model.decoder, config, bool(experts))
        if experts:
            self.model.decoder.register_forward_pre_hook(self._supply_intermediate)

    def _supply_intermediate(self, decoder, args):
        decoder.intermediate = self.model.encoder.intermediate

    def set_task(self, ids):
        condition = self.task_embedding(ids)
        self.model.decoder.task = condition
        if isinstance(self.model.encoder, Encoder):
            self.model.encoder.task = condition

    def forward(self, batch, task_ids):
        self.set_task(task_ids)
        loss, metrics = super().forward(batch)
        if isinstance(self.model.encoder, Encoder):
            aux_loss = torch.stack([layer.moe.aux_loss for layer in self.model.encoder.layers]).mean()
            loss = loss + aux_loss
            metrics["moe_aux"] = aux_loss.detach().item()
        return loss, metrics

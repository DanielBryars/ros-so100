"""ACT with a ViT image backbone: the "v" of vACT+ (the CoRL 2026 submission, section 3.2).

Copied from the thesis repo's models/act_vit.py as the reference and cut down to what the paper's vACT+
uses (no completion head, no camera masking by subtask); nothing is imported from that repo.

Against lerobot's ACT: the ResNet-18 feature map is replaced by the patch tokens of torchvision's
ViT-B/16 (ImageNet weights, fine-tuned with the rest). Each picture is resized to 224 x 224 and gives 196
tokens of 16 x 16 pixels, the class token dropped; a linear layer takes them to the model width; each
token gets a learnt position (the same 196 for every camera) plus a learnt embedding per camera. The
encoder sees [latent, joint state, (environment state), patches of camera 1, patches of camera 2].
The environment state is the coordinate token of vACT+ when the trainer is given --coord: the block's
(x, y) through one Linear(2, 512), exactly as lerobot's ACT takes an environment state.

Everything else is lerobot's own: the CVAE encoder, the transformer encoder and decoder, the action
queue and temporal ensembling, and the loss as lerobot's ACTPolicy computes it (so that a run here
differs from a plain-ACT run of train_act.py in the model only).
"""
from collections import deque
from itertools import chain

import einops
import torch
import torch.nn.functional as F
import torchvision
from torch import Tensor, nn

from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTDecoder, ACTEncoder, ACTTemporalEnsembler, create_sinusoidal_pos_embedding
from lerobot.policies.pretrained import PreTrainedPolicy
from lerobot.utils.constants import ACTION, OBS_ENV_STATE, OBS_IMAGES, OBS_STATE

VITS = {'vit_b_16': (torchvision.models.vit_b_16, torchvision.models.ViT_B_16_Weights.IMAGENET1K_V1, 768, 16)}


class ViTBackbone(nn.Module):
    """(B, 3, H, W) pictures -> (B, 196, 768) patch tokens of a torchvision ViT, the class token left out."""

    def __init__(self, name='vit_b_16', pretrained=True):
        super().__init__()
        make, weights, self.hidden_dim, patch = VITS[name]
        self.image_size = 224
        self.num_patches = (self.image_size // patch) ** 2
        self.vit = make(weights=weights if pretrained else None)
        self.vit.heads = nn.Identity()

    def forward(self, x: Tensor) -> Tensor:
        if x.shape[-2:] != (self.image_size, self.image_size):
            x = F.interpolate(x, size=(self.image_size, self.image_size), mode='bilinear', align_corners=False)
        x = self.vit._process_input(x)
        x = torch.cat([self.vit.class_token.expand(x.shape[0], -1, -1), x], dim=1)
        x = x + self.vit.encoder.pos_embedding
        x = self.vit.encoder.ln(self.vit.encoder.layers(self.vit.encoder.dropout(x)))
        return x[:, 1:, :]


class ACTViT(nn.Module):
    def __init__(self, config: ACTConfig, vit_model='vit_b_16'):
        super().__init__()
        self.config = config
        if config.use_vae:
            self.vae_encoder = ACTEncoder(config, is_vae_encoder=True)
            self.vae_encoder_cls_embed = nn.Embedding(1, config.dim_model)
            if config.robot_state_feature:
                self.vae_encoder_robot_state_input_proj = nn.Linear(config.robot_state_feature.shape[0], config.dim_model)
            self.vae_encoder_action_input_proj = nn.Linear(config.action_feature.shape[0], config.dim_model)
            self.vae_encoder_latent_output_proj = nn.Linear(config.dim_model, config.latent_dim * 2)
            n = 1 + config.chunk_size + (1 if config.robot_state_feature else 0)
            self.register_buffer('vae_encoder_pos_enc', create_sinusoidal_pos_embedding(n, config.dim_model).unsqueeze(0))

        self.backbone = ViTBackbone(vit_model, pretrained=config.pretrained_backbone_weights is not None)
        self.encoder_img_feat_input_proj = nn.Linear(self.backbone.hidden_dim, config.dim_model)

        self.encoder = ACTEncoder(config)
        self.decoder = ACTDecoder(config)

        if config.robot_state_feature:
            self.encoder_robot_state_input_proj = nn.Linear(config.robot_state_feature.shape[0], config.dim_model)
        if config.env_state_feature:
            self.encoder_env_state_input_proj = nn.Linear(config.env_state_feature.shape[0], config.dim_model)
        self.encoder_latent_input_proj = nn.Linear(config.latent_dim, config.dim_model)
        n_1d_tokens = 1 + (1 if config.robot_state_feature else 0) + (1 if config.env_state_feature else 0)
        self.encoder_1d_feature_pos_embed = nn.Embedding(n_1d_tokens, config.dim_model)
        self.encoder_vit_pos_embed = nn.Embedding(self.backbone.num_patches, config.dim_model)
        self.encoder_camera_embed = nn.Embedding(len(config.image_features), config.dim_model)

        self.decoder_pos_embed = nn.Embedding(config.chunk_size, config.dim_model)
        self.action_head = nn.Linear(config.dim_model, config.action_feature.shape[0])
        for p in chain(self.encoder.parameters(), self.decoder.parameters()):
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, tuple[Tensor, Tensor] | tuple[None, None]]:
        cfg = self.config
        batch_size = batch[OBS_IMAGES][0].shape[0]
        if cfg.use_vae and ACTION in batch and self.training:
            cls_embed = einops.repeat(self.vae_encoder_cls_embed.weight, '1 d -> b 1 d', b=batch_size)
            action_embed = self.vae_encoder_action_input_proj(batch[ACTION])
            if cfg.robot_state_feature:
                vae_in = [cls_embed, self.vae_encoder_robot_state_input_proj(batch[OBS_STATE]).unsqueeze(1), action_embed]
            else:
                vae_in = [cls_embed, action_embed]
            vae_in = torch.cat(vae_in, axis=1)
            pos_embed = self.vae_encoder_pos_enc.clone().detach()
            not_pad = torch.full((batch_size, 2 if cfg.robot_state_feature else 1), False, device=vae_in.device)
            key_padding_mask = torch.cat([not_pad, batch['action_is_pad']], axis=1)
            cls_out = self.vae_encoder(vae_in.permute(1, 0, 2), pos_embed=pos_embed.permute(1, 0, 2), key_padding_mask=key_padding_mask)[0]
            params = self.vae_encoder_latent_output_proj(cls_out)
            mu, log_sigma_x2 = params[:, :cfg.latent_dim], params[:, cfg.latent_dim:]
            latent = mu + log_sigma_x2.div(2).exp() * torch.randn_like(mu)
        else:
            mu = log_sigma_x2 = None
            latent = torch.zeros([batch_size, cfg.latent_dim], dtype=torch.float32, device=batch[OBS_IMAGES][0].device)

        tokens = [self.encoder_latent_input_proj(latent)]
        if cfg.robot_state_feature:
            tokens.append(self.encoder_robot_state_input_proj(batch[OBS_STATE]))
        if cfg.env_state_feature:
            tokens.append(self.encoder_env_state_input_proj(batch[OBS_ENV_STATE]))
        tokens = [torch.stack(tokens, dim=0)]                                   # (1d tokens, B, D)
        pos = [self.encoder_1d_feature_pos_embed.weight.unsqueeze(1)]           # (1d tokens, 1, D)
        for cam, img in enumerate(batch[OBS_IMAGES]):
            patches = self.encoder_img_feat_input_proj(self.backbone(img))      # (B, 196, D)
            tokens.append(patches.permute(1, 0, 2).to(tokens[0].dtype))
            pos.append((self.encoder_vit_pos_embed.weight + self.encoder_camera_embed.weight[cam]).unsqueeze(1))
        tokens, pos = torch.cat(tokens, dim=0), torch.cat(pos, dim=0)

        encoder_out = self.encoder(tokens, pos_embed=pos)
        decoder_in = torch.zeros((cfg.chunk_size, batch_size, cfg.dim_model), dtype=pos.dtype, device=pos.device)
        decoder_out = self.decoder(decoder_in, encoder_out, encoder_pos_embed=pos, decoder_pos_embed=self.decoder_pos_embed.weight.unsqueeze(1))
        return self.action_head(decoder_out.transpose(0, 1)), (mu, log_sigma_x2)


class ACTViTPolicy(PreTrainedPolicy):
    """lerobot's ACTPolicy with ACTViT as the network: the same queue, ensembling and loss."""

    config_class = ACTConfig
    name = 'act_vit'

    def __init__(self, config: ACTConfig, vit_model='vit_b_16', **kwargs):
        super().__init__(config)
        config.validate_features()
        if not config.image_features:
            raise ValueError('ACTViT needs at least one camera')
        self.config = config
        self.model = ACTViT(config, vit_model)
        if config.temporal_ensemble_coeff is not None:
            self.temporal_ensembler = ACTTemporalEnsembler(config.temporal_ensemble_coeff, config.chunk_size)
        self.reset()

    def get_optim_params(self) -> dict:
        return self.parameters()

    def reset(self):
        if self.config.temporal_ensemble_coeff is not None:
            self.temporal_ensembler.reset()
        else:
            self._action_queue = deque([], maxlen=self.config.n_action_steps)

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor]) -> Tensor:
        self.eval()
        if self.config.temporal_ensemble_coeff is not None:
            return self.temporal_ensembler.update(self.predict_action_chunk(batch))
        if len(self._action_queue) == 0:
            actions = self.predict_action_chunk(batch)[:, :self.config.n_action_steps]
            self._action_queue.extend(actions.transpose(0, 1))
        return self._action_queue.popleft()

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor]) -> Tensor:
        self.eval()
        batch = dict(batch)
        batch[OBS_IMAGES] = [batch[key] for key in self.config.image_features]
        return self.model(batch)[0]

    def forward(self, batch: dict[str, Tensor]) -> tuple[Tensor, dict]:
        batch = dict(batch)
        batch[OBS_IMAGES] = [batch[key] for key in self.config.image_features]
        actions_hat, (mu_hat, log_sigma_x2_hat) = self.model(batch)
        l1_loss = (F.l1_loss(batch[ACTION], actions_hat, reduction='none') * ~batch['action_is_pad'].unsqueeze(-1)).mean()
        loss_dict = {'l1_loss': l1_loss.item()}
        if self.config.use_vae:
            mean_kld = (-0.5 * (1 + log_sigma_x2_hat - mu_hat.pow(2) - log_sigma_x2_hat.exp())).sum(-1).mean()
            loss_dict['kld_loss'] = mean_kld.item()
            return l1_loss + mean_kld * self.config.kl_weight, loss_dict
        return l1_loss, loss_dict

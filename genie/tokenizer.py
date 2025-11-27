import torch
import torch.nn as nn
from torch import Tensor
from torch.optim import AdamW
from torch.optim import Optimizer
from torch.nn.functional import mse_loss

from typing import Any, Tuple, Dict, Callable, Iterable, List
from itertools import zip_longest

from lightning import LightningModule

from genie.module.loss import GANLoss
from genie.module.loss import PerceptualLoss
from genie.module.quantization import LookupFreeQuantization
from genie.utils import default, exists

from genie.module.attention import SpaceTimeAttention

from pdb import set_trace as st

OptimizerCallable = Callable[[Iterable], Optimizer]

# Representation-tokenizer encoder/decoder blueprints used by tests
REPR_TOK_ENC = (
    ('spacetime_downsample', {
        'in_channels' : 3,
        'kernel_size' : 3,
        'out_channels' : 512,
        'time_factor' : 1,
        'space_factor' : 4,
    }),
    ('space-time_attn', {
        'n_rep' : 8,
        'n_head': 8,
        'd_head': 64,
        'transpose' : True,
    }),
)

REPR_TOK_DEC = (
    ('space-time_attn', {
        'n_rep' : 8,
        'n_head': 8,
        'd_head': 64,
        'transpose' : True,
    }),
    ('depth2spacetime_upsample', {
        'in_channels' : 512,
        'kernel_size' : 3,
        'out_channels' : 3,
        'time_factor' : 1,
        'space_factor' : 4,
    })
)


def _build_from_blueprint(desc: Iterable[Tuple[str, Dict[str, Any]]], initial_in: int | None = None) -> nn.Sequential:
    """Very small blueprint interpreter used by unit tests to build
    a deterministic encoder/decoder pipeline. This keeps the tokenizer
    implementation simple so shapes are easy to follow.
    Supported ops: 'spacetime_downsample', 'space-time_attn', 'depth2spacetime_upsample'
    """
    modules: List[nn.Module] = []
    last_out = initial_in
    for name, cfg in desc:
        if name == 'spacetime_downsample':
            k = cfg.get('kernel_size', 3)
            t = cfg.get('time_factor', 1)
            s = cfg.get('space_factor', 1)
            in_ch = cfg.get('in_channels', last_out)
            out_ch = cfg.get('out_channels')
            # If previous module produced a different number of channels,
            # insert a 1x1 projection to match expected input channels.
            if last_out is not None and in_ch is not None and in_ch != last_out:
                modules.append(nn.Conv3d(last_out, in_ch, kernel_size=1))
            # Conv3d expects (C, T, H, W) ordering when input is (B, C, T, H, W)
            modules.append(
                nn.Conv3d(
                    in_channels=in_ch,
                    out_channels=out_ch,
                    kernel_size=(k, k, k),
                    stride=(t, s, s),
                    padding=((k - 1) // 2, (k - 1) // 2, (k - 1) // 2),
                )
            )
            last_out = out_ch
        elif name == 'space-time_attn':
            # Use SpaceTimeAttention; feed d_inp=last_out to keep LayerNorm dims consistent
            n_head = cfg.get('n_head', cfg.get('n_rep', 8))
            d_head = cfg.get('d_head', 64)
            transpose = cfg.get('transpose', False)
            # If last_out is None the attention will default its input dim
            modules.append(SpaceTimeAttention(n_head=n_head, d_head=d_head, d_inp=last_out, transpose=transpose))
            # SpaceTimeAttention advertises out_channels on instances
            last_out = modules[-1].out_channels
        elif name == 'depth2spacetime_upsample':
            k = cfg.get('kernel_size', 3)
            t = cfg.get('time_factor', 1)
            s = cfg.get('space_factor', 1)
            in_ch = cfg.get('in_channels', last_out)
            out_ch = cfg.get('out_channels')
            # Insert projection if previous output channels don't match expected in_ch
            if last_out is not None and in_ch is not None and in_ch != last_out:
                modules.append(nn.Conv3d(last_out, in_ch, kernel_size=1))
            # To exactly invert a previous stride=(t,s,s) downsample we set
            # output_padding = (t-1, s-1, s-1). With kernel k and padding=(k-1)//2
            # this yields output spatial size = input_size * stride.
            modules.append(
                nn.ConvTranspose3d(
                    in_channels=in_ch,
                    out_channels=out_ch,
                    kernel_size=(k, k, k),
                    stride=(t, s, s),
                    padding=((k - 1) // 2, (k - 1) // 2, (k - 1) // 2),
                    output_padding=(max(0, t - 1), max(0, s - 1), max(0, s - 1)),
                )
            )
            last_out = out_ch
        else:
            raise ValueError(f'Unsupported blueprint op: {name}')

    return nn.Sequential(*modules)


class VideoTokenizer(LightningModule):
    """Cleaner, blueprint-driven VideoTokenizer simplified for unit tests.

    This implementation avoids the project-specific `parse_blueprint`
    machinery and instead directly interprets a small set of ops.
    It's intentionally small so dimension flow is transparent during debugging.
    """

    def __init__(
        self,
        enc_desc: Iterable[Tuple[str, Dict[str, Any]]],
        dec_desc: Iterable[Tuple[str, Dict[str, Any]]],
        disc_kwargs: Dict[str, Any] = {},
        d_codebook: int = 64,
        n_codebook: int = 1,
        lfq_bias: bool = True,
        lfq_frac_sample: float = 1.,
        lfq_commit_weight: float = 0.25,
        lfq_entropy_weight: float = 0.1,
        lfq_diversity_weight: float = 1.,
        optimizer: OptimizerCallable = AdamW,
        perceptual_model: str = 'vgg16',
        perc_feat_layers: Iterable[str] = ('features.6', 'features.13', 'features.18', 'features.25'),
        gan_discriminate: str = 'frames',
        gan_frames_per_batch: int = 4,
        gan_loss_weight: float = 1.,
        perc_loss_weight: float = 1.,
        quant_loss_weight: float = 1.,
    ) -> None:
        super().__init__()
        self.optimizer = optimizer

        # Build encoder directly from the small blueprint language
        self.enc_layers = _build_from_blueprint(enc_desc, initial_in=None)

        # last encoder dim (channel count)
        last_enc_dim = [m.out_channels for m in self.enc_layers.modules() if hasattr(m, 'out_channels')][-1]

        # build decoder, letting the builder know encoder's output channels
        self.dec_layers = _build_from_blueprint(dec_desc, initial_in=last_enc_dim)

        # quant module
        self.quant = LookupFreeQuantization(
            codebook_dim=d_codebook,
            num_codebook=n_codebook,
            input_dim=last_enc_dim,
            use_bias=lfq_bias,
            frac_sample=lfq_frac_sample,
            commit_weight=lfq_commit_weight,
            entropy_weight=lfq_entropy_weight,
            diversity_weight=lfq_diversity_weight,
        )

        # expose hid channels for tests
        self.hid_channels = int(last_enc_dim)

        # losses
        self.perc_crit = PerceptualLoss(model_name=perceptual_model, feat_layers=perc_feat_layers, num_frames=gan_frames_per_batch) if perc_feat_layers else nn.Identity()
        self.gan_crit = GANLoss(discriminate=gan_discriminate, num_frames=gan_frames_per_batch, **disc_kwargs) if gan_loss_weight > 0 else nn.Identity()

        self.gan_loss_weight = gan_loss_weight
        self.perc_loss_weight = perc_loss_weight
        self.quant_loss_weight = quant_loss_weight
        self.save_hyperparameters()
        # st()

    # Provide simple accessors used by `Genie` to obtain the
    # canonical encoder/decoder blueprints by name.
    def get_enc(self, name: str):
        if name == 'repr_tok':
            return REPR_TOK_ENC
        raise ValueError(f'Unknown encoder: {name}')

    def get_dec(self, name: str):
        if name == 'repr_tok':
            return REPR_TOK_DEC
        raise ValueError(f'Unknown decoder: {name}')

    def encode(self, video: Tensor, cond: Tensor | None = None) -> Tensor:
        # enc_layers is an nn.Sequential built from the small blueprint
        return self.enc_layers(video)

    def decode(self, quant: Tensor, cond: Tensor | None = None) -> Tensor:
        # dec_layers is an nn.Sequential built from the small blueprint
        return self.dec_layers(quant)

    @torch.no_grad()
    def tokenize(self, video: Tensor, beta: float = 100., transpose: bool = True) -> Tuple[Tensor, Tensor]:
        self.eval()
        enc = self.encode(video)
        (quant_video, idxs), _ = self.quant(enc, beta=beta, transpose=transpose)
        self.train()
        return quant_video, idxs

    def configure_optimizers(self) -> Optimizer:
        return self.optimizer(self.parameters())
    
    def training_step(self, batch : Tensor, batch_idx : int) -> Tensor:
        loss, aux_losses = self(batch)
        self.log_dict(
            {
                'train_loss': loss,
                'train_rec_loss'  : aux_losses[0],
                'train_gen_loss'  : aux_losses[1],
                'train_dis_loss'  : aux_losses[2],
                'train_perc_loss' : aux_losses[3],
                'train_quant_loss': aux_losses[4],
            },
            logger=True,
            on_step=True,
            sync_dist=True
        )
        return loss

    def validation_step(self, batch : Tensor, batch_idx : int) -> Tensor:
        loss, aux_losses = self(batch)
        self.log_dict(
            {
                'val_loss': loss,
                'val_rec_loss'  : aux_losses[0],
                'val_gen_loss'  : aux_losses[1],
                'val_dis_loss'  : aux_losses[2],
                'val_perc_loss' : aux_losses[3],
                'val_quant_loss': aux_losses[4],
            },
            on_step=True,
            logger=True,
            sync_dist=True
        )
        return loss

    def on_validation_end(self) -> None:
        pass

    def configure_optimizers(self) -> Optimizer:
        optim = self.optimizer(
            self.parameters(),
        )
        return optim
    
    def forward(
        self,
        video : Tensor,
        beta : float = 100.,
        transpose : bool = True,
    ) -> Tuple[Tensor, Tuple[Tensor, ...]]:
        enc_video = self.encode(video)  # [1, 512 ,64, 32, 32] = [b, c, t, h, w]
        (quant_video, idxs), quant_loss = self.quant(enc_video, beta=beta, transpose=transpose)  # [1, 512 ,64, 32, 32] // idxs = [64, 32, 32]
        rec_video = self.decode(quant_video)  # [1, 3, 16, 64, 64]
        
        # * Compute the tokenizer loss
        # Reconstruction loss
        rec_loss = mse_loss(rec_video, video)
        
        # GAN loss (if available)
        gen_loss = self.gan_crit(rec_video, video, train_gen=True)
        dis_loss = self.gan_crit(rec_video, video, train_gen=False)
        
        # Perceptual loss (if available)
        perc_loss = self.perc_crit(rec_video, video)
        
        # Compute the total loss by combining the individual
        # losses, weighted by the corresponding loss weights
        loss = rec_loss\
            + gen_loss   * self.gan_loss_weight\
            + dis_loss   * self.gan_loss_weight\
            + perc_loss  * self.perc_loss_weight\
            + (quant_loss * self.quant_loss_weight) if exists(quant_loss) else 0\
        
        return loss, (
            rec_loss,
            gen_loss if self.gan_loss_weight > 0 else 0,
            dis_loss if self.gan_loss_weight > 0 else 0,
            perc_loss if self.perc_loss_weight > 0 else 0,
            quant_loss if exists(quant_loss) and self.quant_loss_weight > 0 else 0,
        )
    
    # * Lightning core functions
    
    def training_step(self, batch : Tensor, batch_idx : int) -> Tensor:
        # Compute the training loss
        loss, aux_losses = self(batch)
        
        # Log the training loss
        self.log_dict(
            {
                'train_loss': loss,
                'train_rec_loss'  : aux_losses[0],
                'train_gen_loss'  : aux_losses[1],
                'train_dis_loss'  : aux_losses[2],
                'train_perc_loss' : aux_losses[3],
                'train_quant_loss': aux_losses[4],
            },
            logger=True,
            on_step=True,
            sync_dist=True
        )
        
        return loss
    
    def validation_step(self, batch : Tensor, batch_idx : int) -> Tensor:
        # Compute the validation loss
        loss, aux_losses = self(batch)
        
        # Log the training loss
        self.log_dict(
            {
                'val_loss': loss,
                'val_rec_loss'  : aux_losses[0],
                'val_gen_loss'  : aux_losses[1],
                'val_dis_loss'  : aux_losses[2],
                'val_perc_loss' : aux_losses[3],
                'val_quant_loss': aux_losses[4],
            },
            on_step=True,
            logger=True,
            sync_dist=True
        )
        
        return loss
    
    def on_validation_end(self) -> None:
        # Maybe put here example of video reconstructions?
        pass
    
    def configure_optimizers(self) -> Optimizer:
        optim = self.optimizer(
            self.parameters(),
        )
        
        return optim
import torch.nn as nn
from modeling.backbones.vit_pytorch import vit_base_patch16_224, vit_small_patch16_224, \
    deit_small_patch16_224
from modeling.backbones.t2t import t2t_vit_t_14, t2t_vit_t_24
from fvcore.nn import flop_count
from modeling.backbones.basic_cnn_params.flops import give_supported_ops
import copy
from modeling.meta_arch import build_transformer, weights_init_classifier, weights_init_kaiming
from modeling.meta_arch_text import build_transformer as build_transformer_text
import torch
from modeling.clip import clip
from modeling.safe import SemanticAssistedFeatureEncoder
from modeling.prototype_head import ContrastivePrototypeHead
from modeling.lmdr import LanguageModulatedDynamicRouting, QuickGELU
from modeling.fgpa import FusedGeometricPrototypeAlignment


class LAMP(nn.Module):
    def __init__(self, num_classes, cfg, camera_num, view_num, factory):
        super(LAMP, self).__init__()
        if 'vit_base_patch16_224' in cfg.MODEL.TRANSFORMER_TYPE:
            self.feat_dim = 768
        elif 'ViT-B-16' in cfg.MODEL.TRANSFORMER_TYPE:
            self.feat_dim = 512
        self.num_classes = num_classes
        self.cfg = cfg
        self.isText = cfg.MODEL.isText
        if self.isText:
            self.BACKBONE = build_transformer_text(num_classes, cfg, camera_num, view_num, factory, feat_dim=self.feat_dim)
        else:
            self.BACKBONE = build_transformer(num_classes, cfg, camera_num, view_num, factory, feat_dim=self.feat_dim)
        self.num_instance = cfg.DATALOADER.NUM_INSTANCE
        self.camera = camera_num
        self.view = view_num
        num_modalities = 3
        if self.isText:
            self.vlv_rgb = SemanticAssistedFeatureEncoder(feat_dim=self.feat_dim, text_dim=self.feat_dim)
            self.vlv_nir = SemanticAssistedFeatureEncoder(feat_dim=self.feat_dim, text_dim=self.feat_dim)
            self.vlv_tir = SemanticAssistedFeatureEncoder(feat_dim=self.feat_dim, text_dim=self.feat_dim)
        self.direct = cfg.MODEL.DIRECT
        self.neck = cfg.MODEL.NECK
        self.neck_feat = cfg.TEST.NECK_FEAT
        self.ID_LOSS_TYPE = cfg.MODEL.ID_LOSS_TYPE
        self.image_size = cfg.INPUT.SIZE_TRAIN
        self.miss_type = cfg.TEST.MISS
        self.use_lmdr = cfg.MODEL.USE_LMDR
        self.GLOBAL_LOCAL = cfg.MODEL.GLOBAL_LOCAL
        if self.GLOBAL_LOCAL:
            self.pool = nn.AdaptiveAvgPool1d(1)
            self.rgb_reduce = nn.Sequential(nn.LayerNorm(2 * self.feat_dim),
                                            nn.Linear(2 * self.feat_dim, self.feat_dim),QuickGELU())
            self.nir_reduce = nn.Sequential(nn.LayerNorm(2 * self.feat_dim),
                                            nn.Linear(2 * self.feat_dim, self.feat_dim), QuickGELU())
            self.tir_reduce = nn.Sequential(nn.LayerNorm(2 * self.feat_dim),
                                            nn.Linear(2 * self.feat_dim, self.feat_dim), QuickGELU())
        if self.use_lmdr:
            self.generalFusion = LanguageModulatedDynamicRouting(feat_dim=self.feat_dim)
            # Retain these two attribute names so existing LAMP checkpoints keep
            # the same state_dict keys; the active representation is LMDR fusion.
            self.classifier_moe = nn.Linear(num_modalities * self.feat_dim, self.num_classes, bias=False)
            self.classifier_moe.apply(weights_init_classifier)
            self.bottleneck_moe = nn.BatchNorm1d(num_modalities * self.feat_dim)
            self.bottleneck_moe.bias.requires_grad_(False)
            self.bottleneck_moe.apply(weights_init_kaiming)
        if self.direct:
            self.classifier = nn.Linear(3 * self.feat_dim, self.num_classes, bias=False)
            self.classifier.apply(weights_init_classifier)
            self.bottleneck = nn.BatchNorm1d(3 * self.feat_dim)
            self.bottleneck.bias.requires_grad_(False)
            self.bottleneck.apply(weights_init_kaiming)
        else:
            self.classifier_r = nn.Linear(self.feat_dim, self.num_classes, bias=False)
            self.classifier_r.apply(weights_init_classifier)
            self.bottleneck_r = nn.BatchNorm1d(self.feat_dim)
            self.bottleneck_r.bias.requires_grad_(False)
            self.bottleneck_r.apply(weights_init_kaiming)
            self.classifier_n = nn.Linear(self.feat_dim, self.num_classes, bias=False)
            self.classifier_n.apply(weights_init_classifier)
            self.bottleneck_n = nn.BatchNorm1d(self.feat_dim)
            self.bottleneck_n.bias.requires_grad_(False)
            self.bottleneck_n.apply(weights_init_kaiming)
            self.classifier_t = nn.Linear(self.feat_dim, self.num_classes, bias=False)
            self.classifier_t.apply(weights_init_classifier)
            self.bottleneck_t = nn.BatchNorm1d(self.feat_dim)
            self.bottleneck_t.bias.requires_grad_(False)
        self.use_prototype = cfg.MODEL.USE_PROTOTYPE
        self.prototype_weight = cfg.MODEL.PROTOTYPE_WEIGHT
        self.fgpa_loss_weight = cfg.MODEL.FGPA_LOSS_WEIGHT
        if self.use_prototype:
            fused_feat_dim = 3 * self.feat_dim
            self.prototype_head3 = ContrastivePrototypeHead(num_classes, 3 * self.feat_dim)
            self.prototype_head_fgw = FusedGeometricPrototypeAlignment(
                num_classes,
                self.feat_dim,
                sinkhorn_eps=cfg.MODEL.FGPA_SINKHORN_EPS,
                fgw_maxiter=cfg.MODEL.FGPA_MAX_ITER,
                fgw_tol=cfg.MODEL.FGPA_TOL,
                fgw_damping=cfg.MODEL.FGPA_DAMPING,
            )
            print(
                "Prototype learning enabled: classes={}, dim={}, "
                "prototype_weight={}, fgpa_weight={}, fgpa_sinkhorn_eps={}, "
                "fgpa_max_iter={}".format(
                    num_classes,
                    fused_feat_dim,
                    self.prototype_weight,
                    self.fgpa_loss_weight,
                    cfg.MODEL.FGPA_SINKHORN_EPS,
                    cfg.MODEL.FGPA_MAX_ITER,
                )
            )
        else:
            self.prototype_head3 = None
            self.prototype_head_fgw = None

    def load_param(self, trained_path):
        state_dict = torch.load(trained_path, map_location="cpu")
        print("Successfully loaded checkpoint")
        incompatibleKeys = self.load_state_dict(state_dict, strict=False)
        print(incompatibleKeys)

    def flops(self, shape=(3, 256, 128)):
        if self.image_size[0] != shape[1] or self.image_size[1] != shape[2]:
            shape = (3, self.image_size[0], self.image_size[1])
            # For vehicle reid, the input shape is (3, 128, 256)
        supported_ops = give_supported_ops()
        model = copy.deepcopy(self)
        model.cuda().eval()
        input_r = torch.ones((1, *shape), device=next(model.parameters()).device, dtype=torch.float32)
        input_n = torch.ones((1, *shape), device=next(model.parameters()).device, dtype=torch.float32)
        input_t = torch.ones((1, *shape), device=next(model.parameters()).device, dtype=torch.float32)
        cam_label = torch.tensor(0, device=next(model.parameters()).device, dtype=torch.int64)
        input = {"RGB": input_r, "NI": input_n, "TI": input_t, "cam_label": cam_label,
                 'text': {'rgb_text': clip.tokenize('just a test').cuda(),
                          'ni_text': clip.tokenize('just a test').cuda(),
                          'ti_text': clip.tokenize('just a test').cuda()}}
        Gflops, unsupported = flop_count(model=model, inputs=(input,), supported_ops=supported_ops)
        print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
        print(
            "The out_proj here is called by the nn.MultiheadAttention, which has been calculated in th .forward(), so just ignore it.")
        print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
        print("For the bottleneck or classifier, it is not calculated during inference, so just ignore it.")
        print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
        print(
            "For the Mamba Series, the code implementations are all used with the inner weight instead of directly calling the model, the FLOPs has been calculated with our inner function 'MambaInnerFn_jit', so just ignore it.")
        print("~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~")
        del model, input
        return sum(Gflops.values()) * 1e9

    def forward(self, x, text=None, label=None, cam_label=None, view_label=None,
                return_pattern=3, epoch=None):
        cam_label = x.get('cam_label', cam_label)
        text = x.get('text', text)

        RGB = x['RGB']
        NI = x['NI']
        TI = x['TI']

        if self.isText:
            if text is None:
                raise ValueError("Text inputs are required when MODEL.isText is enabled")
            RGB_Text = text['rgb_text']
            NI_Text = text['ni_text']
            TI_Text = text['ti_text']

        if not self.training:
            if self.miss_type == 'r':
                RGB = torch.zeros_like(RGB)
            elif self.miss_type == 'n':
                NI = torch.zeros_like(NI)
            elif self.miss_type == 't':
                TI = torch.zeros_like(TI)
            elif self.miss_type == 'rn':
                RGB = torch.zeros_like(RGB)
                NI = torch.zeros_like(NI)
            elif self.miss_type == 'rt':
                RGB = torch.zeros_like(RGB)
                TI = torch.zeros_like(TI)
            elif self.miss_type == 'nt':
                NI = torch.zeros_like(NI)
                TI = torch.zeros_like(TI)

        if self.isText:
            RGB_cash, RGB_global, RGB_t_feas, RGB_t_global = self.BACKBONE(
                RGB, text=RGB_Text, cam_label=cam_label, view_label=view_label
            )
            NI_cash, NI_global, NI_t_feas, NI_t_global = self.BACKBONE(
                NI, text=NI_Text, cam_label=cam_label, view_label=view_label
            )
            TI_cash, TI_global, TI_t_feas, TI_t_global = self.BACKBONE(
                TI, text=TI_Text, cam_label=cam_label, view_label=view_label
            )
            RGB_cash = self.vlv_rgb(RGB_cash, RGB_t_feas)
            NI_cash = self.vlv_nir(NI_cash, NI_t_feas)
            TI_cash = self.vlv_tir(TI_cash, TI_t_feas)
        else:
            RGB_cash, RGB_global = self.BACKBONE(
                RGB, cam_label=cam_label, view_label=view_label
            )
            NI_cash, NI_global = self.BACKBONE(
                NI, cam_label=cam_label, view_label=view_label
            )
            TI_cash, TI_global = self.BACKBONE(
                TI, cam_label=cam_label, view_label=view_label
            )

        # Preserve the CLIP-space image globals for text-visual FGPA before
        # modality-specific global-local reducers change their coordinates.
        RGB_clip_global = RGB_global
        NI_clip_global = NI_global
        TI_clip_global = TI_global

        if self.GLOBAL_LOCAL:
            RGB_local = self.pool(RGB_cash.permute(0, 2, 1)).squeeze(-1)
            NI_local = self.pool(NI_cash.permute(0, 2, 1)).squeeze(-1)
            TI_local = self.pool(TI_cash.permute(0, 2, 1)).squeeze(-1)
            RGB_global = self.rgb_reduce(torch.cat([RGB_global, RGB_local], dim=-1))
            NI_global = self.nir_reduce(torch.cat([NI_global, NI_local], dim=-1))
            TI_global = self.tir_reduce(torch.cat([TI_global, TI_local], dim=-1))

        ori = torch.cat([RGB_global, NI_global, TI_global], dim=-1)

        if self.use_lmdr:
            if not self.isText:
                raise RuntimeError("The LAMP fusion branch requires text features")

            fusion_output = self.generalFusion(
                RGB_cash, NI_cash, TI_cash,
                RGB_global, NI_global, TI_global,
                RGB_t_global, NI_t_global, TI_t_global,
            )

            if self.training:
                fusion_feat, fusion_loss = fusion_output
                prototype_enabled = (
                    self.use_prototype
                    and label is not None
                    and epoch is not None
                    and epoch > 0
                )
                if prototype_enabled:
                    text_batch = torch.arange(
                        RGB_t_feas.size(0), device=RGB_t_feas.device
                    )
                    RGB_t_eot = RGB_t_feas[
                        text_batch, RGB_Text.argmax(dim=-1)
                    ]
                    NI_t_eot = NI_t_feas[
                        text_batch, NI_Text.argmax(dim=-1)
                    ]
                    TI_t_eot = TI_t_feas[
                        text_batch, TI_Text.argmax(dim=-1)
                    ]
                    loss_fgpa = self.prototype_head_fgw(
                        RGB_global, NI_global, TI_global,
                        RGB_t_eot, NI_t_eot, TI_t_eot,
                        label,
                        RGB_clip_global, NI_clip_global, TI_clip_global,
                    )
                    fusion_loss = fusion_loss + self.fgpa_loss_weight * loss_fgpa

                if prototype_enabled:
                    loss_proto, _ = self.prototype_head3(
                        fusion_feat, label, use_queue=True
                    )
                    fusion_loss = fusion_loss + self.prototype_weight * loss_proto

                fusion_score = self.classifier_moe(self.bottleneck_moe(fusion_feat))
            else:
                fusion_feat = fusion_output

        if self.training:
            if self.direct:
                ori_score = self.classifier(self.bottleneck(ori))
                if self.use_lmdr:
                    return fusion_score, fusion_feat, ori_score, ori, fusion_loss
                return ori_score, ori

            RGB_ori_score = self.classifier_r(self.bottleneck_r(RGB_global))
            NI_ori_score = self.classifier_n(self.bottleneck_n(NI_global))
            TI_ori_score = self.classifier_t(self.bottleneck_t(TI_global))
            if self.use_lmdr:
                return (
                    fusion_score, fusion_feat,
                    RGB_ori_score, RGB_global,
                    NI_ori_score, NI_global,
                    TI_ori_score, TI_global,
                    fusion_loss,
                )
            return (
                RGB_ori_score, RGB_global,
                NI_ori_score, NI_global,
                TI_ori_score, TI_global,
            )

        if not self.use_lmdr:
            return ori
        if return_pattern == 1:
            return ori
        if return_pattern == 2:
            return fusion_feat
        if return_pattern == 3:
            return torch.cat([ori, fusion_feat], dim=-1)
        raise ValueError("return_pattern must be 1, 2, or 3")

__factory_T_type = {
    'vit_base_patch16_224': vit_base_patch16_224,
    'deit_base_patch16_224': vit_base_patch16_224,
    'vit_small_patch16_224': vit_small_patch16_224,
    'deit_small_patch16_224': deit_small_patch16_224,
    't2t_vit_t_14': t2t_vit_t_14,
    't2t_vit_t_24': t2t_vit_t_24,
}


def make_model(cfg, num_class, camera_num, view_num=0):
    model = LAMP(num_class, cfg, camera_num, view_num, __factory_T_type)
    print('===========Building LAMP===========')
    return model

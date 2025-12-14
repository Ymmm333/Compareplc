import torch
import torch.nn as nn
from torch.nn import init
import torch.nn.functional as F
from torch.optim import lr_scheduler
import torchvision.models as models
from torchvision.utils import save_image
import time
import os
import functools
from einops import rearrange

import models
from models.help_funcs import Transformer, TransformerDecoder, TwoLayerConv2d
from models.style_hallucination import StyleHallucination
from models.style_hallucination_pic import StyleHallucination_PIC
from models import instance_whitening
import numpy as np
import random


###############################################################################
# Helper Functions
###############################################################################

def get_scheduler(optimizer, args):
    """Return a learning rate scheduler

    Parameters:
        optimizer          -- the optimizer of the network
        args (option class) -- stores all the experiment flags; needs to be a subclass of BaseOptions．　
                              opt.lr_policy is the name of learning rate policy: linear | step | plateau | cosine

    For 'linear', we keep the same learning rate for the first <opt.niter> epochs
    and linearly decay the rate to zero over the next <opt.niter_decay> epochs.
    For other schedulers (step, plateau, and cosine), we use the default PyTorch schedulers.
    See https://pytorch.org/docs/stable/optim.html for more details.
    """
    if args.lr_policy == 'linear':
        def lambda_rule(epoch):
            lr_l = 1.0 - epoch / float(args.max_epochs + 1)
            return lr_l
        scheduler = lr_scheduler.LambdaLR(optimizer, lr_lambda=lambda_rule)
    elif args.lr_policy == 'step':
        step_size = args.max_epochs//3
        # args.lr_decay_iters
        scheduler = lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=0.1)
    else:
        return NotImplementedError('learning rate policy [%s] is not implemented', args.lr_policy)
    return scheduler


class Identity(nn.Module):
    def forward(self, x):
        return x


def get_norm_layer(norm_type='instance'):
    """Return a normalization layer

    Parameters:
        norm_type (str) -- the name of the normalization layer: batch | instance | none

    For BatchNorm, we use learnable affine parameters and track running statistics (mean/stddev).
    For InstanceNorm, we do not use learnable affine parameters. We do not track running statistics.
    """
    if norm_type == 'batch':
        norm_layer = functools.partial(nn.BatchNorm2d, affine=True, track_running_stats=True)
    elif norm_type == 'instance':
        norm_layer = functools.partial(nn.InstanceNorm2d, affine=False, track_running_stats=False)
    elif norm_type == 'none':
        norm_layer = lambda x: Identity()
    else:
        raise NotImplementedError('normalization layer [%s] is not found' % norm_type)
    return norm_layer


def init_weights(net, init_type='normal', init_gain=0.02):
    """Initialize network weights.

    Parameters:
        net (network)   -- network to be initialized
        init_type (str) -- the name of an initialization method: normal | xavier | kaiming | orthogonal
        init_gain (float)    -- scaling factor for normal, xavier and orthogonal.

    We use 'normal' in the original pix2pix and CycleGAN paper. But xavier and kaiming might
    work better for some applications. Feel free to try yourself.
    """
    def init_func(m):  # define the initialization function
        classname = m.__class__.__name__
        if hasattr(m, 'weight') and (classname.find('Conv') != -1 or classname.find('Linear') != -1):
            if init_type == 'normal':
                init.normal_(m.weight.data, 0.0, init_gain)
            elif init_type == 'xavier':
                init.xavier_normal_(m.weight.data, gain=init_gain)
            elif init_type == 'kaiming':
                init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
            elif init_type == 'orthogonal':
                init.orthogonal_(m.weight.data, gain=init_gain)
            else:
                raise NotImplementedError('initialization method [%s] is not implemented' % init_type)
            if hasattr(m, 'bias') and m.bias is not None:
                init.constant_(m.bias.data, 0.0)
        elif classname.find('BatchNorm2d') != -1:  # BatchNorm Layer's weight is not a matrix; only normal distribution applies.
            init.normal_(m.weight.data, 1.0, init_gain)
            init.constant_(m.bias.data, 0.0)

    print('initialize network with %s' % init_type)
    net.apply(init_func)  # apply the initialization function <init_func>


def init_net(net, init_type='normal', init_gain=0.02, gpu_ids=[]):
    """Initialize a network: 1. register CPU/GPU device (with multi-GPU support); 2. initialize the network weights
    Parameters:
        net (network)      -- the network to be initialized
        init_type (str)    -- the name of an initialization method: normal | xavier | kaiming | orthogonal
        gain (float)       -- scaling factor for normal, xavier and orthogonal.
        gpu_ids (int list) -- which GPUs the network runs on: e.g., 0,1,2

    Return an initialized network.
    """
    if len(gpu_ids) > 0:
        assert(torch.cuda.is_available())
        net.to(gpu_ids[0])
        if len(gpu_ids) > 1:
            net = torch.nn.DataParallel(net, gpu_ids)  # multi-GPUs
    init_weights(net, init_type, init_gain=init_gain)
    return net


def define_G(args, init_type='normal', init_gain=0.02, gpu_ids=[], return_style_features=False):
    if args.net_G == 'base_resnet18':
        net = ResNet(input_nc=3, output_nc=2, output_sigmoid=False, args=args,return_style_features=return_style_features)

    elif args.net_G == 'base_transformer_pos_s4':
        net = BASE_Transformer(input_nc=3, output_nc=2, token_len=4, resnet_stages_num=4,
                             with_pos='learned', args=args,return_style_features=return_style_features)

    elif args.net_G == 'base_transformer_pos_s4_dd8':
        net = BASE_Transformer(input_nc=3, output_nc=2, token_len=4, resnet_stages_num=4,
                             with_pos='learned', enc_depth=1, dec_depth=8, args=args,return_style_features=return_style_features)

    elif args.net_G == 'base_transformer_pos_s4_dd8_dedim8':
        net = BASE_Transformer(input_nc=3, output_nc=2, token_len=4, resnet_stages_num=4,
                             with_pos='learned', enc_depth=1, dec_depth=8, decoder_dim_head=8, args=args,return_style_features=return_style_features)

    else:
        raise NotImplementedError('Generator model name [%s] is not recognized' % args.net_G)
    return init_net(net, init_type, init_gain, gpu_ids)


###############################################################################
# main Functions
###############################################################################


class ResNet(torch.nn.Module):
    def __init__(self, input_nc, output_nc,
                 resnet_stages_num=5, backbone='resnet18',
                 output_sigmoid=False, if_upsample_2x=True, return_style_features=None,args=None):
        """
        In the constructor we instantiate two nn.Linear modules and assign them as
        member variables.
        """
        super(ResNet, self).__init__()
        expand = 1
        if backbone == 'resnet18':
            self.resnet = models.resnet18(pretrained=True,
                                          replace_stride_with_dilation=[False,True,True])
        elif backbone == 'resnet34':
            self.resnet = models.resnet34(pretrained=True,
                                          replace_stride_with_dilation=[False,True,True])
        elif backbone == 'resnet50':
            self.resnet = models.resnet50(pretrained=True,
                                          replace_stride_with_dilation=[False,True,True])
            expand = 4
        #elif backbone == 'resnet50':
        #    self.resnet = models.resnet50_ibn_b(pretrained=True)
        #    expand = 4
        else:
            raise NotImplementedError
        self.relu = nn.ReLU()
        self.upsamplex2 = nn.Upsample(scale_factor=2)
        self.upsamplex4 = nn.Upsample(scale_factor=4, mode='bilinear')

        self.classifier = TwoLayerConv2d(in_channels=32, out_channels=output_nc)

        self.resnet_stages_num = resnet_stages_num

        self.if_upsample_2x = if_upsample_2x
        self.return_style_features=return_style_features
        if self.resnet_stages_num == 5:
            layers = 512 * expand
        elif self.resnet_stages_num == 4:
            layers = 256 * expand
        elif self.resnet_stages_num == 3:
            layers = 128 * expand
        else:
            raise NotImplementedError
        self.conv_pred = nn.Conv2d(layers, 32, kernel_size=3, padding=1)

        self.output_sigmoid = output_sigmoid
        self.sigmoid = nn.Sigmoid()
        self.SHM = StyleHallucination(args)
        #self.SHM_PIC = StyleHallucination_PIC(args)
        self.ENN = TwoLayerConv2d(in_channels=32, out_channels=output_nc)
        self.criterion_CA = nn.MSELoss()
        # self.criterion_CWCL = Class_PixelNCELoss(self.args)
        # self.criterion_SDCL = Disentangle_Contrast(self.args)

    def CAL(self, x1 ,x2):
        DCL1 = torch.FloatTensor([0]).cuda()
        DCL2 = torch.FloatTensor([0]).cuda()
        feat1 = x1['features']
        feat2 = x2['features']
        k1 = x1['k']
        q1 = x1['q']
        k2 = x2['k']
        q2 = x2['q']
        for N, f_maps in enumerate(zip(k1, k2)):
            k1_maps, k2_maps = f_maps
            # detach original images
            k1_maps = k1_maps.detach()
            crosscov_loss12 = instance_whitening.cross_whitening_loss(k1_maps, k2_maps)
            DCL1 = torch.abs(1-crosscov_loss12) + DCL1
        DCCL1 = DCL1/len(k1)
        for N, f_maps in enumerate(zip(q1, q2)):
            q1_maps, q2_maps = f_maps
            # detach original images
            q1_maps = q1_maps.detach()
            crosscov_loss21 = instance_whitening.cross_whitening_loss(q1_maps, q2_maps)
            DCL2 = torch.abs(1-crosscov_loss21) + DCL2
        DCCL2 = DCL2/len(k2)
        loss_CA1 = 0
        loss_CA2 = 0

        for i in range(len(x1['return_loss'])):
            loss_CA1 = loss_CA1 + x1['return_loss'][i]
        for i in range(len(x2['return_loss'])):
            loss_CA2 = loss_CA1 + x2['return_loss'][i]
        return loss_CA1, loss_CA2, DCCL1, DCCL2

    def edl_loss(self, func, alpha, y):
            S = torch.sum(alpha, dim=1, keepdim=True)
            loss = torch.sum(y * (func(S) - func(alpha)), dim=1, keepdim=True)
            return loss

    def EDL(self, main_x, y):
        main_x_alpah = self.exp_evidence(main_x) + 1
        y = torch.cat((y, y), dim=0)
        edl = self.edl_loss(torch.log, main_x_alpah, y).mean()
        return edl

    def exp_evidence(self, y):
        return torch.exp(torch.clamp(y, -10, 10))

    def compute_uncertainty(self, x, change_threshold=0.5):
        """
        计算变化区域的平均不确定性
        x: classifier输出的特征图 [batch, 2, H, W]
        change_threshold: 变化概率阈值（默认0.5）
        返回: 变化区域的平均不确定性（标量）
        """
        # 1. 计算原始不确定性图（整个图像）
        evidence = F.relu(x)
        alpha = evidence + 1
        S = torch.sum(alpha, dim=1, keepdim=True)  # [batch, 1, H, W]
        uncertainty_map = 2 / S  # [batch, 1, H, W]

        var_term = alpha * (S - alpha) / (S ** 2 * (S + 1))
        aleatoric_unc = torch.sum(var_term, dim=1, keepdim=True)

        # 2. 获取变化预测掩码
        change_prob = alpha[:, 0:1] / S  # 变化类概率 [batch, 1, H, W]
        change_mask = (change_prob > change_threshold).float()  # 二值变化掩码

        # 3. 提取变化区域的不确定性
        change_uncertainties = uncertainty_map * change_mask  # 变化区域的不确定性
        change_uncertainties_al = aleatoric_unc * change_mask  # 变化区域的不确定性

        # 4. 计算平均不确定性（只考虑变化区域）
        if torch.sum(change_mask) > 0:
            mean_uncertainty = torch.sum(change_uncertainties) / torch.sum(change_mask)
            mean_aleatoric_unc = torch.sum(change_uncertainties_al) / torch.sum(change_mask)
        else:
            mean_uncertainty = torch.tensor(0.0)  # 如果没有变化区域，返回0
            mean_aleatoric_unc = torch.tensor(0.0)

        return mean_uncertainty.item(), mean_aleatoric_unc.item(), change_uncertainties, change_uncertainties_al

    def forward(self, x1, x2, y, return_style_features, device_id):
        # forward backbone resnet
        # print(return_style_features)
        x1o = x1
        x2o = x2
        x1 = self.forward_single(x1, return_style_features=return_style_features)
        x2 = self.forward_single(x2, return_style_features=return_style_features)
        if return_style_features:
            # print(x1.shape)
            return x1
        if self.training:
            # ori
            loss_CA1, loss_CA2, DCCL1, DCCL2 = self.CAL(x1, x2)
            # main_x, main_x1, main_x2 = self.trans_feat(x1, x2)

            main_x1, main_x2 = x1['main_out'], x1['main_out']
            main_x = torch.abs(main_x1 - main_x2)
            if not self.if_upsample_2x:
                main_x = self.upsamplex2(main_x)
                main_x1 = self.upsamplex2(main_x1)
                main_x2 = self.upsamplex2(main_x2)
            main_x = self.upsamplex4(main_x)
            main_x1 = self.upsamplex4(main_x1)
            main_x2 = self.upsamplex4(main_x2)

            # EDL
            e_main_x1 = self.ENN(main_x1)
            e_main_x2 = self.ENN(main_x2)
            e_main_x = torch.abs(e_main_x1 - e_main_x2)
            edl = self.EDL(e_main_x, y)
            # forward small cnn
            main_x = self.classifier(main_x)
            # softmax
            if self.output_sigmoid:
                main_x = self.sigmoid(main_x)
            loss = edl + loss_CA1 + loss_CA2 + DCCL1 + DCCL2
            # loss = loss_CA1 + loss_CA2 + DCCL1 + DCCL2

            # exchange
            x1c, x2c = swap_image_patches(x1o, x2o, patch_size=16, num_patches=100)
            x1c = x1c.to(device_id)
            x2c = x2c.to(device_id)
            x1c = self.forward_single(x1c, return_style_features=return_style_features)
            x2c = self.forward_single(x2c, return_style_features=return_style_features)
            loss_CA1c, loss_CA2c, DCCL1c, DCCL2c = self.CAL(x1c, x2c)
            # main_xc, main_x1c, main_x2c = self.trans_feat(x1c, x2c)
            main_x1c, main_x2c = x1c['main_out'], x2c['main_out']
            main_xc = torch.abs(main_x1c - main_x2c)
            if not self.if_upsample_2x:
                main_xc = self.upsamplex2(main_xc)
                main_x1c = self.upsamplex2(main_x1c)
                main_x2c = self.upsamplex2(main_x2c)
            main_xc = self.upsamplex4(main_xc)
            main_x1c = self.upsamplex4(main_x1c)
            main_x2c = self.upsamplex4(main_x2c)

            # EDL
            e_main_x1c = self.ENN(main_x1c)
            e_main_x2c = self.ENN(main_x2c)
            e_main_xc = torch.abs(e_main_x1c - e_main_x2c)
            edlc = self.EDL(e_main_xc, y)
            # forward small cnn
            main_xc = self.classifier(main_xc)
            # softmax
            if self.output_sigmoid:
                main_xc = self.sigmoid(main_xc)
            lossc = edlc + loss_CA1c + loss_CA2c + DCCL1c + DCCL2c
            # lossc = loss_CA1c + loss_CA2c + DCCL1c + DCCL2c
            totalloss = loss + 0.2 * lossc
            return {'main_x': main_x, 'main_xc': main_xc, 'loss': totalloss}

        else:
            # feature differencing
            x = torch.abs(x1 - x2)
            if not self.if_upsample_2x:
                x = self.upsamplex2(x)
            x = self.upsamplex4(x)
            # forward small cnn
            x = self.classifier(x)
            evidence = F.relu(x)
            alpha = evidence + 1
            change_prob = alpha[:, 0:1] / torch.sum(alpha, dim=1, keepdim=True)
            uncertainty, al, es_map, al_map = self.compute_uncertainty(x)
            if self.output_sigmoid:
                x = self.sigmoid(x)
            return x, uncertainty, al, es_map, al_map

    def forward_single(self, x, style_hallucination = True, return_style_features=None):
        k_arr = []
        q_arr = []
        x_size = x.size()
        x = self.resnet.conv1(x)
        x = self.resnet.bn1(x)
        x = self.resnet.relu(x)
        x = self.resnet.maxpool(x)

        if return_style_features:
            return x
        f_style = {}
        if style_hallucination and self.training:
            x_ori, x_style = self.SHM(x)
            k_arr.append(x_ori)
            q_arr.append(x_style)
            x = torch.cat((x_ori, x_style),dim=0)
        
        f_style['layer0'] = x 
        
        x_4 = self.resnet.layer1(x) # 1/4, in=64, out=64
        # if style_hallucination and self.training:
        #     x_4_ori = x_4[:8]
        #     x_4_style = x_4[8:]
        #     k_arr.append(x_4_ori)
        #     q_arr.append(x_4_style)
        
        low_level = x_4
        f_style['layer1'] = low_level

        x_8 = self.resnet.layer2(x_4) # 1/8, in=64, out=128
        # if style_hallucination and self.training:
        #     x_8_ori = x_8[:8]
        #     x_8_style = x_8[8:]
        #     k_arr.append(x_8_ori)
        #     q_arr.append(x_8_style)
        
        f_style['layer2'] = x_8

        if self.resnet_stages_num > 3:
            x_8 = self.resnet.layer3(x_8) # 1/8, in=128, out=256
            # if style_hallucination and self.training:
            #     x_8_ori = x_8[:8]
            #     x_8_style = x_8[8:]
            #     k_arr.append(x_8_ori)
            #     q_arr.append(x_8_style)
            aux_out = x_8
            f_style['layer3'] = aux_out

        if self.resnet_stages_num == 5:
            x_8 = self.resnet.layer4(x_8) # 1/32, in=256, out=512
            # if style_hallucination and self.training:
            #     x_8_ori = x_8[:8]
            #     x_8_style = x_8[8:]
            #     k_arr.append(x_8_ori)
            #     q_arr.append(x_8_style)
            f_style['layer4'] = x
        elif self.resnet_stages_num > 5:
            raise NotImplementedError

        if self.if_upsample_2x:
            x = self.upsamplex2(x_8)
        else:
            x = x_8
        # output layers
        x = self.conv_pred(x)
        #main_out = Upsample(x, x_size[2:])
        main_out = x
        if self.training:
            CML = torch.FloatTensor([0]).cuda()
            CCL = torch.FloatTensor([0]).cuda()
            return_loss = []
        
            for N, f_maps in enumerate(zip(k_arr, q_arr)):
                k_maps, q_maps = f_maps
                # detach original images
                k_maps = k_maps.detach()
                k_cor, _ = instance_whitening.get_covariance_matrix(k_maps)
                q_cor, _ = instance_whitening.get_covariance_matrix(q_maps)
                cov_loss = self.criterion_CA(k_cor, q_cor)
                crosscov_loss = instance_whitening.cross_whitening_loss(k_maps, q_maps)
                CML = CML + cov_loss
                CCL = CCL + crosscov_loss
            CML = CML / len(k_arr)
            CCL = CCL / len(k_arr)

            return_loss.append(CML)
            return_loss.append(CCL)
            output = {
                'main_out': main_out,
                'features': f_style,
                'return_loss': return_loss,
                'k': k_arr,
                'q': q_arr
            }
                
            return output
        else:
            return main_out

def Upsample(x, size):
    """
    Wrapper Around the Upsample Call
    """
    return nn.functional.interpolate(x, size=size, mode='bilinear',
                                     align_corners=True)

class BASE_Transformer(ResNet):
    """
    Resnet of 8 downsampling + BIT + bitemporal feature Differencing + a small CNN
    """
    def __init__(self, input_nc, output_nc, with_pos, resnet_stages_num=5,
                 token_len=4, token_trans=True,
                 enc_depth=1, dec_depth=1,
                 dim_head=64, decoder_dim_head=64,
                 tokenizer=True, if_upsample_2x=True,
                 pool_mode='max', pool_size=2,
                 backbone='resnet50',
                 decoder_softmax=True, with_decoder_pos=None,
                 with_decoder=True, return_style_features=None, args=None):
        super(BASE_Transformer, self).__init__(input_nc, output_nc,backbone=backbone,
                                             resnet_stages_num=resnet_stages_num,
                                               if_upsample_2x=if_upsample_2x,args=args
                                               )
        self.token_len = token_len
        self.conv_a = nn.Conv2d(32, self.token_len, kernel_size=1,
                                padding=0, bias=False)
        self.tokenizer = tokenizer
        if not self.tokenizer:
            #  if not use tokenzier，then downsample the feature map into a certain size
            self.pooling_size = pool_size
            self.pool_mode = pool_mode
            self.token_len = self.pooling_size * self.pooling_size

        self.token_trans = token_trans
        self.with_decoder = with_decoder
        #self.return_style_features=return_style_features
        dim = 32
        mlp_dim = 2*dim
        self.ENN = TwoLayerConv2d(in_channels=32, out_channels=output_nc)

        self.with_pos = with_pos
        if with_pos is 'learned':
            self.pos_embedding = nn.Parameter(torch.randn(1, self.token_len*2, 32))
        decoder_pos_size = 256//4
        self.with_decoder_pos = with_decoder_pos
        if self.with_decoder_pos == 'learned':
            self.pos_embedding_decoder =nn.Parameter(torch.randn(1, 32,
                                                                 decoder_pos_size,
                                                                 decoder_pos_size))
        self.enc_depth = enc_depth
        self.dec_depth = dec_depth
        self.dim_head = dim_head
        self.decoder_dim_head = decoder_dim_head
        self.transformer = Transformer(dim=dim, depth=self.enc_depth, heads=8,
                                       dim_head=self.dim_head,
                                       mlp_dim=mlp_dim, dropout=0)
        self.transformer_decoder = TransformerDecoder(dim=dim, depth=self.dec_depth,
                            heads=8, dim_head=self.decoder_dim_head, mlp_dim=mlp_dim, dropout=0,
                                                      softmax=decoder_softmax)

    def _forward_semantic_tokens(self, x):
        b, c, h, w = x.shape
        spatial_attention = self.conv_a(x)
        spatial_attention = spatial_attention.view([b, self.token_len, -1]).contiguous()
        spatial_attention = torch.softmax(spatial_attention, dim=-1)
        x = x.view([b, c, -1]).contiguous()
        tokens = torch.einsum('bln,bcn->blc', spatial_attention, x)

        return tokens

    def _forward_reshape_tokens(self, x):
        # b,c,h,w = x.shape
        if self.pool_mode is 'max':
            x = F.adaptive_max_pool2d(x, [self.pooling_size, self.pooling_size])
        elif self.pool_mode is 'ave':
            x = F.adaptive_avg_pool2d(x, [self.pooling_size, self.pooling_size])
        else:
            x = x
        tokens = rearrange(x, 'b c h w -> b (h w) c')
        return tokens

    def _forward_transformer(self, x):
        if self.with_pos:
            x += self.pos_embedding
        x = self.transformer(x)
        return x

    def _forward_transformer_decoder(self, x, m):
        b, c, h, w = x.shape
        if self.with_decoder_pos == 'fix':
            x = x + self.pos_embedding_decoder
        elif self.with_decoder_pos == 'learned':
            x = x + self.pos_embedding_decoder
        x = rearrange(x, 'b c h w -> b (h w) c')
        x = self.transformer_decoder(x, m)
        x = rearrange(x, 'b (h w) c -> b c h w', h=h)
        return x

    def _forward_simple_decoder(self, x, m):
        b, c, h, w = x.shape
        b, l, c = m.shape
        m = m.expand([h,w,b,l,c])
        m = rearrange(m, 'h w b l c -> l b c h w')
        m = m.sum(0)
        x = x + m
        return x

    def exp_evidence(self, y):
        return torch.exp(torch.clamp(y, -10, 10))

    def trans_feat(self, x1, x2):
        if self.tokenizer:
                main_token1 = self._forward_semantic_tokens(x1['main_out'])
                main_token2 = self._forward_semantic_tokens(x2['main_out'])
        else:
            main_token1 = self._forward_reshape_tokens(x1['main_out'])
            main_token2 = self._forward_reshape_tokens(x2['main_out'])
        # forward transformer encoder
        if self.token_trans:
            self.tokens_ = torch.cat([main_token1, main_token2], dim=1)
            self.tokens = self._forward_transformer(self.tokens_)
            main_token1, main_token2 = self.tokens.chunk(2, dim=1)
        # forward transformer decoder
        if self.with_decoder:
            main_x1 = self._forward_transformer_decoder(x1['main_out'], main_token1)
            main_x2 = self._forward_transformer_decoder(x2['main_out'], main_token2)
        else:
            main_x1 = self._forward_simple_decoder(x1['main_out'], main_token1)
            main_x2 = self._forward_simple_decoder(x2['main_out'], main_token2)
        # feature differencing
        main_x = torch.abs(main_x1 - main_x2)
        if not self.if_upsample_2x:
            main_x = self.upsamplex2(main_x)
            main_x1 = self.upsamplex2(main_x1)
            main_x2 = self.upsamplex2(main_x2)
        main_x = self.upsamplex4(main_x)
        main_x1 = self.upsamplex4(main_x1)
        main_x2 = self.upsamplex4(main_x2)
        
        
        return main_x, main_x1, main_x2

    def CAL(self, x1 ,x2):
        DCL1 = torch.FloatTensor([0]).cuda()
        DCL2 = torch.FloatTensor([0]).cuda()
        feat1 = x1['features']
        feat2 = x2['features']
        k1 = x1['k']
        q1 = x1['q']
        k2 = x2['k']
        q2 = x2['q']
        for N, f_maps in enumerate(zip(k1, k2)):
            k1_maps, k2_maps = f_maps
            # detach original images
            k1_maps = k1_maps.detach()
            crosscov_loss12 = instance_whitening.cross_whitening_loss(k1_maps, k2_maps)
            DCL1 = torch.abs(1-crosscov_loss12) + DCL1
        DCCL1 = DCL1/len(k1)
        for N, f_maps in enumerate(zip(q1, q2)):
            q1_maps, q2_maps = f_maps
            # detach original images
            q1_maps = q1_maps.detach()
            crosscov_loss21 = instance_whitening.cross_whitening_loss(q1_maps, q2_maps)
            DCL2 = torch.abs(1-crosscov_loss21) + DCL2
        DCCL2 = DCL2/len(k2)
        loss_CA1 = 0
        loss_CA2 = 0

        for i in range(len(x1['return_loss'])):
            loss_CA1 = loss_CA1 + x1['return_loss'][i]
        for i in range(len(x2['return_loss'])):
            loss_CA2 = loss_CA1 + x2['return_loss'][i]
        return loss_CA1, loss_CA2, DCCL1, DCCL2

    def edl_loss(self, func, alpha, y):
            S = torch.sum(alpha, dim=1, keepdim=True)
            loss = torch.sum(y * (func(
                S) - func(alpha)), dim=1, keepdim=True)
            return loss

    def EDL(self, main_x, y):
        main_x_alpah = self.exp_evidence(main_x) + 1
        y = torch.cat((y, y), dim=0)
        edl = self.edl_loss(torch.log, main_x_alpah, y).mean()
        return edl

    def compute_uncertainty(self, x, change_threshold=0.5):
        """
        计算变化区域的平均不确定性
        x: classifier输出的特征图 [batch, 2, H, W]
        change_threshold: 变化概率阈值（默认0.5）
        返回: 变化区域的平均不确定性（标量）
        """
        # 1. 计算原始不确定性图（整个图像）
        evidence = F.relu(x)
        alpha = evidence + 1
        S = torch.sum(alpha, dim=1, keepdim=True)  # [batch, 1, H, W]
        uncertainty_map = 2 / S  # [batch, 1, H, W]

        var_term = alpha * (S - alpha) / (S ** 2 * (S + 1))
        aleatoric_unc = torch.sum(var_term, dim=1, keepdim=True)

        # 2. 获取变化预测掩码
        change_prob = alpha[:, 0:1] / S  # 变化类概率 [batch, 1, H, W]
        change_mask = (change_prob > change_threshold).float()  # 二值变化掩码

        # 3. 提取变化区域的不确定性
        change_uncertainties = uncertainty_map * change_mask  # 变化区域的不确定性
        change_uncertainties_al = aleatoric_unc * change_mask  # 变化区域的不确定性

        # 4. 计算平均不确定性（只考虑变化区域）
        if torch.sum(change_mask) > 0:
            mean_uncertainty = torch.sum(change_uncertainties) / torch.sum(change_mask)
            mean_aleatoric_unc = torch.sum(change_uncertainties_al) / torch.sum(change_mask)
        else:
            mean_uncertainty = torch.tensor(0.0)  # 如果没有变化区域，返回0
            mean_aleatoric_unc = torch.tensor(0.0)

        return mean_uncertainty.item(), mean_aleatoric_unc.item(), change_uncertainties, change_uncertainties_al


    def forward(self, x1, x2, y, return_style_features, device_id):
        # forward backbone resnet
        #print(return_style_features)
        x1o = x1
        x2o = x2
        x1 = self.forward_single(x1, return_style_features=return_style_features)
        x2 = self.forward_single(x2, return_style_features=return_style_features)
        if return_style_features:
            #print(x1.shape)
            return x1
        if self.training:
            #ori
            loss_CA1, loss_CA2, DCCL1, DCCL2 = self.CAL(x1, x2)
            main_x, main_x1, main_x2 = self.trans_feat(x1, x2)
            
            # EDL
            e_main_x1 = self.ENN(main_x1)
            e_main_x2 = self.ENN(main_x2)
            e_main_x = torch.abs(e_main_x1 - e_main_x2)
            edl = self.EDL(e_main_x, y)
            # forward small cnn
            main_x = self.classifier(main_x)
            #softmax
            if self.output_sigmoid:
                main_x = self.sigmoid(main_x)
            loss = edl + loss_CA1 + loss_CA2 + (DCCL1 + DCCL2)
            #loss = loss_CA1 + loss_CA2 + DCCL1 + DCCL2

            #exchange
            x1c, x2c = swap_image_patches(x1o, x2o, patch_size=16, num_patches=100)
            x1c = x1c.to(device_id)
            x2c = x2c.to(device_id)
            x1c = self.forward_single(x1c, return_style_features=return_style_features)
            x2c = self.forward_single(x2c, return_style_features=return_style_features)
            loss_CA1c, loss_CA2c, DCCL1c, DCCL2c = self.CAL(x1c, x2c)
            main_xc, main_x1c, main_x2c = self.trans_feat(x1c, x2c)
            
            # EDL
            e_main_x1c = self.ENN(main_x1c)
            e_main_x2c = self.ENN(main_x2c)
            e_main_xc = torch.abs(e_main_x1c - e_main_x2c)
            edlc = self.EDL(e_main_xc, y)
            # forward small cnn
            main_xc = self.classifier(main_xc)
            #softmax
            if self.output_sigmoid:
                main_xc = self.sigmoid(main_xc)
            lossc = edlc + (loss_CA1c + loss_CA2c) + (DCCL1c + DCCL2c)
            #lossc = loss_CA1c + loss_CA2c + DCCL1c + DCCL2c 
            totalloss = loss + 0.2*lossc
            return {'main_x': main_x, 'main_xc': main_xc, 'loss': totalloss}

        else:
            #  forward tokenzier
            if self.tokenizer:
                token1 = self._forward_semantic_tokens(x1)
                token2 = self._forward_semantic_tokens(x2)
            else:
                token1 = self._forward_reshape_tokens(x1)
                token2 = self._forward_reshape_tokens(x2)
            # forward transformer encoder
            if self.token_trans:
                self.tokens_ = torch.cat([token1, token2], dim=1)
                self.tokens = self._forward_transformer(self.tokens_)
                token1, token2 = self.tokens.chunk(2, dim=1)
            # forward transformer decoder
            if self.with_decoder:
                x1 = self._forward_transformer_decoder(x1, token1)
                x2 = self._forward_transformer_decoder(x2, token2)
            else:
                x1 = self._forward_simple_decoder(x1, token1)
                x2 = self._forward_simple_decoder(x2, token2)
            # feature differencing
            x = torch.abs(x1 - x2)
            if not self.if_upsample_2x:
                x = self.upsamplex2(x)
            x = self.upsamplex4(x)
            # forward small cnn
            x = self.classifier(x)
            evidence = F.relu(x)
            alpha = evidence + 1
            change_prob = alpha[:, 0:1] / torch.sum(alpha, dim=1, keepdim=True)
            uncertainty, al, es_map, al_map = self.compute_uncertainty(x)
            if self.output_sigmoid:
                x = self.sigmoid(x)
            return x, uncertainty, al, es_map, al_map

def swap_image_patches(img1, img2, patch_size, num_patches):
    # 确保补丁大小是奇数
    if patch_size % 2 == 0:
        patch_size += 1
    offset = patch_size // 2

    # 获取图像的批次大小、通道数、高度和宽度
    batch_size, channels, height, width = img1.shape

    # 确保补丁尺寸不会导致越界
    max_x = width - offset - 1
    max_y = height - offset - 1

    # 创建图像的可写副本
    img1_copy = np.copy(img1.cpu())
    img2_copy = np.copy(img2.cpu())

    for _ in range(num_patches):
        for b in range(batch_size):
            # 随机选择补丁的中心点
            x_center = random.randint(offset, max_x)
            y_center = random.randint(offset, max_y)
            
            # 计算补丁的左上角和右下角坐标
            x1 = x_center - offset
            y1 = y_center - offset
            x2 = x1 + patch_size
            y2 = y1 + patch_size
            
            # 交换补丁
            patch1 = img1_copy[b, y1:y2, x1:x2, :].copy()
            patch2 = img2_copy[b, y1:y2, x1:x2, :].copy()
            img2_copy[b, y1:y2, x1:x2, :] = patch1
            img1_copy[b, y1:y2, x1:x2, :] = patch2

    # 将numpy数组转换为PyTorch张量
    img1_tensor = torch.from_numpy(img1_copy)
    img2_tensor = torch.from_numpy(img2_copy)

    return img1_tensor, img2_tensor

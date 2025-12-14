import numpy as np
import matplotlib.pyplot as plt
import os
from utils import farthest_point_sample_tensor
import utils
from models.networks import *
import torchvision.models as models
import torch
import torch.optim as optim
import torch.nn.functional as F
from misc.metric_tool import ConfuseMatrixMeter
from models.losses import cross_entropy
import models.losses as losses
import torch.distributed as dist
from misc.logger_tool import Logger, Timer

from utils import de_norm


class CDTrainer():

    def __init__(self, args, dataloaders):

        self.dataloaders = dataloaders

        self.n_class = args.n_class
        # define G
        self.net_G = define_G(args=args, gpu_ids=args.gpu_ids)
        # self.net_G = BASE_Transformer(input_nc=3, output_nc=2, token_len=4, resnet_stages_num=4,
        #                      with_pos='learned', enc_depth=1, dec_depth=8)

        self.device = torch.device("cuda:%s" % args.gpu_ids[0] if torch.cuda.is_available() and len(args.gpu_ids)>0
                                   else "cpu")
        print(self.device)

        # Learning rate and Beta1 for Adam optimizers
        self.lr = args.lr

        # define optimizers
        self.optimizer_G = optim.SGD(self.net_G.parameters(), lr=self.lr,
                                     momentum=0.9,
                                     weight_decay=5e-4)

        # define lr schedulers
        self.exp_lr_scheduler_G = get_scheduler(self.optimizer_G, args)

        self.running_metric = ConfuseMatrixMeter(n_class=2)

        # define logger file
        logger_path = os.path.join(args.checkpoint_dir, 'log.txt')
        self.logger = Logger(logger_path)
        self.logger.write_dict_str(args.__dict__)
        # define timer
        self.timer = Timer()
        self.batch_size = args.batch_size

        #  training log
        self.epoch_acc = 0
        self.best_val_acc = 0.0
        self.best_epoch_id = 0
        self.epoch_to_start = 0
        self.max_num_epochs = args.max_epochs

        self.global_step = 0
        self.steps_per_epoch = len(dataloaders['train'])
        self.total_steps = (self.max_num_epochs - self.epoch_to_start)*self.steps_per_epoch

        self.G_pred = None
        self.pred_vis = None
        self.batch = None
        self.G_loss = None
        self.aux_loss = None
        self.is_training = False
        self.batch_id = 0
        self.epoch_id = 0
        self.checkpoint_dir = args.checkpoint_dir
        self.vis_dir = args.vis_dir
        self.teacher = models.resnet50(pretrained=True)
        self.args = args

        # define the loss functions
        if args.loss == 'ce':
            self._pxl_loss = cross_entropy
        elif args.loss == 'bce':
            self._pxl_loss = losses.binary_ce
        else:
            raise NotImplemented(args.loss)

        self.VAL_ACC = np.array([], np.float32)
        if os.path.exists(os.path.join(self.checkpoint_dir, 'val_acc.npy')):
            self.VAL_ACC = np.load(os.path.join(self.checkpoint_dir, 'val_acc.npy'))
        self.TRAIN_ACC = np.array([], np.float32)
        if os.path.exists(os.path.join(self.checkpoint_dir, 'train_acc.npy')):
            self.TRAIN_ACC = np.load(os.path.join(self.checkpoint_dir, 'train_acc.npy'))

        # check and create model dir
        if os.path.exists(self.checkpoint_dir) is False:
            os.mkdir(self.checkpoint_dir)
        if os.path.exists(self.vis_dir) is False:
            os.mkdir(self.vis_dir)


    def _load_checkpoint(self, ckpt_name='last_ckpt.pt'):

        if os.path.exists(os.path.join(self.checkpoint_dir, ckpt_name)):
            self.logger.write('loading last checkpoint...\n')
            # load the entire checkpoint
            checkpoint = torch.load(os.path.join(self.checkpoint_dir, ckpt_name),
                                    map_location=self.device)
            # update net_G states
            self.net_G.load_state_dict(checkpoint['model_G_state_dict'])

            self.optimizer_G.load_state_dict(checkpoint['optimizer_G_state_dict'])
            self.exp_lr_scheduler_G.load_state_dict(
                checkpoint['exp_lr_scheduler_G_state_dict'])

            self.net_G.to(self.device)

            # update some other states
            self.epoch_to_start = checkpoint['epoch_id'] + 1
            self.best_val_acc = checkpoint['best_val_acc']
            self.best_epoch_id = checkpoint['best_epoch_id']

            self.total_steps = (self.max_num_epochs - self.epoch_to_start)*self.steps_per_epoch

            self.logger.write('Epoch_to_start = %d, Historical_best_acc = %.4f (at epoch %d)\n' %
                  (self.epoch_to_start, self.best_val_acc, self.best_epoch_id))
            self.logger.write('\n')

        else:
            print('training from scratch...')

    def _timer_update(self):
        self.global_step = (self.epoch_id-self.epoch_to_start) * self.steps_per_epoch + self.batch_id

        self.timer.update_progress((self.global_step + 1) / self.total_steps)
        est = self.timer.estimated_remaining()
        imps = (self.global_step + 1) * self.batch_size / self.timer.get_stage_elapsed()
        return imps, est

    def _visualize_pred(self):
        if self.is_training:
            a, b = torch.chunk(self.G_pred['main_x'], 2, dim=0)
            pred = torch.argmax(a, dim=1, keepdim=True)
        else:
            pred = torch.argmax(self.G_pred, dim=1, keepdim=True)
        pred_vis = pred * 255
        return pred_vis

    def _save_checkpoint(self, ckpt_name):
        torch.save({
            'epoch_id': self.epoch_id,
            'best_val_acc': self.best_val_acc,
            'best_epoch_id': self.best_epoch_id,
            'model_G_state_dict': self.net_G.state_dict(),
            'optimizer_G_state_dict': self.optimizer_G.state_dict(),
            'exp_lr_scheduler_G_state_dict': self.exp_lr_scheduler_G.state_dict(),
        }, os.path.join(self.checkpoint_dir, ckpt_name))

    def _update_lr_schedulers(self):
        self.exp_lr_scheduler_G.step()

    def _update_metric(self):
        """
        update metric
        """
        if self.is_training:
            target = self.batch['L'].to(self.device).detach()
            a, b = torch.chunk(self.G_pred['main_x'], 2, dim=0)
            G_pred = a.detach()

            G_pred = torch.argmax(G_pred, dim=1)

            current_score = self.running_metric.update_cm(pr=G_pred.cpu().numpy(), gt=target.cpu().numpy())
            return current_score
        else:
            target = self.batch['L'].to(self.device).detach()
            G_pred = self.G_pred.detach()

            G_pred = torch.argmax(G_pred, dim=1)

            current_score = self.running_metric.update_cm(pr=G_pred.cpu().numpy(), gt=target.cpu().numpy())
            return current_score

    def _collect_running_batch_states(self):

        running_acc = self._update_metric()

        m = len(self.dataloaders['train'])
        if self.is_training is False:
            m = len(self.dataloaders['val'])

        imps, est = self._timer_update()
        if np.mod(self.batch_id, 100) == 1:
            message = 'Is_training: %s. [%d,%d][%d,%d], imps: %.2f, est: %.2fh, G_loss: %.5f, running_mf1: %.5f\n' %\
                      (self.is_training, self.epoch_id, self.max_num_epochs-1, self.batch_id, m,
                     imps*self.batch_size, est,
                     self.G_loss.item(), running_acc)
            self.logger.write(message)


        if np.mod(self.batch_id, 500) == 1:
            vis_input = utils.make_numpy_grid(de_norm(self.batch['A']))
            vis_input2 = utils.make_numpy_grid(de_norm(self.batch['B']))

            vis_pred = utils.make_numpy_grid(self._visualize_pred())

            vis_gt = utils.make_numpy_grid(self.batch['L'])
            vis = np.concatenate([vis_input, vis_input2, vis_pred, vis_gt], axis=0)
            vis = np.clip(vis, a_min=0.0, a_max=1.0)
            file_name = os.path.join(
                self.vis_dir, 'istrain_'+str(self.is_training)+'_'+
                              str(self.epoch_id)+'_'+str(self.batch_id)+'.jpg')
            plt.imsave(file_name, vis)

    def _collect_epoch_states(self):
        scores = self.running_metric.get_scores()
        self.epoch_acc = scores['mf1']
        self.logger.write('Is_training: %s. Epoch %d / %d, epoch_mF1= %.5f\n' %
              (self.is_training, self.epoch_id, self.max_num_epochs-1, self.epoch_acc))
        message = ''
        for k, v in scores.items():
            message += '%s: %.5f ' % (k, v)
        self.logger.write(message+'\n')
        self.logger.write('\n')

    def _update_checkpoints(self):

        # save current model
        self._save_checkpoint(ckpt_name='last_ckpt.pt')
        self.logger.write('Lastest model updated. Epoch_acc=%.4f, Historical_best_acc=%.4f (at epoch %d)\n'
              % (self.epoch_acc, self.best_val_acc, self.best_epoch_id))
        self.logger.write('\n')

        # update the best model (based on eval acc)
        if self.epoch_acc > self.best_val_acc:
            self.best_val_acc = self.epoch_acc
            self.best_epoch_id = self.epoch_id
            self._save_checkpoint(ckpt_name='best_ckpt.pt')
            self.logger.write('*' * 10 + 'Best model updated!\n')
            self.logger.write('\n')

    def _update_training_acc_curve(self):
        # update train acc curve
        self.TRAIN_ACC = np.append(self.TRAIN_ACC, [self.epoch_acc])
        np.save(os.path.join(self.checkpoint_dir, 'train_acc.npy'), self.TRAIN_ACC)

    def _update_val_acc_curve(self):
        # update val acc curve
        self.VAL_ACC = np.append(self.VAL_ACC, [self.epoch_acc])
        np.save(os.path.join(self.checkpoint_dir, 'val_acc.npy'), self.VAL_ACC)

    def _clear_cache(self):
        self.running_metric.clear()


    def _forward_pass(self, batch, return_style_features):
        self.batch = batch
        img_in1 = batch['A'].to(self.device)
        img_in2 = batch['B'].to(self.device)
        gt = batch['L'].to(self.device)
        self.G_pred = self.net_G(img_in1, img_in2, gt, return_style_features=return_style_features, device_id = self.device)

    def fps_forward_pass(self, batch, return_style_features):
        self.batch = batch
        img_in1 = batch['A'].to(self.device)
        img_in2 = batch['B'].to(self.device)
        gt = batch['L'].to(self.device)
        self.G_pred = self.net_G(img_in1, img_in2, gt, return_style_features=return_style_features, device_id = self.device)
        out = self.G_pred
        return out

        

    def _backward_G(self):
        if self.is_training:
            pred = self.G_pred # all_output
            gt = self.batch['L'].to(self.device).long()
            gt = torch.cat((gt, gt), dim=0)
            #GTloss
            self.GT_loss = self._pxl_loss(pred['main_x'], gt)
            #consistency_loss
            outputs_sm = F.softmax(pred['main_x'], dim=1) ##  2B,C,H,W, first B is x, last B is x_new
            im_prob = outputs_sm[:4] #if batch_size=4
            aug_prob = outputs_sm[4:]
            aug_prob = aug_prob.permute(0,2,3,1).reshape(-1, 2)
            im_prob = im_prob.permute(0,2,3,1).reshape(-1, 2)
            p_mixture = torch.clamp((aug_prob + im_prob) / 2., 1e-7, 1).log()
            consistency_loss =  10*(
                        F.kl_div(p_mixture, aug_prob, reduction='batchmean') +
                        F.kl_div(p_mixture, im_prob, reduction='batchmean') 
                        ) / 2.
            self.loss = 0.5*self.GT_loss + consistency_loss
            
            #GTlossc
            self.GT_lossc = self._pxl_loss(pred['main_xc'], gt)
            #consistency_loss
            outputs_smc = F.softmax(pred['main_xc'], dim=1) ##  2B,C,H,W, first B is x, last B is x_new
            im_probc = outputs_smc[:4] #if batch_size=4
            aug_probc = outputs_smc[4:]
            aug_probc = aug_probc.permute(0,2,3,1).reshape(-1, 2)
            im_probc = im_probc.permute(0,2,3,1).reshape(-1, 2)
            p_mixturec = torch.clamp((aug_probc + im_probc) / 2., 1e-7, 1).log()
            consistency_lossc =  10*(
                        F.kl_div(p_mixturec, aug_probc, reduction='batchmean') +
                        F.kl_div(p_mixturec, im_probc, reduction='batchmean') 
                        ) / 2.
            self.lossc = 0.5*self.GT_lossc + consistency_lossc
            self.G_loss = self.loss + 0.2*self.lossc + 0.2*pred['loss']

            self.G_loss.backward()


    def train_models(self):

        self._load_checkpoint()
        #return_style_features=True

        # loop over the dataset multiple times
        for self.epoch_id in range(self.epoch_to_start, self.max_num_epochs):

            ################## train #################
            ##########################################
            self._clear_cache()
            self.is_training = True
            self.net_G.train()  # Set model to training mode
            #self.teacher.eval()
            # Iterate over data.
            self.logger.write('lr: %0.7f\n' % self.optimizer_G.param_groups[0]['lr'])
            for self.batch_id, batch in enumerate(self.dataloaders['train'], 0):
                self._forward_pass(batch, return_style_features=False)
                # update G
                self.optimizer_G.zero_grad()
                self._backward_G()
                self.optimizer_G.step()
                self._collect_running_batch_states()
                self._timer_update()

            self._collect_epoch_states()
            self._update_training_acc_curve()
            self._update_lr_schedulers()

            ############## train FPS #################
            ##########################################

            print("use FPS")
            self.net_G.eval()
            style_list = torch.empty(size=(0,2,self.args.style_dim)).cuda() # 0,2,C
            for trial in range(self.args.proto_trials):
                for val_idx, batch in enumerate(self.dataloaders['train'], 0):
                    #print('FPS')

                    with torch.no_grad():
                        features = self.fps_forward_pass(batch, return_style_features=True) # B,C,H,W
                    features = features
                    img_mean = features.mean(dim=[2,3]) # B,C
                    img_var = features.var(dim=[2,3]) # B,C
                    img_sig = (img_var+1e-7).sqrt()
                    img_statis = torch.stack((img_mean, img_sig), dim=1) # B,2,C
                    style_list = torch.cat((style_list, img_statis), dim=0)

                    #del img

                    # Logging
                    # if val_idx % 20 == 0:
                    #     if args.local_rank == 0:
                    #         logging.info("trial {:d} \t validating for prototype: {:d} / {:d} ".format(trial, val_idx, len(train_loader)))
                    # if args.test_mode and val_idx > 30:
                    #     break
                    del batch
            # if torch.cuda.is_available() and dist.is_available() and dist.is_initialized():
            #     style_list = concat_all_gather(style_list) # N,2,C

            print('final style list size : ',style_list.size())
            style_list = style_list.reshape(style_list.size(0), -1).detach()

            proto_styles, centroids = farthest_point_sample_tensor(style_list, self.args.base_style_num) # C,2C


            proto_styles = proto_styles.reshape(self.args.base_style_num, 2, self.args.style_dim)
            proto_mean, proto_std = proto_styles[:,0], proto_styles[:,1]
            print('proto style shape ===> ',proto_styles.shape)

            if self.args.local_rank == 0:
                print('style info first after calculation~~~')
                print(proto_mean)

            self.net_G.SHM.proto_mean.copy_(proto_mean)
            self.net_G.SHM.proto_std.copy_(proto_std)

            # style_list = torch.empty(size=(0,2,3)).cuda() # 0,2,C
            # for trial in range(self.args.proto_trials):
            #     for val_idx, batch in enumerate(self.dataloaders['train'], 0):

            #         with torch.no_grad():
            #             features = self.fps_forward_pass(batch, return_style_features=True) # B,C,H,W
            #         features = features[1][1]
            #         img_mean = features.mean(dim=[2,3]) # B,C
            #         img_var = features.var(dim=[2,3]) # B,C
            #         img_sig = (img_var+1e-7).sqrt()
            #         img_statis = torch.stack((img_mean, img_sig), dim=1) # B,2,C
            #         style_list = torch.cat((style_list, img_statis), dim=0)

            #         #del img

            #         # Logging
            #         # if val_idx % 20 == 0:
            #         #     if args.local_rank == 0:
            #         #         logging.info("trial {:d} \t validating for prototype: {:d} / {:d} ".format(trial, val_idx, len(train_loader)))
            #         # if args.test_mode and val_idx > 30:
            #         #     break
            #         del batch
            # # if torch.cuda.is_available() and dist.is_available() and dist.is_initialized():
            # #     style_list = concat_all_gather(style_list) # N,2,C

            # print('final style list size : ',style_list.size())
            # style_list = style_list.reshape(style_list.size(0), -1).detach()

            # proto_styles, centroids = farthest_point_sample_tensor(style_list, self.args.base_style_num) # C,2C


            # proto_styles = proto_styles.reshape(self.args.base_style_num, 2, 3)
            # proto_mean, proto_std = proto_styles[:,0], proto_styles[:,1]
            # print('proto style shape ===> ',proto_styles.shape)

            # if self.args.local_rank == 0:
            #     print('style info first after calculation~~~')
            #     print(proto_mean)


            
            # self.net_G.SHM_PIC.proto_mean.copy_(proto_mean)
            # self.net_G.SHM_PIC.proto_std.copy_(proto_std)

            del style_list, proto_styles, proto_mean, proto_std


            ################## Eval ##################
            ##########################################
            self.logger.write('Begin evaluation...\n')
            self._clear_cache()
            self.is_training = False
            self.net_G.eval()

            # Iterate over data.
            for self.batch_id, batch in enumerate(self.dataloaders['val'], 0):
                with torch.no_grad():
                    self._forward_pass(batch, return_style_features=False)
                self._collect_running_batch_states()
            self._collect_epoch_states()

            ########### Update_Checkpoints ###########
            ##########################################
            self._update_val_acc_curve()
            self._update_checkpoints()
            
@torch.no_grad()
def concat_all_gather(tensor):
    """
    Performs all_gather operation on the provided tensors.
    *** Warning ***: torch.distributed.all_gather has no gradient.
    """
    tensors_gather = [torch.ones_like(tensor)
        for _ in range(torch.distributed.get_world_size())]
    torch.distributed.all_gather(tensors_gather, tensor, async_op=False)

    output = torch.cat(tensors_gather, dim=0)
    return output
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
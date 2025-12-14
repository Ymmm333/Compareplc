import os
import numpy as np
import matplotlib.pyplot as plt

from models.networks import *
from misc.metric_tool import ConfuseMatrixMeter
from misc.logger_tool import Logger
from utils import de_norm
import utils


# Decide which device we want to run on
# torch.cuda.current_device()

# device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


class CDEvaluator():

    def __init__(self, args, dataloader):

        self.dataloader = dataloader

        self.n_class = args.n_class
        # define G
        self.net_G = define_G(args=args, gpu_ids=args.gpu_ids)
        self.device = torch.device("cuda:%s" % args.gpu_ids[0] if torch.cuda.is_available() and len(args.gpu_ids)>0
                                   else "cpu")
        print(self.device)

        # define some other vars to record the training states
        self.running_metric = ConfuseMatrixMeter(n_class=self.n_class)

        # define logger file
        logger_path = os.path.join(args.checkpoint_dir, 'log_test.txt')
        self.logger = Logger(logger_path)
        self.logger.write_dict_str(args.__dict__)


        #  training log
        self.epoch_acc = 0
        self.best_val_acc = 0.0
        self.best_epoch_id = 0

        self.steps_per_epoch = len(dataloader)

        self.G_pred = None
        self.pred_vis = None
        self.batch = None
        self.is_training = False
        self.batch_id = 0
        self.epoch_id = 0
        self.checkpoint_dir = args.checkpoint_dir
        self.vis_dir = args.vis_dir

        #uncer
        self.total_uncertainty = 0.0
        self.total_samples = 0
        self.uncertainty_list = []  # 可选：存储每张图片的不确定性

        self.total_uncertainty_al = 0.0
        self.uncertainty_list_al = []  # 可选：存储每张图片的不确定性

        self.uncertainty_vis_dir = self.checkpoint_dir

        # check and create model dir
        if os.path.exists(self.checkpoint_dir) is False:
            os.mkdir(self.checkpoint_dir)
        if os.path.exists(self.vis_dir) is False:
            os.mkdir(self.vis_dir)


    def _load_checkpoint(self, checkpoint_name='best_ckpt.pt'):

        if os.path.exists(os.path.join(self.checkpoint_dir, checkpoint_name)):
            self.logger.write('loading last checkpoint...\n')
            # load the entire checkpoint
            checkpoint = torch.load(os.path.join(self.checkpoint_dir, checkpoint_name), map_location=self.device)

            self.net_G.load_state_dict(checkpoint['model_G_state_dict'])

            self.net_G.to(self.device)

            # update some other states
            self.best_val_acc = checkpoint['best_val_acc']
            self.best_epoch_id = checkpoint['best_epoch_id']

            self.logger.write('Eval Historical_best_acc = %.4f (at epoch %d)\n' %
                  (self.best_val_acc, self.best_epoch_id))
            self.logger.write('\n')

        else:
            raise FileNotFoundError('no such checkpoint %s' % checkpoint_name)


    def _visualize_pred(self):
        pred = torch.argmax(self.G_pred, dim=1, keepdim=True)
        pred_vis = pred * 255
        return pred_vis


    def _update_metric(self):
        """
        update metric
        """
        target = self.batch['L'].to(self.device).detach()
        G_pred = self.G_pred.detach()
        G_pred = torch.argmax(G_pred, dim=1)

        current_score = self.running_metric.update_cm(pr=G_pred.cpu().numpy(), gt=target.cpu().numpy())
        return current_score

    def _collect_running_batch_states(self):

        running_acc = self._update_metric()

        m = len(self.dataloader)

        if np.mod(self.batch_id, 100) == 1:
            message = 'Is_training: %s. [%d,%d],  running_mf1: %.5f\n' %\
                      (self.is_training, self.batch_id, m, running_acc)
            self.logger.write(message)

        if np.mod(self.batch_id, 100) == 1:
            vis_input = utils.make_numpy_grid(de_norm(self.batch['A']))
            vis_input2 = utils.make_numpy_grid(de_norm(self.batch['B']))

            vis_pred = utils.make_numpy_grid(self._visualize_pred())

            vis_gt = utils.make_numpy_grid(self.batch['L'])
            vis = np.concatenate([vis_input, vis_input2, vis_pred, vis_gt], axis=0)
            vis = np.clip(vis, a_min=0.0, a_max=1.0)
            file_name = os.path.join(
                self.vis_dir, 'eval_' + str(self.batch_id)+'.jpg')
            plt.imsave(file_name, vis)

        current_uncertainty = self.total_uncertainty / self.total_samples
        current_uncertainty_al = self.total_uncertainty_al / self.total_samples
        message = f'Batch: {self.batch_id}/{len(self.dataloader)}, ' \
                  f'Current Avg Uncertainty: {current_uncertainty:.4f}\n' \
                  f'Current Avg Uncertainty_al: {current_uncertainty_al:.4f}\n'

        self.logger.write(message)


    def _collect_epoch_states(self):

        scores_dict = self.running_metric.get_scores()

        np.save(os.path.join(self.checkpoint_dir, 'scores_dict.npy'), scores_dict)

        self.epoch_acc = scores_dict['mf1']

        with open(os.path.join(self.checkpoint_dir, '%s.txt' % (self.epoch_acc)),
                  mode='a') as file:
            pass

        message = ''
        for k, v in scores_dict.items():
            message += '%s: %.5f ' % (k, v)
        self.logger.write('%s\n' % message)  # save the message

        self.logger.write('\n')

    def _clear_cache(self):
        self.running_metric.clear()

    def _forward_pass(self, batch, return_style_features):
        self.batch = batch
        img_in1 = batch['A'].to(self.device)
        img_in2 = batch['B'].to(self.device)
        gt = 0
        self.G_pred, uncertainty, uncertainty_al, es_map, al_map = self.net_G(img_in1, img_in2, gt, return_style_features=return_style_features, device_id = self.device)
        # 收集不确定性数据
        batch_size = img_in1.size(0)
        self.total_uncertainty += uncertainty * batch_size
        self.total_samples += batch_size
        self.uncertainty_list.append(uncertainty)  # 可选：存储每张图片的值

        self.total_uncertainty_al += uncertainty_al * batch_size
        self.uncertainty_list_al.append(uncertainty_al)  # 可选：存储每张图片的值

        # self._visualize_uncertainties(self.batch, es_map, al_map)
        
    def _count_parameters(self, model):
        """
        Count the number of parameters in the model.
        """
        return sum(p.numel() for p in model.parameters() if p.requires_grad)

    # def _visualize_uncertainties(self, batch, epistemic_unc, aleatoric_unc):
    #     """
    #     可视化认知不确定性和偶然不确定性
    #     :param batch: 当前批次数据
    #     :param epistemic_unc: 认知不确定性 [batch, 1, H, W]
    #     :param aleatoric_unc: 偶然不确定性 [batch, 1, H, W]
    #     """
    #     batch_size = epistemic_unc.shape[0]
    #
    #     for i in range(batch_size):
    #         # 1. 准备输入图像
    #         img1 = de_norm(batch['A'][i]).cpu().numpy().transpose(1, 2, 0)
    #         img2 = de_norm(batch['B'][i]).cpu().numpy().transpose(1, 2, 0)
    #
    #         # 2. 获取不确定性图
    #         ep_unc = epistemic_unc[i, 0].cpu().numpy()
    #         al_unc = aleatoric_unc[i, 0].cpu().numpy()
    #         total_unc = ep_unc + al_unc
    #
    #         # 3. 创建可视化画布
    #         fig, axes = plt.subplots(2, 3, figsize=(18, 12))
    #
    #         # 4. 显示输入图像
    #         axes[0, 0].imshow(img1)
    #         axes[0, 0].set_title('Time 1 Image')
    #         axes[0, 0].axis('off')
    #
    #         axes[0, 1].imshow(img2)
    #         axes[0, 1].set_title('Time 2 Image')
    #         axes[0, 1].axis('off')
    #
    #         # 5. 可视化认知不确定性
    #         ep_im = axes[0, 2].imshow(ep_unc, cmap='viridis')
    #         axes[0, 2].set_title('Epistemic Uncertainty')
    #         axes[0, 2].axis('off')
    #         fig.colorbar(ep_im, ax=axes[0, 2])
    #
    #         # 6. 可视化偶然不确定性
    #         al_im = axes[1, 0].imshow(al_unc, cmap='plasma')
    #         axes[1, 0].set_title('Aleatoric Uncertainty')
    #         axes[1, 0].axis('off')
    #         fig.colorbar(al_im, ax=axes[1, 0])
    #
    #         # 7. 可视化总不确定性
    #         total_im = axes[1, 1].imshow(total_unc, cmap='inferno')
    #         axes[1, 1].set_title('Total Uncertainty')
    #         axes[1, 1].axis('off')
    #         fig.colorbar(total_im, ax=axes[1, 1])
    #
    #         # 8. 叠加可视化
    #         overlay = np.zeros((*ep_unc.shape, 3))
    #         overlay[:, :, 0] = al_unc  # 红色通道: 偶然不确定性
    #         overlay[:, :, 1] = ep_unc  # 绿色通道: 认知不确定性
    #         axes[1, 2].imshow(np.clip(overlay, 0, 1))
    #         axes[1, 2].set_title('Overlay (Red: Aleatoric, Green: Epistemic)')
    #         axes[1, 2].axis('off')
    #
    #         # 9. 保存可视化结果
    #         plt.tight_layout()
    #         save_path = os.path.join(
    #             self.uncertainty_vis_dir,
    #             f'unc_batch{self.batch_id}_img{i}.png'
    #         )
    #         plt.savefig(save_path, dpi=150, bbox_inches='tight')
    #         plt.close(fig)
    #
    #         print(f"Saved uncertainty visualization to {save_path}")
    #
    #         # 10. 额外保存单独的不确定性图(可选)
    #         self._save_individual_uncertainty_maps(ep_unc, al_unc, save_path)

    def _save_individual_uncertainty_maps(self, ep_unc, al_unc, base_path):
        """保存单独的不确定性图供后续分析使用"""
        # 保存认知不确定性
        ep_path = base_path.replace('.png', '_epistemic.png')
        plt.imsave(ep_path, ep_unc, cmap='viridis')

        # 保存偶然不确定性
        al_path = base_path.replace('.png', '_aleatoric.png')
        plt.imsave(al_path, al_unc, cmap='plasma')

        # 保存总不确定性
        total_path = base_path.replace('.png', '_total.png')
        plt.imsave(total_path, ep_unc + al_unc, cmap='inferno')

    def _visualize_uncertainty_distribution(self):
        """可视化整个测试集的不确定性分布"""
        # 1. 创建分布直方图
        plt.figure(figsize=(12, 6))

        # 认知不确定性分布
        plt.subplot(1, 2, 1)
        plt.hist(self.uncertainty_list, bins=30, alpha=0.7, color='green')
        plt.title('Epistemic Uncertainty Distribution')
        plt.xlabel('Uncertainty Value')
        plt.ylabel('Frequency')

        # 偶然不确定性分布
        plt.subplot(1, 2, 2)
        plt.hist(self.uncertainty_list_al, bins=30, alpha=0.7, color='red')
        plt.title('Aleatoric Uncertainty Distribution')
        plt.xlabel('Uncertainty Value')
        plt.ylabel('Frequency')

        # 保存分布图
        dist_path = os.path.join(self.uncertainty_vis_dir, 'uncertainty_distribution.png')
        plt.savefig(dist_path, dpi=150)
        plt.close()

        # 2. 创建散点图观察两者关系
        plt.figure(figsize=(10, 8))
        plt.scatter(self.uncertainty_list, self.uncertainty_list_al, alpha=0.6)
        plt.xlabel('Epistemic Uncertainty')
        plt.ylabel('Aleatoric Uncertainty')
        plt.title('Correlation between Uncertainties')

        # 添加趋势线
        z = np.polyfit(self.uncertainty_list, self.uncertainty_list_al, 1)
        p = np.poly1d(z)
        plt.plot(self.uncertainty_list, p(self.uncertainty_list), "r--")

        # 保存散点图
        scatter_path = os.path.join(self.uncertainty_vis_dir, 'uncertainty_correlation.png')
        plt.savefig(scatter_path, dpi=150)
        plt.close()

        print(f"Saved uncertainty distribution visualizations to {self.uncertainty_vis_dir}")

    def eval_models(self, checkpoint_name='best_ckpt.pt'):
        self._load_checkpoint(checkpoint_name)

    def eval_models(self,checkpoint_name='best_ckpt.pt'):

        self._load_checkpoint(checkpoint_name)
        # 重置不确定性计数器
        self.total_uncertainty = 0.0
        self.total_samples = 0
        self.uncertainty_list = []

        self.total_uncertainty_al = 0.0
        self.uncertainty_list_al = []

        ################## Eval ##################
        ##########################################
        self.logger.write('Begin evaluation...\n')
        self._clear_cache()
        self.is_training = False
        self.net_G.eval()
        
        
        # Count and print the number of parameters
        num_params = self._count_parameters(self.net_G)
        print(f'Number of trainable parameters in the model: {num_params}')

        # Iterate over data.
        for self.batch_id, batch in enumerate(self.dataloader, 0):
            with torch.no_grad():
                self._forward_pass(batch, return_style_features=False)
            self._collect_running_batch_states()
        self._collect_epoch_states()
        # 计算最终平均不确定性
        if self.total_samples > 0:
            avg_uncertainty = self.total_uncertainty / self.total_samples
            avg_uncertainty_al = self.total_uncertainty_al / self.total_samples
            print(f"\n{'=' * 50}")
            print(f"Final Average Uncertainty: {avg_uncertainty:.4f}")
            print(f"Final Average Uncertainty_al: {avg_uncertainty_al:.4f}")
            print(f"Calculated over {self.total_samples} images")
            print('=' * 50)

            # 保存结果
            result_file = os.path.join(self.checkpoint_dir, 'uncertainty_results.txt')
            with open(result_file, 'w') as f:
                f.write(f"Average Uncertainty: {avg_uncertainty:.6f}\n")
                f.write(f"Average Uncertainty_al: {avg_uncertainty_al:.6f}\n")
                f.write(f"Number of Images: {self.total_samples}\n")
                f.write("\nPer-image uncertainties:\n")
                for i, unc in enumerate(self.uncertainty_list):
                    f.write(f"Image {i + 1}: {unc:.6f}\n")
        #         # 在评估结束后添加汇总可视化
        # if self.uncertainty_list and self.uncertainty_list_al:
        #     self._visualize_uncertainty_distribution()

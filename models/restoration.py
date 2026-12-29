import torch
import numpy as np
import utils
import os
import torch.nn.functional as F


def data_transform(X):
    return 2 * X - 1.0


def inverse_data_transform(X):
    return torch.clamp((X + 1.0) / 2.0, 0.0, 1.0)


class DiffusiveRestoration:
    def __init__(self, diffusion, args, config):
        super(DiffusiveRestoration, self).__init__()
        self.args = args
        self.config = config
        self.diffusion = diffusion

        self.diffusion.load_ddm_ckpt(args.resume, ema=False)
        # self.diffusion.load_ddm_ckpt(args.resume, ema=True)
        self.diffusion.model.eval()

    # def restore(self, test_loader):
    #     image_folder = os.path.join(self.args.image_folder, self.config.data.test_dataset)
    #     with torch.no_grad():
    #         for i, (x, y) in enumerate(test_loader):
    #             x_cond = x[:, :3, :, :].to(self.diffusion.device)
    #             b, c, h, w = x_cond.shape
    #             img_h_32 = int(32 * np.ceil(h / 32.0))
    #             img_w_32 = int(32 * np.ceil(w / 32.0))
    #             x_cond = F.pad(x_cond, (0, img_w_32 - w, 0, img_h_32 - h), 'reflect')
    #             x_output = self.diffusive_restoration(x_cond)
    #             x_output = x_output[:, :, :h, :w]
    #             # utils.logging.save_image(x_output, os.path.join(image_folder, f"{y[0]}.png"))
    #             # utils.logging.save_image(x_output, os.path.join(image_folder, f"{y[0]}.jpg"))
    #             filename=y[0]
    #             utils.logging.save_image(x_output, os.path.join(image_folder, filename))
    #             print(f"processing image {filename}")


    def restore(self, test_loader):
        # 创建保存根目录，以测试集名称区分
        image_folder = os.path.join(self.args.image_folder, self.config.data.test_dataset)
        os.makedirs(image_folder, exist_ok=True)

        with torch.no_grad():
            for i, (x, y) in enumerate(test_loader):
                x_cond = x[:, :3, :, :].to(self.diffusion.device)
                b, c, h, w = x_cond.shape
                img_h_32 = int(32 * np.ceil(h / 32.0))
                img_w_32 = int(32 * np.ceil(w / 32.0))
                x_cond_padded = F.pad(x_cond, (0, img_w_32 - w, 0, img_h_32 - h), 'reflect')

                # 调用模型，获取完整输出字典
                out_dict = self.diffusion.model(x_cond_padded)

                for idx in range(b):
                    image_name = y[idx]
                    # 为当前图像创建子文件夹
                    save_dir = os.path.join(image_folder, str(image_name))
                    os.makedirs(save_dir, exist_ok=True)

                    # 对每一个变量进行保存
                    for var_name, tensor in out_dict.items():
                        img_tensor = tensor[idx, :, :h, :w].cpu().clamp(0, 1)
                        # 文件命名：{image_name}_{var_name}.png
                        fname = f"{image_name}_{var_name}.png"
                        path = os.path.join(save_dir, fname)
                        utils.logging.save_image(img_tensor, path)

                    print(f"Processed and saved all maps for image {image_name}")

                # 如果只需首批，取消注释以下行
                # break


    # def diffusive_restoration(self, x_cond):
    #     x_output = self.diffusion.model(x_cond)
    #     return x_output["pred_x"]


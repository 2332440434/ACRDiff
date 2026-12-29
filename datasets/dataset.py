# import os
# import torch
# import torch.utils.data
# import PIL
# from PIL import Image
# import re
# from .data_augment import PairCompose, PairRandomCrop, PairToTensor


# class dataset:
#     def __init__(self, config):
#         self.config = config

#     def get_loaders(self):

#         train_dataset = PairedImageDataset(os.path.join(self.config.data.data_dir, self.config.data.train_dataset, 'raw'),
#                                           patch_size=self.config.data.patch_size,
#                                           filelist='{}_train.txt'.format(self.config.data.train_dataset))
#         val_dataset = PairedImageDataset(os.path.join(self.config.data.data_dir, self.config.data.val_dataset, 'raw'),
#                                         patch_size=self.config.data.patch_size,
#                                         filelist='{}_val.txt'.format(self.config.data.val_dataset), train=False)

#         train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=self.config.training.batch_size,
#                                                    shuffle=True, num_workers=self.config.data.num_workers,
#                                                    pin_memory=True)
#         val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=1, shuffle=False,
#                                                  num_workers=self.config.data.num_workers,
#                                                  pin_memory=True)

#         return train_loader, val_loader


# class PairedImageDataset(torch.utils.data.Dataset):
#     def __init__(self, dir, patch_size, filelist=None, train=True):
#         super().__init__()

#         self.dir = dir
#         self.train = train
#         self.file_list = filelist
#         self.train_list = os.path.join(dir, self.file_list)

#         # 如果文件列表不存在，自动创建
#         if not os.path.exists(self.train_list):
#             print(f"文件列表 {self.train_list} 不存在，正在自动创建...")
#             self._generate_file_list()

#         # 现在可以安全地打开文件列表
#         with open(self.train_list) as f:
#             contents = f.readlines()
#             input_names = [i.strip() for i in contents]
#             # 根据实际情况修改替换规则
#             gt_names = [i.strip().replace('raw', 'ref') for i in input_names]

#         self.input_names = input_names
#         self.gt_names = gt_names
#         self.patch_size = patch_size
#         if self.train:
#             self.transforms = PairCompose([
#                 PairRandomCrop(self.patch_size),
#                 PairToTensor()
#             ])
#         else:
#             self.transforms = PairCompose([
#                 PairToTensor()
#             ])

#     def _generate_file_list(self):
#         """自动生成文件列表"""
#         # 确保目录存在
#         os.makedirs(os.path.dirname(self.train_list), exist_ok=True)
        
#         # 获取目录中所有图像文件
#         image_extensions = ['.jpg', '.jpeg', '.png', '.bmp', '.tif']
#         all_files = os.listdir(self.dir)
#         image_files = [
#             f for f in all_files 
#             if os.path.splitext(f)[1].lower() in image_extensions
#         ]
        
#         # 写入文件列表
#         with open(self.train_list, 'w') as f:
#             for filename in image_files:
#                 f.write(f"{filename}\n")
        
#         print(f"已创建文件列表 {self.train_list}，包含 {len(image_files)} 个图像文件")
        
#     def get_images(self, index):
#         input_name = self.input_names[index].replace('\n', '')
#         gt_name = self.gt_names[index].replace('\n', '')
#         img_id = re.split('/', input_name)[-1][:-4]
#         input_img = Image.open(os.path.join(self.dir, input_name)) if self.dir else PIL.Image.open(input_name)
#         gt_img = Image.open(os.path.join(self.dir, gt_name)) if self.dir else PIL.Image.open(gt_name)

#         input_img, gt_img = self.transforms(input_img, gt_img)

#         return torch.cat([input_img, gt_img], dim=0), img_id

#     def __getitem__(self, index):
#         res = self.get_images(index)
#         return res

#     def __len__(self):
#         return len(self.input_names)

import os
import torch
import torch.utils.data
from PIL import Image
import re
from .data_augment import PairCompose, PairRandomCrop, PairToTensor

class dataset:
    def __init__(self, config):
        self.config = config

    def get_loaders(self):
        # 训练集：raw 作为输入，ref 作为参考
        train_dataset = PairedImageDataset(
            os.path.join(self.config.data.data_dir, self.config.data.train_dataset, 'raw'),
            patch_size=self.config.data.patch_size,
            filelist='{}_raw.txt'.format(self.config.data.train_dataset)
        )
        # 测试集：raw 作为输入，ref 作为参考
        test_dataset = PairedImageDataset(
            os.path.join(self.config.data.data_dir, self.config.data.test_dataset, 'raw'),
            patch_size=self.config.data.patch_size,
            filelist='{}_raw.txt'.format(self.config.data.test_dataset),
            train=False
        )

        train_loader = torch.utils.data.DataLoader(
            train_dataset,
            batch_size=self.config.training.batch_size,
            shuffle=True,
            num_workers=self.config.data.num_workers,
            pin_memory=True
        )
        test_loader = torch.utils.data.DataLoader(
            test_dataset,
            batch_size=1,
            shuffle=False,
            num_workers=self.config.data.num_workers,
            pin_memory=True
        )

        return train_loader, test_loader

class PairedImageDataset(torch.utils.data.Dataset):
    def __init__(self, dir, patch_size, filelist=None, train=True):
        super().__init__()
        self.dir = dir
        self.train = train
        self.file_list = filelist
        self.list_path = os.path.join(dir.replace('/raw', ''), self.file_list)

        # 自动生成文件列表
        if not os.path.exists(self.list_path):
            print(f"文件列表 {self.list_path} 不存在，正在自动创建...")
            self._generate_file_list()

        with open(self.list_path) as f:
            names = [i.strip() for i in f.readlines()]
        # 输入和参考文件名列表
        self.input_names = names
        self.gt_names = [n.replace('raw', 'ref') for n in names]
        self.patch_size = patch_size

        transforms = [PairToTensor()]
        if self.train:
            transforms.insert(0, PairRandomCrop(self.patch_size))
        self.transforms = PairCompose(transforms)

    def _generate_file_list(self):
        os.makedirs(os.path.dirname(self.list_path), exist_ok=True)
        image_exts = ['.jpg', '.jpeg', '.png', '.bmp', '.tif']
        base_dir = self.dir
        # 列出 raw 文件夹内容
        files = [f for f in os.listdir(base_dir) if os.path.splitext(f)[1].lower() in image_exts]
        with open(self.list_path, 'w') as f:
            for fn in files:
                f.write(fn + '\n')
        print(f"已创建文件列表 {self.list_path}，共 {len(files)} 张图像")

    def __getitem__(self, index):
        in_name = self.input_names[index]
        gt_name = self.gt_names[index]
        input_img = Image.open(os.path.join(self.dir, in_name))
        gt_img = Image.open(os.path.join(self.dir.replace('/raw', '/ref'), gt_name))
        input_img, gt_img = self.transforms(input_img, gt_img)
        img_id = re.split('/', in_name)[-1].rsplit('.', 1)[0]
        # return torch.cat([input_img, gt_img], dim=0), img_id
        return torch.cat([input_img, gt_img], dim=0), in_name

    def __len__(self):
        return len(self.input_names)
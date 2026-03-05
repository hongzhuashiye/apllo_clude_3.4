# utils/logger.py - 日志记录器
"""
使用TensorBoard记录训练过程
"""

import os
from torch.utils.tensorboard import SummaryWriter


class Logger:
    def __init__(self, log_dir):
        """
        初始化日志记录器
        log_dir: TensorBoard日志目录
        """
        self.log_dir = log_dir
        os.makedirs(log_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir)
        print(f"TensorBoard日志保存到: {log_dir}")
        print(f"使用命令查看: tensorboard --logdir={log_dir}")
    
    def log_scalar(self, tag, value, step):
        """记录标量"""
        self.writer.add_scalar(tag, value, step)
    
    def log_scalars(self, main_tag, tag_scalar_dict, step):
        """记录多个标量"""
        self.writer.add_scalars(main_tag, tag_scalar_dict, step)
    
    def close(self):
        """关闭writer"""
        self.writer.close()

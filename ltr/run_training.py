import os
# os.environ['CUDA_VISIBLE_DEVICES'] = "1"
import sys
import torch
import argparse
import importlib
import multiprocessing
import cv2 as cv
import torch.backends.cudnn
import time  # <--- 新增导入

env_path = os.path.join(os.path.dirname(__file__), '..')
if env_path not in sys.path:
    sys.path.append(env_path)

import ltr.admin.settings as ws_settings

# --- 新增：定义 Logger 类 ---
class Logger(object):
    def __init__(self, filename):
        self.terminal = sys.stdout
        self.log = open(filename, "a", encoding='utf-8')

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        # 兼容 python 3 flush 接口
        self.terminal.flush()
        self.log.flush()
# ---------------------------

def run_training(train_module, train_name, cudnn_benchmark=True):
    """Run a train scripts in train_settings.
    args:
        train_module: Name of module in the "train_settings/" folder.
        train_name: Name of the train settings file.
        cudnn_benchmark: Use cudnn benchmark or not (default is True).
    """

    # This is needed to avoid strange crashes related to opencv
    cv.setNumThreads(0)

    torch.backends.cudnn.benchmark = cudnn_benchmark

    print('Training:  {}  {}'.format(train_module, train_name))

    settings = ws_settings.Settings()
    settings.module_name = train_module
    settings.script_name = train_name
    settings.project_path = 'ltr/{}/{}'.format(train_module, 'AFter_RGBTL2')

    expr_module = importlib.import_module('ltr.train_settings.{}.{}'.format(train_module, train_name))
    expr_func = getattr(expr_module, 'run')

    expr_func(settings)

def main():
    parser = argparse.ArgumentParser(description='Run a train scripts in train_settings.')
    parser.add_argument('--train_module', type=str, default='tomp', help='Name of module in the "train_settings/" folder.')
    parser.add_argument('--train_name', type=str, default='tomp50_v1', help='Name of the train settings file.')
    parser.add_argument('--cudnn_benchmark', type=bool, default=True, help='Set cudnn benchmark on (1) or off (0) (default is on).')

    args = parser.parse_args()

    # --- 新增：设置日志记录 ---
    # 1. 定义日志目录
    log_dir = r"D:\AFter-main\work_dir\logs"
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    
    # 2. 生成带时间戳的日志文件名，避免覆盖
    timestamp = time.strftime("%Y%m%d_%H%M%S")
    log_file_name = f"{args.train_module}_{args.train_name}_{timestamp}.log"
    log_path = os.path.join(log_dir, log_file_name)

    # 3. 重定向 print 输出
    print(f"Logging to: {log_path}")
    sys.stdout = Logger(log_path)
    # 如果你也想捕获错误信息（traceback），可以取消下面这行的注释
    # sys.stderr = sys.stdout 
    # -------------------------

    run_training(args.train_module, args.train_name, args.cudnn_benchmark)


if __name__ == '__main__':
    multiprocessing.set_start_method('spawn', force=True)
    main()
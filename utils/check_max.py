import os
import numpy as np
import argparse
from tqdm import tqdm

def find_global_max(data_dir):
    npy_files = [f for f in os.listdir(data_dir) if f.endswith('.npy')]
    max_val = -float('inf')
    
    print(f"正在扫描 {len(npy_files)} 个文件...")
    
    for f in tqdm(npy_files):
        path = os.path.join(data_dir, f)
        try:
            data = np.load(path)
            current_max = data.max()
            if current_max > max_val:
                max_val = current_max
        except Exception as e:
            print(f"读取错误 {f}: {e}")
            
    print(f"\n统计完成！")
    print(f"全局最大值 (Global Max) 是: {max_val}")
    
    # 建议：如果最大值是 566，那就用 566。
    # 如果是 566.2 这种奇怪的小数，可以向上取整到 570 或 600。
    # 如果是 99999 这种离谱的数，说明有坏点，建议改用 99.9% 分位数。

if __name__ == "__main__":
    # 换成你存放原始 .npy 文件的路径
    data_dir = os.path.expanduser("~/kyl/tcfm/data_chengdu/valid")
    find_global_max(data_dir)
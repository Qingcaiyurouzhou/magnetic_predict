__author__ = 'gaozhifeng'
import numpy as np
import os
import cv2
from PIL import Image
import logging
import random
import re
from astropy.io import fits
from datetime import datetime
import glob
import math

logger = logging.getLogger(__name__)

# Define FITS data constants
FITS_MIN_VALUE = -5000
FITS_MAX_VALUE = 5000

class InputHandle:
    def __init__(self, datas, indices, input_param):
        self.name = input_param['name']
        self.input_data_type = input_param.get('input_data_type', 'float32')
        self.minibatch_size = input_param['minibatch_size']
        self.image_width = input_param['image_width']
        self.channel = input_param['channel']
        self.datas = datas
        self.indices = indices
        self.current_position = 0
        self.current_batch_indices = []
        self.current_input_length = input_param['seq_length']
        self.interval = 1
        # Store metadata (e.g., AR number, start time) for the sequences in the most recent batch
        self.last_batch_meta = []

    def total(self):
        return len(self.indices)

    def begin(self, do_shuffle=True):
        logger.info("Initialization for read data ")
        if do_shuffle:
            random.shuffle(self.indices)
        self.current_position = 0
        self.current_batch_indices = self.indices[self.current_position:self.current_position + self.minibatch_size]

    def next(self):
        self.current_position += self.minibatch_size
        if self.no_batch_left():
            return None
        self.current_batch_indices = self.indices[self.current_position:self.current_position + self.minibatch_size]

    def no_batch_left(self):
        if self.current_position + self.minibatch_size > self.total():
            return True
        else:
            return False

    def get_batch(self):
        if self.no_batch_left():
            return None
        
        # 找出所有长度符合要求的序列
        valid_indices = []
        invalid_indices = []
        
        for batch_ind in self.current_batch_indices:
            meta = batch_ind if isinstance(batch_ind, dict) else {'start_index': batch_ind}
            begin = meta['start_index']
            end = begin + self.current_input_length * self.interval
            data_slice = self.datas[begin:end:self.interval]
            
            # 检查data_slice的类型，确保它是numpy数组
            if isinstance(data_slice, list):
                data_slice = np.array(data_slice)
            
            # 只保留长度满足要求的序列
            actual_length = len(data_slice)
            if actual_length >= self.current_input_length:
                # 检查是否包含NaN或无穷大值
                has_nan_inf = np.isnan(data_slice).any() or np.isinf(data_slice).any()
                
                # 尝试修复NaN/Inf值
                if has_nan_inf:
                    # 记录原始问题序列
                    invalid_indices.append(batch_ind)
                    
                    # 尝试修复数据 - 将NaN/Inf替换为有效值
                    fixed_data = np.nan_to_num(data_slice, nan=0.0, posinf=5000, neginf=-5000)
                    
                    # 检查修复后的数据是否仍然有问题
                    if not np.isnan(fixed_data).any() and not np.isinf(fixed_data).any():
                        # 数据已修复，可以使用
                        self.datas[begin:end:self.interval] = fixed_data
                        valid_indices.append(batch_ind)
                        logger.info(f"Fixed sequence at index {batch_ind} with NaN/Inf values")
                    else:
                        logger.warning(f"Skipping sequence at index {batch_ind} due to unfixable NaN or Inf values")
                else:
                    valid_indices.append(batch_ind)
            else:
                invalid_indices.append(batch_ind)
                logger.warning(f"Skipping sequence at index {batch_ind} (has only {actual_length} frames instead of {self.current_input_length})")
        
        # 如果没有有效序列，尝试获取下一批
        
        # 在继续之前，确保valid_indices中的元素都是包含元数据的dict
        valid_indices = [vi if isinstance(vi, dict) else {'start_index': vi} for vi in valid_indices]
        if len(valid_indices) == 0:
            logger.warning(f"No valid sequences found in current batch. Skipping batch.")
            self.current_position += self.minibatch_size
            if self.no_batch_left():
                logger.warning("No more batches left and no valid sequences found.")
                return None
            else:
                # 递归调用以获取下一批
                return self.get_batch()
        
        # 确保批次大小符合预期 - 填充或截断
        if len(valid_indices) < self.minibatch_size:
            # 如果有效序列不足，通过重复现有序列来填充
            logger.info(f"Padding batch from {len(valid_indices)} to {self.minibatch_size} sequences")
            repeat_factor = int(np.ceil(self.minibatch_size / len(valid_indices)))
            valid_indices = (valid_indices * repeat_factor)[:self.minibatch_size]
        elif len(valid_indices) > self.minibatch_size:
            # 如果有效序列过多，只使用前minibatch_size个
            logger.info(f"Trimming batch from {len(valid_indices)} to {self.minibatch_size} sequences")
            valid_indices = valid_indices[:self.minibatch_size]
        
        # 使用有效序列创建batch
        batch_size = len(valid_indices)
        input_batch = np.zeros(
            (batch_size, self.current_input_length, self.image_width, self.image_width, self.channel)).astype(
            self.input_data_type)
        
        for i, meta in enumerate(valid_indices):
            begin = meta['start_index']
            
            end = begin + self.current_input_length * self.interval
            data_slice = self.datas[begin:end:self.interval]
            
            # 检查data_slice的类型，确保它是numpy数组
            if isinstance(data_slice, list):
                data_slice = np.array(data_slice)
            
            # 确保数据在合理范围内
            data_slice = np.clip(data_slice, FITS_MIN_VALUE, FITS_MAX_VALUE)
            
            # 检查并替换NaN和无穷大值
            if np.isnan(data_slice).any() or np.isinf(data_slice).any():
                logger.warning(f"Fixing NaN or Inf values in sequence at index {begin}")
                data_slice = np.nan_to_num(data_slice, nan=0.0, posinf=FITS_MAX_VALUE, neginf=FITS_MIN_VALUE)
            
            # 所有序列都应该满足长度要求
            input_batch[i, :self.current_input_length, :, :, :] = data_slice
            
            # Note: No normalization is done since we want to keep the original data range
            # The FITS data can have values in the thousands (positive and negative)
        
        # 更新位置指针
        self.current_position += self.minibatch_size
        
        # Store metadata list for external modules
        self.last_batch_meta = valid_indices
        input_batch = input_batch.astype(self.input_data_type)
        return input_batch

    def print_stat(self):
        logger.info("Iterator Name: " + self.name)
        logger.info("    current_position: " + str(self.current_position))
        logger.info("    Minibatch Size: " + str(self.minibatch_size))
        logger.info("    total Size: " + str(self.total()))
        logger.info("    current_input_length: " + str(self.current_input_length))
        logger.info("    Input Data Type: " + str(self.input_data_type))

class DataProcess:
    def __init__(self, input_param):
        self.input_param = input_param
        self.paths = input_param['paths']
        self.image_width = input_param['image_width']
        self.seq_len = input_param['seq_length']

    def load_data(self, paths, mode='train'):
        data_dir = paths[0]

        # Define FITS file pattern
        pattern = r'hmi\.sharp_cea_720s\.(\d+)\.(\d{8}_\d{6})_TAI\.(B[rpt])\.fits'
        
        # 输出当前的时间和模式，便于调试
        print(f"\n[DEBUG] Loading data at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')} in {mode} mode")
        
        # Collect all FITS files
        _path = data_dir
        print('load data...', _path)
        fits_files = sorted(glob.glob(os.path.join(_path, '*.fits')))
        print('total fits files:', len(fits_files))
        
        # Group files by AR number and timestamp
        # Structure: ar_data[ar_num][timestamp] = {'Br': file_path, 'Bp': file_path, 'Bt': file_path}
        ar_data = {}
        
        for file_path in fits_files:
            filename = os.path.basename(file_path)
            match = re.match(pattern, filename)
            if not match:
                continue
                
            ar_num, timestamp, comp_type = match.groups()
            
            # Initialize nested dictionaries if they don't exist
            if ar_num not in ar_data:
                ar_data[ar_num] = {}
            if timestamp not in ar_data[ar_num]:
                ar_data[ar_num][timestamp] = {}
                
            ar_data[ar_num][timestamp][comp_type] = file_path
        
        # 输出所有活动区的帧数量
        print("\n--- 所有活动区的帧数 ---")
        for ar_num in ar_data.keys():
            num_frames = len(ar_data[ar_num])
            print(f"AR {ar_num}: {num_frames} frames")
            
        # 先处理所有活动区的数据，构建序列
        frames_np = []
        frames_metadata = []
        
        # 记录每个活动区的帧数量
        ar_frame_counts = {ar_num: 0 for ar_num in ar_data.keys()}
        
        for ar_num in ar_data.keys():
            # Sort timestamps for this AR
            timestamps = sorted(ar_data[ar_num].keys())
            print(f"\n[DEBUG] Processing AR {ar_num} with {len(timestamps)} timestamps")
            
            for i, timestamp in enumerate(timestamps):
                # Check if all three components exist
                if 'Br' not in ar_data[ar_num][timestamp] or \
                   'Bp' not in ar_data[ar_num][timestamp] or \
                   'Bt' not in ar_data[ar_num][timestamp]:
                    continue
                    
                # Load all three components and combine into a single 3-channel array
                try:
                    br_data = fits.open(ar_data[ar_num][timestamp]['Br'])[1].data
                    bp_data = fits.open(ar_data[ar_num][timestamp]['Bp'])[1].data
                    bt_data = fits.open(ar_data[ar_num][timestamp]['Bt'])[1].data
                    
                    # Check for consistent shapes
                    if br_data.shape != bp_data.shape or br_data.shape != bt_data.shape:
                        continue
                        
                    # Resize if needed
                    if br_data.shape[0] != self.image_width or br_data.shape[1] != self.image_width:
                        br_data = cv2.resize(br_data, (self.image_width, self.image_width))
                        bp_data = cv2.resize(bp_data, (self.image_width, self.image_width))
                        bt_data = cv2.resize(bt_data, (self.image_width, self.image_width))
                    
                    # Derive mask path for Br component
                    mask_path = ar_data[ar_num][timestamp]['Br'].replace('jsoc_2023_data', '2023_jpg_mask_Br').replace('Br.fits', 'Br.jpg')
                    mask_data = None
                    try:
                        if os.path.exists(mask_path):
                            mask_img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                            if mask_img is not None:
                                if mask_img.shape != br_data.shape:
                                    mask_img = cv2.resize(mask_img, (self.image_width, self.image_width))
                                mask_data = mask_img.astype(np.float32)
                            else:
                                print(f"[WARN] Failed to read mask image {mask_path}")
                    except Exception as me:
                        print(f"[WARN] Error loading mask {mask_path}: {me}")
                    if mask_data is None:
                        # use zero mask if missing
                        mask_data = np.zeros_like(br_data, dtype=np.float32)
                    # Stack components into 4-channel array [width, height, 4]
                    combined_data = np.stack([br_data, bp_data, bt_data, mask_data], axis=2).astype(np.float32)
                    
                    # Store data and metadata
                    frames_np.append(combined_data)
                    frames_metadata.append({
                        'ar_num': ar_num,
                        'timestamp': timestamp,
                        'datetime': datetime.strptime(timestamp, '%Y%m%d_%H%M%S')
                    })
                    
                    # 更新该活动区的帧计数
                    ar_frame_counts[ar_num] += 1
                    
                except Exception as e:
                    print(f"Error processing {ar_num} {timestamp}: {e}")
                    continue
        
        print(f"Loaded {len(frames_np)} valid 3-channel FITS frames")
        
        # 输出每个活动区的有效帧数
        print("\n--- 每个活动区的有效帧数 ---")
        for ar_num, count in ar_frame_counts.items():
            print(f"AR {ar_num}: {count} valid frames")
        
        # 构建序列
        all_sequences = []
        print(f"Checking sequences from {len(frames_metadata)} frames...")
        
        # Group frames by AR number for easier sequence checking
        ar_frames = {}
        for i, metadata in enumerate(frames_metadata):
            ar_num = metadata['ar_num']
            if ar_num not in ar_frames:
                ar_frames[ar_num] = []
            ar_frames[ar_num].append((i, metadata['datetime']))
        
        # For each AR number, find valid sequences
        for ar_num, frame_indices in ar_frames.items():
            if len(frame_indices) < self.seq_len:
                continue
                
            # Sort by timestamp to ensure correct order
            frame_indices.sort(key=lambda x: x[1])
            
            # 输出当前活动区的所有帧时间戳
            frame_times = [x[1].strftime('%Y-%m-%d %H:%M:%S') for x in frame_indices]
            print(f"AR {ar_num} timestamps: {frame_times}")
                        # Check each potential sequence start
            for i in range(len(frame_indices) - self.seq_len + 1):
                # Extract a potential sequence of required length
                seq_indices = [frame_indices[i+j][0] for j in range(self.seq_len)]
                seq_times = [frame_indices[i+j][1] for j in range(self.seq_len)]
                
                # Check time continuity (no more than max_interval hours between consecutive frames)
                max_interval = 5  # hours
                valid_sequence = True
                for j in range(1, self.seq_len):
                    time_diff = (seq_times[j] - seq_times[j-1]).total_seconds() / 3600
                    if time_diff > max_interval:
                        valid_sequence = False
                        break
                
                if valid_sequence:
                    # 确保所有帧都可用，不需要填充
                    all_frames_available = True
                    for idx in seq_indices:
                        if idx >= len(frames_np):
                            all_frames_available = False
                            break
                    
                    if all_frames_available:
                        # 存储序列的起始索引和活动区编号
                        all_sequences.append({
                            'start_index': seq_indices[0],
                            'ar_num': ar_num,
                            'start_time': seq_times[0]
                        })
        
        # 输出有效序列总数
        print(f"Found {len(all_sequences)} valid sequences in total")
        
        # 现在按活动区划分训练集和测试集
        all_ar_nums = sorted(list(ar_data.keys()))
        train_ar_nums = set(all_ar_nums[:int(len(all_ar_nums) * 0.8)])
        test_ar_nums = set(all_ar_nums[int(len(all_ar_nums) * 0.8):])
        
        # 根据当前模式选择相应的序列
        indices = []
        for seq in all_sequences:
            if mode == 'train' and seq['ar_num'] in train_ar_nums:
                indices.append(seq)
            elif mode == 'test' and seq['ar_num'] in test_ar_nums:
                indices.append(seq)
                
        # 输出选定的序列数量
        if mode == 'train':
            print(f"Selected {len(indices)} sequences for training")
        else:
            print(f"Selected {len(indices)} sequences for testing")
        
        return frames_np, indices

    def get_train_input_handle(self):
        train_data, train_indices = self.load_data(self.paths, mode='train')
        return InputHandle(train_data, train_indices, self.input_param)

    def get_test_input_handle(self):
        test_data, test_indices = self.load_data(self.paths, mode='test')
        return InputHandle(test_data, test_indices, self.input_param)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_dir", type=str)
    parser.add_argument("output_dir", type=str)
    args = parser.parse_args()

    partition_names = ['train', 'test']
    partition_fnames = partition_data(args.input_dir)


if __name__ == '__main__':
    main()

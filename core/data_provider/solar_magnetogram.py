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
import argparse

logger = logging.getLogger(__name__)

# Define FITS data constants
FITS_MIN_VALUE = -5000
FITS_MAX_VALUE = 5000

class InputHandle:
    def __init__(self, datas, indices, input_param, headers=None):
        self.name = input_param['name']
        self.input_data_type = input_param.get('input_data_type', 'float32')
        self.minibatch_size = input_param['minibatch_size']
        self.image_width = input_param['image_width']
        self.channel = input_param['channel']
        self.datas = datas
        self.indices = indices
        self.headers = headers if headers is not None else []  # FITS headers for each frame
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

    def get_batch_headers(self):
        """Get FITS headers for the current batch sequences."""
        batch_headers = []
        for meta in self.last_batch_meta:
            begin = meta['start_index']
            end = begin + self.current_input_length * self.interval
            seq_headers = self.headers[begin:end:self.interval] if self.headers else []
            batch_headers.append(seq_headers)
        return batch_headers

    def print_stat(self):
        logger.info("Iterator Name: " + self.name)
        logger.info("    current_position: " + str(self.current_position))
        logger.info("    Minibatch Size: " + str(self.minibatch_size))
        logger.info("    total Size: " + str(self.total()))
        logger.info("    current_input_length: " + str(self.current_input_length))
        logger.info("    Input Data Type: " + str(self.input_data_type))


class SplitTestInputHandle:
    """用于处理物理分割后的测试数据（AR_xxx/seq_xxx/{input,gt}结构）。
    
    支持懒加载模式：如果传入seq_paths而不是datas，则按需加载序列。
    """
    def __init__(self, datas, indices, input_param, headers=None, seq_paths=None, data_processor=None):
        self.datas = datas  # [N, T, H, W, C] 或 None（懒加载模式）
        self.indices = indices
        self.headers = headers if headers is not None else []
        self.seq_paths = seq_paths  # 懒加载模式：序列目录路径列表
        self.data_processor = data_processor  # 懒加载模式：用于加载序列的DataProcess实例
        self.current_position = 0
        self.current_batch_indices = []
        # 兼容不同的参数名
        self.current_input_length = input_param.get('input_length', input_param.get('seq_length', 24))
        self.batch_size = input_param.get('batch_size', input_param.get('minibatch_size', 1))
        self.minibatch_size = self.batch_size  # 兼容性
        self.seq_length = self.current_input_length
        self.name = input_param.get('name', 'split_test')
        self.order = []
        self.last_batch_meta = []

    def total(self):
        return len(self.indices)

    def begin(self, do_shuffle=True):
        logger.info("Initialization for split test data ")
        self.order = list(range(self.total()))
        if do_shuffle:
            random.shuffle(self.order)
        self.current_position = 0

    def next(self):
        self.current_position += self.minibatch_size

    def no_batch_left(self):
        return self.current_position >= self.total()

    def get_batch(self):
        if self.no_batch_left():
            return None

        end_pos = min(self.current_position + self.batch_size, self.total())
        batch_indices = self.order[self.current_position:end_pos]
        self.current_batch_indices = batch_indices

        if len(batch_indices) == 0:
            return None

        # 不足一个batch时，重复填充
        if len(batch_indices) < self.batch_size:
            logger.info(f"Padding split-test batch from {len(batch_indices)} to {self.batch_size} sequences")
            repeat_factor = int(np.ceil(self.batch_size / len(batch_indices)))
            batch_indices = (batch_indices * repeat_factor)[:self.batch_size]

        meta_batch = []
        batch_data = []
        
        for seq_idx in batch_indices:
            # 懒加载模式：按需加载序列
            if self.seq_paths is not None and self.data_processor is not None:
                seq_path = self.seq_paths[seq_idx]
                seq, seq_headers = self.data_processor._load_split_sequence(seq_path)
                if seq is None:
                    print(f"[ERROR] Failed to load sequence {seq_path}, using zero data")
                    seq = np.zeros((self.data_processor.seq_len, 
                                   self.data_processor.image_width,
                                   self.data_processor.image_width, 4), dtype=np.float32)
                    seq_headers = []
                # 更新headers
                if seq_idx < len(self.headers):
                    self.headers[seq_idx] = seq_headers
                else:
                    while len(self.headers) <= seq_idx:
                        self.headers.append([])
                    self.headers[seq_idx] = seq_headers
                # 更新meta中的headers
                if seq_idx < len(self.indices):
                    self.indices[seq_idx]['headers'] = seq_headers
            else:
                # 原有模式：从预加载的数据中获取
                seq = self.datas[seq_idx]

            # clip 到合理范围，并修复 NaN/Inf
            seq = np.clip(seq, FITS_MIN_VALUE, FITS_MAX_VALUE)
            if np.isnan(seq).any() or np.isinf(seq).any():
                logger.warning(f"Fixing NaN/Inf values in split-test sequence {seq_idx}")
                seq = np.nan_to_num(seq, nan=0.0, posinf=FITS_MAX_VALUE, neginf=FITS_MIN_VALUE)

            batch_data.append(seq)
            meta_batch.append(self.indices[seq_idx])

        self.last_batch_meta = meta_batch
        batch_array = np.stack(batch_data, axis=0).astype(np.float32)
        return batch_array

    def get_batch_headers(self):
        """Get FITS headers for the current batch sequences."""
        batch_headers = []
        for i, meta in enumerate(self.last_batch_meta):
            seq_headers = meta.get('headers', [])
            batch_headers.append(seq_headers)
        return batch_headers

    def print_stat(self):
        logger.info("Iterator Name (split test): " + self.name)
        logger.info("    current_position: " + str(self.current_position))
        logger.info("    Minibatch Size: " + str(self.minibatch_size))
        logger.info("    total Size: " + str(self.total()))
        logger.info("    seq_length: " + str(self.seq_length))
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
                    br_fits = fits.open(ar_data[ar_num][timestamp]['Br'])
                    br_data = br_fits[1].data
                    br_header = br_fits[1].header.copy()  # 保存Br的header（包含WCS和时间信息）
                    br_fits.close()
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

                    # Zero-out magnetic field values in the range [-300, 300]
                    # threshold_min, threshold_max = -300, 300
                    # br_mask = (br_data >= threshold_min) & (br_data <= threshold_max)
                    # bp_mask = (bp_data >= threshold_min) & (bp_data <= threshold_max)
                    # bt_mask = (bt_data >= threshold_min) & (bt_data <= threshold_max)
                    # br_data[br_mask] = 0
                    # bp_data[bp_mask] = 0
                    # bt_data[bt_mask] = 0
                    
                    # Derive mask path for Br component
                    mask_path = ar_data[ar_num][timestamp]['Br'].replace('_data', '_data_mask').replace('Br.fits', 'Br.jpg')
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
                    
                    # Store data, metadata, and header
                    frames_np.append(combined_data)
                    frames_metadata.append({
                        'ar_num': ar_num,
                        'timestamp': timestamp,
                        'datetime': datetime.strptime(timestamp, '%Y%m%d_%H%M%S'),
                        'header': br_header  # 保存完整的FITS header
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
        
        # 提取headers列表
        headers_list = [meta.get('header', None) for meta in frames_metadata]
        
        return frames_np, indices, headers_list

    def _is_split_test_root(self, data_dir):
        """检测 data_dir 是否为物理分割后的测试根目录: root/单元/seq_xxx/{input,gt}."""
        if not os.path.isdir(data_dir):
            return False
        try:
            for unit_name in os.listdir(data_dir):
                unit_dir = os.path.join(data_dir, unit_name)
                if not os.path.isdir(unit_dir):
                    continue
                for seq_name in os.listdir(unit_dir):
                    seq_dir = os.path.join(unit_dir, seq_name)
                    if not os.path.isdir(seq_dir):
                        continue
                    if not seq_name.startswith('seq'):
                        continue
                    input_dir = os.path.join(seq_dir, 'input')
                    gt_dir = os.path.join(seq_dir, 'gt')
                    if os.path.isdir(input_dir) and os.path.isdir(gt_dir):
                        return True
        except Exception as e:
            print(f"[WARN] Error while checking split test root {data_dir}: {e}")
        return False

    def _load_split_sequence(self, seq_dir):
        """从单个 seq_xxx 目录读取一个完整序列 (input+gt)，返回数据和headers。"""
        image_w = self.image_width

        # 收集 frameXX 的 Br 路径，支持 input/ 和 gt/ 两个子目录
        frame_map = {}
        for sub in ['input', 'gt']:
            sub_dir = os.path.join(seq_dir, sub)
            if not os.path.isdir(sub_dir):
                continue
            br_files = glob.glob(os.path.join(sub_dir, 'frame*_Br.fits'))
            for br_path in br_files:
                filename = os.path.basename(br_path)
                m = re.match(r'frame(\d+)_Br\.fits', filename)
                if not m:
                    continue
                frame_no = int(m.group(1))
                frame_map[frame_no] = br_path

        if not frame_map:
            print(f"[WARN] No frames found in split sequence dir {seq_dir}")
            return None, None

        frame_nos = sorted(frame_map.keys())
        # 统一处理帧数：超过 self.seq_len 的只取前 self.seq_len，不足则发出警告
        if len(frame_nos) > self.seq_len:
            # 训练/测试都只用前 self.seq_len 帧，其余帧忽略
            print(f"[INFO] Sequence {seq_dir} has {len(frame_nos)} frames, using first {self.seq_len} frames")
        elif len(frame_nos) < self.seq_len:
            print(f"[WARN] Sequence {seq_dir} has only {len(frame_nos)} frames, expected {self.seq_len}")

        seq_len = min(len(frame_nos), self.seq_len)
        frames = []
        headers = []
        for frame_no in frame_nos[:seq_len]:
            br_path = frame_map[frame_no]
            base_dir = os.path.dirname(br_path)
            base_name = f"frame{frame_no:02d}"
            try:
                br_fits = fits.open(br_path)
                br_data = br_fits[1].data
                br_header = br_fits[1].header.copy()  # 保存header
                br_fits.close()
                headers.append(br_header)
                bp_path = os.path.join(base_dir, f"{base_name}_Bp.fits")
                bt_path = os.path.join(base_dir, f"{base_name}_Bt.fits")

                if not os.path.exists(bp_path) or not os.path.exists(bt_path):
                    print(f"[WARN] Missing Bp/Bt for frame {frame_no} in {seq_dir}")
                    return None, None

                bp_data = fits.open(bp_path)[1].data
                bt_data = fits.open(bt_path)[1].data

                # Resize if needed
                if br_data.shape[0] != image_w or br_data.shape[1] != image_w:
                    br_data = cv2.resize(br_data, (image_w, image_w))
                    bp_data = cv2.resize(bp_data, (image_w, image_w))
                    bt_data = cv2.resize(bt_data, (image_w, image_w))

                mask_path = os.path.join(base_dir, f"{base_name}_mask.jpg")
                mask_data = None
                try:
                    if os.path.exists(mask_path):
                        mask_img = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
                        if mask_img is not None:
                            if mask_img.shape != br_data.shape:
                                mask_img = cv2.resize(mask_img, (image_w, image_w))
                            mask_data = mask_img.astype(np.float32)
                        else:
                            print(f"[WARN] Failed to read mask image {mask_path}")
                except Exception as me:
                    print(f"[WARN] Error loading mask {mask_path}: {me}")
                if mask_data is None:
                    mask_data = np.zeros_like(br_data, dtype=np.float32)

                combined = np.stack([br_data, bp_data, bt_data, mask_data], axis=2).astype(np.float32)
                frames.append(combined)
            except Exception as e:
                print(f"[WARN] Error loading frame {frame_no} in {seq_dir}: {e}")
                return None, None

        return np.stack(frames, axis=0), headers

    def load_split_test_data(self, data_dir, lazy_load=True):
        """从物理分割后的测试根目录读取所有序列。

        目录结构示例：
            data_dir/
              AR_12345/              # 测试单元（可以是AR号或自定义名字）
                seq_000/
                  input/
                    frame01_Br.fits, frame01_Bp.fits, frame01_Bt.fits, frame01_mask.jpg
                    ...
                  gt/
                    frame13_Br.fits, ...

        Args:
            data_dir: 数据根目录
            lazy_load: 是否使用懒加载模式（默认True）。懒加载模式下只记录路径，不立即加载数据。
        """
        print(f"[DEBUG] Using physically split test data from {data_dir} (lazy_load={lazy_load})")
        sequences = []
        seq_paths = []  # 懒加载模式：存储序列目录路径
        indices = []

        stride_per_ar = 1

        for unit_name in sorted(os.listdir(data_dir)):
            unit_dir = os.path.join(data_dir, unit_name)
            if not os.path.isdir(unit_dir):
                continue

            per_unit = []

            for seq_name in sorted(os.listdir(unit_dir)):
                seq_dir = os.path.join(unit_dir, seq_name)
                if not os.path.isdir(seq_dir):
                    continue
                if not seq_name.startswith('seq'):
                    continue

                if lazy_load:
                    # 懒加载模式：只记录路径和元数据，不加载实际数据
                    seq_array = None
                    seq_headers = []  # 懒加载模式下headers也延迟加载
                else:
                    # 立即加载模式
                    seq_array, seq_headers = self._load_split_sequence(seq_dir)
                    if seq_array is None:
                        continue

                try:
                    seq_idx = int(seq_name.split('seq_')[-1])
                except Exception:
                    seq_idx = len(per_unit)

                if unit_name.startswith('AR_'):
                    ar_num = unit_name.split('AR_')[-1]
                else:
                    ar_num = unit_name

                meta = {
                    'start_index': 0,
                    'ar_num': ar_num,
                    'start_time': 'NA',
                    'unit': unit_name,
                    'seq_name': seq_name,
                    'headers': seq_headers,  # 懒加载模式下为空列表
                }

                per_unit.append((seq_idx, seq_dir, seq_array, meta))

            if not per_unit:
                continue

            per_unit.sort(key=lambda x: x[0])

            for i, (_, seq_dir, seq_array, meta) in enumerate(per_unit):
                if i % stride_per_ar != 0:
                    continue
                if lazy_load:
                    seq_paths.append(seq_dir)
                else:
                    sequences.append(seq_array)
                indices.append(meta)

        if lazy_load:
            if not seq_paths:
                print(f"[WARN] No split test sequences found under {data_dir}")
                return None, [], [], seq_paths
            print(f"Found {len(seq_paths)} split test sequences from {data_dir} (lazy load mode)")
            # 懒加载模式：返回None作为datas，返回seq_paths
            all_headers = [[] for _ in indices]  # 占位符，实际加载时填充
            return None, indices, all_headers, seq_paths
        else:
            if not sequences:
                print(f"[WARN] No split test sequences found under {data_dir}")
                return [], [], [], []
            datas = np.stack(sequences, axis=0).astype(np.float32)
            print(f"Loaded {datas.shape[0]} split test sequences from {data_dir}")
            # 提取所有序列的headers
            all_headers = [meta.get('headers', []) for meta in indices]
            return datas, indices, all_headers, []

    def get_train_input_handle(self, lazy_load=False):
        data_dir = self.paths[0]
        # 如果检测到是物理分割后的目录 (AR_xxx/seq_xxx/{input,gt})，则走新的 SplitTestInputHandle
        if self._is_split_test_root(data_dir):
            train_data, train_indices, train_headers, seq_paths = self.load_split_test_data(data_dir, lazy_load=lazy_load)
            if lazy_load:
                return SplitTestInputHandle(train_data, train_indices, self.input_param, 
                                           headers=train_headers, seq_paths=seq_paths, data_processor=self)
            else:
                return SplitTestInputHandle(train_data, train_indices, self.input_param, headers=train_headers)
        # 否则保持原有按AR划分的数据加载方式
        train_data, train_indices, train_headers = self.load_data(self.paths, mode='train')
        return InputHandle(train_data, train_indices, self.input_param, headers=train_headers)

    def get_test_input_handle(self, lazy_load=True):
        data_dir = self.paths[0]
        # 如果检测到是物理分割后的目录 (AR_xxx/seq_xxx/{input,gt})，则走新的 SplitTestInputHandle
        if self._is_split_test_root(data_dir):
            test_data, test_indices, test_headers, seq_paths = self.load_split_test_data(data_dir, lazy_load=lazy_load)
            if lazy_load:
                # 懒加载模式：传入seq_paths和self引用
                return SplitTestInputHandle(test_data, test_indices, self.input_param, 
                                           headers=test_headers, seq_paths=seq_paths, data_processor=self)
            else:
                return SplitTestInputHandle(test_data, test_indices, self.input_param, headers=test_headers)
        # 否则保持原有按AR划分的数据加载方式
        test_data, test_indices, test_headers = self.load_data(self.paths, mode='test')
        return InputHandle(test_data, test_indices, self.input_param, headers=test_headers)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_dir", type=str)
    parser.add_argument("output_dir", type=str)
    args = parser.parse_args()

    partition_names = ['train', 'test']
    partition_fnames = partition_data(args.input_dir)


if __name__ == '__main__':
    main()

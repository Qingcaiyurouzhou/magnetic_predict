import os.path
import datetime
import cv2
import numpy as np
from skimage.metrics import structural_similarity as compare_ssim
from core.utils import metrics
from core.utils import preprocess
from astropy.io import fits
import re

# 定义各通道（Br,Bp,Bt）的范围常量，用于可视化
FITS_MIN_VALUES = np.array([-5000, -1000, -3000], dtype=np.float32)
FITS_MAX_VALUES = np.array([ 5000,  1000,  3000], dtype=np.float32)
FITS_RANGE_VALUES = FITS_MAX_VALUES - FITS_MIN_VALUES

# 旧单通道常量（兼容）
FITS_MIN_VALUE = -5000
FITS_MAX_VALUE = 5000
FITS_RANGE = FITS_MAX_VALUE - FITS_MIN_VALUE


def train(model, ims, real_input_flag, configs, itr):
    cost = model.train(ims, real_input_flag)
    if configs.reverse_input:
        ims_rev = np.flip(ims, axis=1).copy()
        cost += model.train(ims_rev, real_input_flag)
        cost = cost / 2

    if itr % configs.display_interval == 0:
        print(datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'itr: ' + str(itr))
        print('training loss: ' + str(cost))


def test(model, test_input_handle, configs, itr):
    #print(datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S'), 'itr: ' + str(itr))
    test_input_handle.begin(do_shuffle=False)
    res_path = os.path.join(configs.gen_frm_dir, str(itr))
    if not os.path.exists(res_path):
        os.mkdir(res_path)
    avg_mse = 0
    batch_id = 0
    img_mse, ssim = [], []
    
    # 计算输出长度（预测帧数）
    output_length = configs.total_length - configs.input_length  # 24 - 12 = 12
    
    for i in range(output_length):
        img_mse.append(0)
        ssim.append(0)

    real_input_flag = np.zeros(
        (configs.batch_size,
         configs.input_length,
         configs.img_width // configs.patch_size,
         configs.img_width // configs.patch_size,
         configs.patch_size ** 2 * configs.img_channel))

    while not test_input_handle.no_batch_left():
        batch_id = batch_id + 1
        test_ims = test_input_handle.get_batch()
        # 打印本批次每个序列的活动区编号和起始时间
        meta_list = getattr(test_input_handle, 'last_batch_meta', [])
        for meta in meta_list:
            ar = meta.get('ar_num', 'NA')
            start_time = meta.get('start_time', 'NA')
            #print(f"Testing sequence AR {ar} starting {start_time}")
        test_dat = preprocess.reshape_patch(test_ims, configs.patch_size)

        img_gen = model.test(test_dat, real_input_flag)
        
        # 调试信息：打印img_gen的形状
        #print(f"img_gen shape: {img_gen.shape}")
        
        img_gen = preprocess.reshape_patch_back(img_gen, configs.patch_size)
        
        # 获取模型实际输出的总帧数
        total_gen_frames = img_gen.shape[1]
        
        # 预测帧从输入长度开始（索引从configs.input_length到结束）
        # 预测帧区间应为 [input_length, total_length) 共 output_length 帧
        pred_frames = img_gen[:, configs.input_length:configs.total_length, :, :, :]
        
        # 真实未来帧
        gt_frames = test_ims[:, configs.input_length:configs.total_length, :, :, :]
        
        # 实际输出长度
        actual_output_length = pred_frames.shape[1]
        #print(f"Actual output length: {actual_output_length}, Expected: {output_length}")

        # MSE per frame
        for i in range(actual_output_length):
            x = gt_frames[:, i, :, :, :]   # 真实帧 gt13, gt14, ..., gt24
            gx = pred_frames[:, i, :, :, :] # 预测帧 pd13, pd14, ..., pd24
            
            # 确保数据在有效范围内
            gx = np.maximum(gx, FITS_MIN_VALUE)
            gx = np.minimum(gx, FITS_MAX_VALUE)
            
            mse = np.square(x - gx).sum()
            if i < len(img_mse):
                img_mse[i] += mse
            avg_mse += mse
            
            # 归一化用于计算指标
            real_frm_norm = (x - FITS_MIN_VALUE) / FITS_RANGE
            pred_frm_norm = (gx - FITS_MIN_VALUE) / FITS_RANGE
            
            # 转换为uint8
            real_frm = np.uint8(real_frm_norm * 255)
            pred_frm = np.uint8(pred_frm_norm * 255)
            

            for b in range(configs.batch_size):
                try:
                    score, _ = compare_ssim(pred_frm[b], real_frm[b], full=True, channel_axis=-1)
                except:
                    score, _ = compare_ssim(pred_frm[b], real_frm[b], full=True, multichannel=True)
                if i < len(ssim):
                    ssim[i] += score

        # save prediction examples
        if batch_id <= configs.num_save_samples:
            path = os.path.join(res_path, str(batch_id))
            if not os.path.exists(path):
                os.mkdir(path)
            
            # 保存真实值的FITS文件 (1-24)
            for i in range(configs.total_length):
                img_gt_data = test_ims[0, i, :, :, :]
                frame_type = "gt"
                frame_num = i + 1  # 从1开始计数
                
                # 分别保存Br, Bp, Bt三个分量
                for ch_idx, comp_type in enumerate(['Br', 'Bp', 'Bt']):
                    hdu = fits.PrimaryHDU(img_gt_data[:, :, ch_idx])
                    hdu.header['CHANNEL'] = comp_type
                    hdu.header['FRAME'] = frame_num
                    hdu.header['DATAMIN'] = np.min(img_gt_data[:, :, ch_idx])
                    hdu.header['DATAMAX'] = np.max(img_gt_data[:, :, ch_idx])
                    hdu.header['DATE'] = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    
                    fits_name = f'{frame_type}{frame_num}_{comp_type}.fits'
                    fits_path = os.path.join(path, fits_name)
                    hdu.writeto(fits_path, overwrite=True)
                
                # 保存PNG预览
                name = f'{frame_type}{frame_num}.png'
                file_path = os.path.join(path, name)
                rgb_gt = img_gt_data[:, :, :3]
                rgb_norm = (rgb_gt - FITS_MIN_VALUES) / FITS_RANGE_VALUES
                rgb_norm = np.clip(rgb_norm, 0, 1)
                rgb_uint8 = (rgb_norm * 255).astype(np.uint8)
                bgr_uint8 = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR)
                cv2.imwrite(file_path, bgr_uint8)
            
            # 保存预测值的FITS文件 (只保存13-24)
            for i in range(actual_output_length):
                img_pd = pred_frames[0, i, :, :, :]
                frame_type = "pd"
                frame_num = configs.input_length + i + 1  # 13,14,...,24
                
                # 确保数据在有效范围内
                img_pd = np.maximum(img_pd, FITS_MIN_VALUE)
                img_pd = np.minimum(img_pd, FITS_MAX_VALUE)
                
                # 分别保存Br, Bp, Bt三个分量
                for ch_idx, comp_type in enumerate(['Br', 'Bp', 'Bt']):
                    hdu = fits.PrimaryHDU(img_pd[:, :, ch_idx])
                    hdu.header['CHANNEL'] = comp_type
                    hdu.header['FRAME'] = frame_num
                    hdu.header['DATAMIN'] = np.min(img_pd[:, :, ch_idx])
                    hdu.header['DATAMAX'] = np.max(img_pd[:, :, ch_idx])
                    hdu.header['DATE'] = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    hdu.header['PREDICTED'] = True
                    
                    fits_name = f'{frame_type}{frame_num}_{comp_type}.fits'
                    fits_path = os.path.join(path, fits_name)
                    hdu.writeto(fits_path, overwrite=True)
                
                # 保存PNG预览
                name = f'{frame_type}{frame_num}.png'
                file_path = os.path.join(path, name)
                rgb_pd = img_pd[:, :, :3]
                rgb_norm = (rgb_pd - FITS_MIN_VALUES) / FITS_RANGE_VALUES
                rgb_norm = np.clip(rgb_norm, 0, 1)
                rgb_uint8 = (rgb_norm * 255).astype(np.uint8)
                bgr_uint8 = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR)
                cv2.imwrite(file_path, bgr_uint8)
                
        test_input_handle.next()

    # 计算平均指标
    total_samples = batch_id * configs.batch_size
    if total_samples == 0:
        print("No samples processed!")
        return
    
    avg_mse = avg_mse / total_samples
    print('mse per seq: ' + str(avg_mse))
    
    # 打印每帧的MSE - 只打印实际有数据的帧
    for i in range(min(output_length, len(img_mse))):
        print(f'Frame {configs.input_length + i + 1} MSE: {img_mse[i] / total_samples}')
    
    # 计算并打印SSIM
    ssim = np.asarray(ssim, dtype=np.float32) / total_samples
    print('Average SSIM: ' + str(np.mean(ssim)))
    for i in range(len(ssim)):
        print(f'Frame {configs.input_length + i + 1} SSIM: {ssim[i]}')
    
    
    
    

    


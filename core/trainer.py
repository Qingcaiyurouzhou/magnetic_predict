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
# 4_2: Br±3000, Bp±1000, Bt±1000
FITS_MIN_VALUES = np.array([-3000, -1000, -1000], dtype=np.float32)
FITS_MAX_VALUES = np.array([ 3000,  1000,  1000], dtype=np.float32)
FITS_RANGE_VALUES = FITS_MAX_VALUES - FITS_MIN_VALUES

# 旧单通道常量（兼容）
FITS_MIN_VALUE = -3000
FITS_MAX_VALUE = 3000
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
    
    # 计算目标预测长度 (48 - 12 = 36)
    target_pred_length = configs.total_length - configs.input_length
    
    for i in range(target_pred_length):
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
        # 获取本批次的FITS headers
        batch_headers = test_input_handle.get_batch_headers() if hasattr(test_input_handle, 'get_batch_headers') else []
        # 打印本批次每个序列的活动区编号和起始时间
        meta_list = getattr(test_input_handle, 'last_batch_meta', [])
        for meta in meta_list:
            ar = meta.get('ar_num', 'NA')
            start_time = meta.get('start_time', 'NA')
            print(f"Testing sequence AR {ar} starting {start_time}")
        
        # 在第一批上打印数值范围，检查是否被压扁成灰色
        if batch_id == 1:
            gt_sample = test_ims[0]  # [T,H,W,C]
            print("[DEBUG] GT sample stats per channel (min,max):")
            for ch, name in enumerate(['Br', 'Bp', 'Bt', 'Mask']):
                vmin = float(np.nanmin(gt_sample[..., ch]))
                vmax = float(np.nanmax(gt_sample[..., ch]))
                print(f"  {name}: min={vmin:.3f}, max={vmax:.3f}")

        # === 原始单次 forward 预测逻辑 ===
        # 将整条序列打成 patch，调用一次模型进行24帧前向传播
        test_dat = preprocess.reshape_patch(test_ims, configs.patch_size)
        img_gen = model.test(test_dat, real_input_flag)
        img_gen = preprocess.reshape_patch_back(img_gen, configs.patch_size)

        # 预测帧：使用模型输出中的 [input_length, total_length) 作为预测结果
        pred_frames = img_gen[:, configs.input_length:configs.total_length, :, :, :]

        # 真实未来帧 (用于计算指标)
        if test_ims.shape[1] >= configs.total_length:
            gt_frames = test_ims[:, configs.input_length:configs.total_length, :, :, :]
        else:
            available_gt_length = test_ims.shape[1] - configs.input_length
            gt_frames = test_ims[:, configs.input_length:, :, :, :]

        # 在第一批上打印预测的数值范围
        if batch_id == 1:
            pd_sample = pred_frames[0]  # [T_pred,H,W,C]
            print("[DEBUG] Pred sample stats per channel (min,max) before metric clipping:")
            for ch, name in enumerate(['Br', 'Bp', 'Bt', 'Mask']):
                vmin = float(np.nanmin(pd_sample[..., ch]))
                vmax = float(np.nanmax(pd_sample[..., ch]))
                print(f"  {name}: min={vmin:.3f}, max={vmax:.3f}")

        # 计算指标 - 只对有真实数据的帧计算
        metric_length = min(pred_frames.shape[1], gt_frames.shape[1] if 'gt_frames' in locals() else 0)
        
        # MSE per frame
        for i in range(metric_length):
            x = gt_frames[:, i, :, :, :]   # 真实帧
            gx = pred_frames[:, i, :, :, :] # 预测帧
            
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
            if meta_list:
                meta0 = meta_list[0]
                unit = str(meta0.get('unit', '') or '')
                seq_name = str(meta0.get('seq_name', '') or '')
                if unit and seq_name:
                    path = os.path.join(res_path, unit, seq_name)
                else:
                    ar = str(meta0.get('ar_num', 'unknown'))
                    start_time = meta0.get('start_time', 'unknown')
                    safe_time = re.sub(r'[^0-9A-Za-z]', '', str(start_time))
                    path = os.path.join(res_path, f"{batch_id}_{ar}_{safe_time}")
            else:
                path = os.path.join(res_path, f"{batch_id}_unknown_unknown")
            os.makedirs(path, exist_ok=True)
            
            # 获取当前序列的headers（如果可用）
            seq_headers = batch_headers[0] if batch_headers and len(batch_headers) > 0 else []
            
            # 保存真实值的FITS文件 (1-24)
            for i in range(configs.total_length):
                img_gt_data = test_ims[0, i, :, :, :]
                frame_type = "gt"
                frame_num = i + 1  # 从1开始计数
                
                # 获取原始header（如果可用）
                orig_header = seq_headers[i] if i < len(seq_headers) else None
                
                # 分别保存Br, Bp, Bt三个分量
                for ch_idx, comp_type in enumerate(['Br', 'Bp', 'Bt']):
                    hdu = fits.PrimaryHDU(img_gt_data[:, :, ch_idx])
                    
                    # 复制原始header中的关键信息（WCS坐标和时间）
                    if orig_header is not None:
                        wcs_keys = ['CRVAL1', 'CRVAL2', 'CRPIX1', 'CRPIX2', 'CDELT1', 'CDELT2',
                                    'CTYPE1', 'CTYPE2', 'CUNIT1', 'CUNIT2', 'CROTA2',
                                    'LONPOLE', 'LATPOLE', 'RSUN_REF', 'DSUN_OBS']
                        time_keys = ['T_REC', 'T_OBS', 'DATE', 'DATE-OBS', 'DATE_OBS']
                        other_keys = ['HARPNUM', 'NOAA_AR', 'TELESCOP', 'INSTRUME', 'CONTENT']
                        
                        for key in wcs_keys + time_keys + other_keys:
                            if key in orig_header:
                                try:
                                    hdu.header[key] = (orig_header[key], orig_header.comments[key] if key in orig_header.comments else '')
                                except:
                                    pass

                    hdu.header['CHANNEL'] = comp_type
                    hdu.header['FRAME'] = frame_num
                    hdu.header['DATAMIN'] = np.min(img_gt_data[:, :, ch_idx])
                    hdu.header['DATAMAX'] = np.max(img_gt_data[:, :, ch_idx])
                    hdu.header['SAVEDATE'] = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    
                    fits_name = f'{frame_type}{frame_num}_{comp_type}.fits'
                    fits_path = os.path.join(path, fits_name)
                    hdu.writeto(fits_path, overwrite=True)
                
                # 保存PNG预览（使用全局FITS范围做线性映射）
                name = f'{frame_type}{frame_num}.png'
                file_path = os.path.join(path, name)
                rgb_gt = img_gt_data[:, :, :3]
                rgb_norm = (rgb_gt - FITS_MIN_VALUES) / FITS_RANGE_VALUES
                rgb_norm = np.clip(rgb_norm, 0, 1)
                rgb_uint8 = (rgb_norm * 255).astype(np.uint8)
                bgr_uint8 = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR)
                cv2.imwrite(file_path, bgr_uint8)
                
                # 保存掩码 JPG
                mask_gt = img_gt_data[:, :, 3]
                mask_uint8 = np.clip(mask_gt, 0, 255).astype(np.uint8)
                mask_name = f'{frame_type}{frame_num}_mask.jpg'
                mask_path = os.path.join(path, mask_name)
                cv2.imwrite(mask_path, mask_uint8)
            
            # 保存预测值的FITS文件 (保存13-48)
            for i in range(pred_frames.shape[1]):
                img_pd = pred_frames[0, i, :, :, :]
                frame_type = "pd"
                frame_num = configs.input_length + i + 1  # 13,14,...,48
                
                # 确保数据在有效范围内
                img_pd = np.maximum(img_pd, FITS_MIN_VALUE)
                img_pd = np.minimum(img_pd, FITS_MAX_VALUE)
                
                # 使用对应真实帧的header作为参考（如果可用）
                ref_idx = configs.input_length + i
                ref_header = seq_headers[ref_idx] if ref_idx < len(seq_headers) else None
                
                # 分别保存Br, Bp, Bt三个分量
                for ch_idx, comp_type in enumerate(['Br', 'Bp', 'Bt']):
                    hdu = fits.PrimaryHDU(img_pd[:, :, ch_idx])
                    
                    # 复制参考header中的关键信息（WCS坐标和时间）
                    if ref_header is not None:
                        wcs_keys = ['CRVAL1', 'CRVAL2', 'CRPIX1', 'CRPIX2', 'CDELT1', 'CDELT2',
                                    'CTYPE1', 'CTYPE2', 'CUNIT1', 'CUNIT2', 'CROTA2',
                                    'LONPOLE', 'LATPOLE', 'RSUN_REF', 'DSUN_OBS']
                        time_keys = ['T_REC', 'T_OBS', 'DATE', 'DATE-OBS', 'DATE_OBS']
                        other_keys = ['HARPNUM', 'NOAA_AR', 'TELESCOP', 'INSTRUME', 'CONTENT']
                        
                        for key in wcs_keys + time_keys + other_keys:
                            if key in ref_header:
                                try:
                                    hdu.header[key] = (ref_header[key], ref_header.comments[key] if key in ref_header.comments else '')
                                except:
                                    pass

                    hdu.header['CHANNEL'] = comp_type
                    hdu.header['FRAME'] = frame_num
                    hdu.header['DATAMIN'] = np.min(img_pd[:, :, ch_idx])
                    hdu.header['DATAMAX'] = np.max(img_pd[:, :, ch_idx])
                    hdu.header['SAVEDATE'] = datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                    hdu.header['PREDICTED'] = (True, 'Predicted by model')
                    hdu.header['COMMENT'] = f'Predicted frame {frame_num}'
                    
                    fits_name = f'{frame_type}{frame_num}_{comp_type}.fits'
                    fits_path = os.path.join(path, fits_name)
                    hdu.writeto(fits_path, overwrite=True)
                
                # 保存PNG预览（使用与GT相同的全局FITS范围做线性映射）
                name = f'{frame_type}{frame_num}.png'
                file_path = os.path.join(path, name)
                rgb_pd = img_pd[:, :, :3]
                rgb_norm = (rgb_pd - FITS_MIN_VALUES) / FITS_RANGE_VALUES
                rgb_norm = np.clip(rgb_norm, 0, 1)
                rgb_uint8 = (rgb_norm * 255).astype(np.uint8)
                bgr_uint8 = cv2.cvtColor(rgb_uint8, cv2.COLOR_RGB2BGR)
                cv2.imwrite(file_path, bgr_uint8)
                
                # 保存掩码 JPG
                mask_pd = img_pd[:, :, 3]
                mask_uint8_pd = np.clip(mask_pd, 0, 255).astype(np.uint8)
                mask_name_pd = f'{frame_type}{frame_num}_mask.jpg'
                mask_path_pd = os.path.join(path, mask_name_pd)
                cv2.imwrite(mask_path_pd, mask_uint8_pd)
                
        test_input_handle.next()

    # 计算平均指标
    total_samples = batch_id * configs.batch_size
    if total_samples == 0:
        print("No samples processed!")
        return
    
    avg_mse = avg_mse / total_samples
    print('mse per seq: ' + str(avg_mse))
    
    # 打印每帧的MSE - 只打印实际有数据的帧
    for i in range(min(target_pred_length, len(img_mse))):
        print(f'Frame {configs.input_length + i + 1} MSE: {img_mse[i] / total_samples}')
    
    # 计算并打印SSIM
    ssim = np.asarray(ssim, dtype=np.float32) / total_samples
    print('Average SSIM: ' + str(np.mean(ssim)))
    for i in range(len(ssim)):
        print(f'Frame {configs.input_length + i + 1} SSIM: {ssim[i]}')
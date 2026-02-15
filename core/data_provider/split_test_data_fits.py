import os
import glob
import re
import shutil
import argparse
from datetime import datetime


def collect_fits_by_ar(src_dir):
    """Collect FITS files grouped by AR number and timestamp.

    Returns
    -------
    ar_data: dict
        ar_data[ar_num][timestamp] = {"Br": path, "Bp": path, "Bt": path}
    """
    pattern = re.compile(r"hmi\.sharp_cea_720s\.(\d+)\.(\d{8}_\d{6})_TAI\.(B[rpt])\.fits")
    ar_data = {}

    fits_files = sorted(glob.glob(os.path.join(src_dir, "*.fits")))
    print(f"Found {len(fits_files)} FITS files in {src_dir}")

    for file_path in fits_files:
        filename = os.path.basename(file_path)
        m = pattern.match(filename)
        if not m:
            continue
        ar_num, timestamp, comp_type = m.groups()
        ar_data.setdefault(ar_num, {}).setdefault(timestamp, {})[comp_type] = file_path

    print("--- AR frame counts (raw) ---")
    for ar_num, ts_dict in ar_data.items():
        print(f"AR {ar_num}: {len(ts_dict)} timestamps")

    return ar_data


def find_sequences(ar_data, total_length, max_interval_hours=5):
    """Find continuous sequences of given length for each AR.

    Returns
    -------
    sequences: list of dict
        Each item: {"ar_num": str, "timestamps": [ts1, ts2, ...]}
    """
    sequences = []

    for ar_num, ts_dict in ar_data.items():
        timestamps = sorted(ts_dict.keys())
        if len(timestamps) < total_length:
            continue

        times_dt = [datetime.strptime(ts, "%Y%m%d_%H%M%S") for ts in timestamps]
        n = len(timestamps)

        for i in range(n - total_length + 1):
            idxs = list(range(i, i + total_length))

            # check time continuity
            valid = True
            for j in range(1, total_length):
                dt_hours = (times_dt[idxs[j]] - times_dt[idxs[j - 1]]).total_seconds() / 3600.0
                if dt_hours > max_interval_hours:
                    valid = False
                    break
            if not valid:
                continue

            # check components complete for all frames
            ok = True
            for k in idxs:
                ts = timestamps[k]
                comp_map = ts_dict.get(ts, {})
                if not all(c in comp_map for c in ["Br", "Bp", "Bt"]):
                    ok = False
                    break
            if not ok:
                continue

            seq_timestamps = [timestamps[k] for k in idxs]
            sequences.append({"ar_num": ar_num, "timestamps": seq_timestamps})

    print(f"Found {len(sequences)} valid sequences of length {total_length}")
    return sequences


def copy_sequence(ar_num, seq_idx, timestamps, ar_data, dst_root, input_length, total_length):
    """Copy one sequence into AR_xxxxx/seq_xxx/{input,gt} with frameXX_*.fits+mask."""
    unit_dir = os.path.join(dst_root, f"AR_{ar_num}")
    seq_dir = os.path.join(unit_dir, f"seq_{seq_idx:03d}")
    input_dir = os.path.join(seq_dir, "input")
    gt_dir = os.path.join(seq_dir, "gt")

    os.makedirs(input_dir, exist_ok=True)
    os.makedirs(gt_dir, exist_ok=True)

    # helper to copy frames into a target subdir
    def _copy_range(start_idx, end_idx, target_dir, start_frame_number):
        frame_no = start_frame_number
        for idx in range(start_idx, end_idx):
            ts = timestamps[idx]
            comp_map = ar_data[ar_num][ts]

            base = f"frame{frame_no:02d}"

            # copy Br/Bp/Bt
            for comp in ["Br", "Bp", "Bt"]:
                src = comp_map.get(comp)
                if src is None or not os.path.exists(src):
                    print(f"[WARN] Missing {comp} for AR {ar_num} {ts}, skip this frame")
                    return False
                dst = os.path.join(target_dir, f"{base}_{comp}.fits")
                shutil.copy2(src, dst)

            # copy mask derived from Br path if exists
            br_src = comp_map.get("Br")
            if br_src is not None:
                mask_src = br_src.replace("_data", "_data_mask").replace("Br.fits", "Br.jpg")
                if os.path.exists(mask_src):
                    mask_dst = os.path.join(target_dir, f"{base}_mask.jpg")
                    shutil.copy2(mask_src, mask_dst)
                else:
                    # allow missing masks, just log
                    print(f"[INFO] No mask for AR {ar_num} {ts} ({mask_src})")

            frame_no += 1
        return True

    # 前 input_length 帧 -> input/
    ok1 = _copy_range(0, input_length, input_dir, 1)
    # 剩余帧 -> gt/
    ok2 = _copy_range(input_length, total_length, gt_dir, input_length + 1)

    if ok1 and ok2:
        print(f"Wrote sequence AR {ar_num} seq_{seq_idx:03d} with {total_length} frames")
    else:
        print(f"[WARN] Sequence AR {ar_num} seq_{seq_idx:03d} has missing data and was partially written")


def main():
    parser = argparse.ArgumentParser(description="Split FITS test data into physically separated input/gt sequences")
    parser.add_argument("--src_dir", type=str, required=True,
                        help="Source directory with original FITS files (e.g. jsoc_2021_data)")
    parser.add_argument("--dst_dir", type=str, required=True,
                        help="Destination root directory for split test data")
    parser.add_argument("--total_length", type=int, default=48,
                        help="Total sequence length (input+future), default 48")
    parser.add_argument("--input_length", type=int, default=12,
                        help="Input length, default 12")
    parser.add_argument("--max_interval_hours", type=float, default=5.0,
                        help="Maximum hours between consecutive frames in a sequence")
    parser.add_argument("--max_sequences_per_ar", type=int, default=0,
                        help="Optional: maximum sequences to export per AR (0 = no limit)")

    args = parser.parse_args()

    os.makedirs(args.dst_dir, exist_ok=True)

    ar_data = collect_fits_by_ar(args.src_dir)
    sequences = find_sequences(ar_data, args.total_length, max_interval_hours=args.max_interval_hours)

    # group by AR for per-AR seq index
    seq_counter = {}

    for seq in sequences:
        ar_num = seq["ar_num"]
        timestamps = seq["timestamps"]

        # update seq index per AR
        idx = seq_counter.get(ar_num, 0)
        if args.max_sequences_per_ar and idx >= args.max_sequences_per_ar:
            continue
        seq_counter[ar_num] = idx + 1

        copy_sequence(ar_num, idx, timestamps, ar_data, args.dst_dir,
                      input_length=args.input_length,
                      total_length=args.total_length)

    print("Done. Exported sequences per AR:")
    for ar_num, cnt in sorted(seq_counter.items(), key=lambda x: x[0]):
        print(f"AR {ar_num}: {cnt} sequences")


if __name__ == "__main__":
    main()

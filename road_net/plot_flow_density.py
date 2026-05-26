import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os

def extract_departure_times_from_flow(flow_entries, verbose=False):
    """
    从 flow.json 的条目列表中提取所有发车时间（单位：秒）。
    只处理包含 'route' 或 'vehicle' 键的条目（认为它们是发车定义）。
    规则：
      - 若含 startTime 和 endTime 且 endTime >= startTime：
          - 若 vehicle.headwayTime 存在则以该值为步长生成时间序列（包括端点）
          - 否则若 interval 存在则以 interval 为步长
          - 否则把 startTime 当作单次发车
      - 若只有 startTime ：当作单次发车
      - 其它跳过
    返回：np.array of times (seconds)
    """
    times = []
    for entry in flow_entries:
        # 仅处理看起来像发车定义的条目
        if not (isinstance(entry, dict) and ('route' in entry or 'vehicle' in entry)):
            continue

        start = entry.get('startTime', None)
        end = entry.get('endTime', None)

        # 优先使用 vehicle.headwayTime 作为步长
        headway = None
        if isinstance(entry.get('vehicle'), dict):
            headway = entry['vehicle'].get('headwayTime', None)
        # fallback to 'interval' if no headway
        if headway is None:
            headway = entry.get('interval', None)

        # if have both start and end and end >= start, generate times
        if start is not None and end is not None and end >= start:
            if headway is not None and headway > 0:
                # use numpy.arange to generate times (include end by small epsilon)
                step = float(headway)
                gen = np.arange(start, end + step * 0.5, step)
                times.extend(gen.tolist())
            else:
                # no step info, if start==end count as one, else generate integer-second steps
                if end == start:
                    times.append(start)
                else:
                    gen = np.arange(start, end + 1, 1.0)
                    times.extend(gen.tolist())
        elif start is not None:
            # single-time spawn
            times.append(start)
        elif end is not None:
            # 如果只有 endTime 但 entry 也包含 route/vehicle，上面已处理 start 为空的情况，这里作为单次发车（保底）
            times.append(end)
        else:
            # can't determine times -> skip
            if verbose:
                print("skip entry (no start/end):", entry)
            continue

    if len(times) == 0:
        return np.array([], dtype=float)
    return np.asarray(times, dtype=float)


def load_flow_file(path):
    with open(path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    return data


def make_time_series(times_seconds, bin_size_seconds=60):
    """
    将发车时间列表转换为每个时间段的车辆数（每 bin_size_seconds 的计数）。
    返回 pandas.Series，index 为左边界（秒），values 为该区间内车辆数。
    """
    if len(times_seconds) == 0:
        return pd.Series(dtype=float)

    tmin = 0  # 以 0 起算，如果需要可以变更为 times_seconds.min()
    tmax = int(np.ceil(times_seconds.max()))
    bins = np.arange(tmin, tmax + bin_size_seconds + 1, bin_size_seconds)
    counts, edges = np.histogram(times_seconds, bins=bins)
    # index 为 bin 左边界（秒）
    idx = edges[:-1].astype(int)
    s = pd.Series(counts, index=idx)
    # convert index to minutes for plotting convenience if desired (keep seconds for precision)
    return s


def plot_three_periods(file_paths, bin_size_seconds=60, smooth_window_bins=3, save_path=None):
    """
    file_paths: list of up to 3 json files (可多于3，但绘图前三个)
    bin_size_seconds: 每条曲线的时间分箱大小（秒），默认为 60（每分钟）
    smooth_window_bins: 若>1，对每条曲线做 rolling mean（窗口大小，以箱为单位）
    """
    plt.figure(figsize=(12,6))
    colors = ['C0','C1','C2','C3']
    labels = []
    max_time = 0
    series_list = []

    for i, fp in enumerate(file_paths[:3]):
        if not os.path.isfile(fp):
            print("文件不存在，跳过：", fp)
            continue
        data = load_flow_file(fp)
        times = extract_departure_times_from_flow(data)
        if len(times) == 0:
            print(f"文件 {fp} 未提取到发车时间，跳过")
            continue
        s = make_time_series(times, bin_size_seconds=bin_size_seconds)
        series_list.append((s, fp))
        if s.index.size>0:
            max_time = max(max_time, s.index.max() + bin_size_seconds)
        labels.append('Hangzhou' + str(i+1))

    if len(series_list) == 0:
        print("没有可绘制的数据。")
        return

    # 为了对齐 x 轴，建立统一 index（以左边界秒为单位）
    global_bins = np.arange(0, int(max_time) + bin_size_seconds, bin_size_seconds)
    for idx,(s,fp) in enumerate(series_list):
        # reindex 填 0
        s2 = s.reindex(global_bins, fill_value=0)
        # 平滑（按箱数）
        if smooth_window_bins and smooth_window_bins>1:
            s_plot = s2.rolling(window=smooth_window_bins, center=True, min_periods=1).mean()
        else:
            s_plot = s2
        # x 轴换算为分钟（左边界）
        x_minutes = s_plot.index.astype(float) / 60.0
        plt.plot(x_minutes, s_plot.values, label=labels[idx], color=colors[idx % len(colors)], linewidth=1.5)

    plt.xlabel('Time/min')
    plt.ylabel(f'vehicles num')
    plt.title('Traffic Flow Over Time (by Departure Count)')
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=200)
        print("已保存图片到：", save_path)
    plt.show()


if __name__ == "__main__":
    # 在这里填写你本地的三个 flow.json 路径（或把三个文件都放在同一目录下）
    file_paths = [
        r"d:\intelligent_traffic_lamp\tsc_env\road_net\hangzhou_1x1_bc-tyc_18041610_1h\flow.json",  # 例：第一个时段
        r"D:\intelligent_traffic_lamp\tsc_env\road_net\hangzhou_1x1_bc-tyc_18041608_1h\flow.json",  # 例：第二个时段
        r"d:\intelligent_traffic_lamp\tsc_env\road_net\hangzhou_1x1_bc-tyc_18041607_1h\flow.json",  # 例：第三个时段
    ]

    # 示例：按 60 秒（1 分钟）统计，平滑窗口 3（即 3 分钟滑动平均）
    plot_three_periods(file_paths, bin_size_seconds=60, smooth_window_bins=3, save_path="flow_three_periods.png")
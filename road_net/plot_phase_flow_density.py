import os
import xml.etree.ElementTree as ET
import numpy as np
import matplotlib.pyplot as plt

# filenames: 修改为你的实际路径
filenames = [
    "converted_flow.rou.xml",
    "converted_flow2.rou.xml",
    "converted_flow3.rou.xml"
]
labels = ["Hangzhou 1", "Hangzhou 2", "Hangzhou 3"]

# 方向映射（route id 到方向编号）
route_to_dir = {
    "route_n_t_to_t_s": 0,  # North -> South
    "route_n_t_to_t_e": 1,  # North -> East
    "route_e_t_to_t_w": 2,  # East -> West
    "route_e_t_to_t_s": 3,  # East -> South
    "route_s_t_to_t_n": 4,  # South -> North
    "route_s_t_to_t_w": 5,  # South -> West
    "route_w_t_to_t_e": 6,  # West -> East
    "route_w_t_to_t_n": 7   # West -> North
}
dir_names = {
    0: "N->S",
    1: "N->E",
    2: "E->W",
    3: "E->S",
    4: "S->N",
    5: "S->W",
    6: "W->E",
    7: "W->N"
}

def parse_departures_from_rou(path):
    """
    解析 .rou.xml 文件中的每辆车 depart 时间和 route id。
    返回一个列表 of tuples: (depart_time(float), route_id(str))
    """
    tree = ET.parse(path)
    root = tree.getroot()
    vehicles = []
    # 先读取 <vehicle> 元素
    for veh in root.findall("vehicle"):
        depart = veh.get("depart")
        route = veh.get("route")
        # 有些文件可能使用 <vehicle><route .../></vehicle> 的嵌套或使用 <flow>，尽量容错
        if depart is None:
            # 尝试查找 child <route> 并使用流/vehicle的 depart attribute 名
            depart = veh.get("depart")  # 再试一次（通常还是 None）
        if route is None:
            # 尝试查看是否存在 child <route> 并获取其 idref 或 edges
            rchild = veh.find("route")
            if rchild is not None:
                route = rchild.get("id")
        if depart is not None and route is not None:
            try:
                t = float(depart)
            except:
                try:
                    t = float(depart.strip())
                except:
                    continue
            vehicles.append((t, route))
    # 也解析 <flow>（若存在），flow 可能定义 start, end, period, route
    for flow in root.findall("flow"):
        start = flow.get("begin") or flow.get("start") or flow.get("from")
        end = flow.get("end")
        period = flow.get("period")
        route = flow.get("route")
        # 如果是 flow，用 begin 和 period 将车辆展开为具体 depart 时间
        if start is not None and period is not None and route is not None:
            try:
                start = float(start)
                period = float(period)
            except:
                continue
            # 如果有 end，展开到 end（含），否则只添加一个
            if end is not None:
                try:
                    end = float(end)
                except:
                    end = start
                t = start
                while t <= end:
                    vehicles.append((t, route))
                    t += period
            else:
                vehicles.append((start, route))
    return vehicles

def compute_counts_per_second(vehicles, route_to_dir_map):
    """
    vehicles: list of (depart_time, route_id)
    返回：times (numpy array 秒), counts: shape (8, len(times)) 每秒每方向的数量
    """
    if not vehicles:
        return np.array([]), np.zeros((8,0), dtype=int)
    depart_times = np.array([t for t, r in vehicles])
    route_ids = [r for t, r in vehicles]

    # Map each vehicle to direction index; 如果 route id 不在 mapping 中，尝试根据名字包含做匹配
    dirs = []
    for r in route_ids:
        if r in route_to_dir_map:
            dirs.append(route_to_dir_map[r])
        else:
            # 容错：尝试找到 mapping 中的 key 出现在 r 中
            found = False
            for key in route_to_dir_map:
                if key in r:
                    dirs.append(route_to_dir_map[key])
                    found = True
                    break
            if not found:
                # 不认识的 route，标记为 -1（会忽略）
                dirs.append(-1)

    # 只保留 direction >=0
    valid_idx = [i for i, d in enumerate(dirs) if d >= 0]
    if not valid_idx:
        return np.array([]), np.zeros((8,0), dtype=int)

    times_valid = depart_times[valid_idx]
    dirs_valid = np.array([dirs[i] for i in valid_idx], dtype=int)

    t_min = int(np.floor(times_valid.min()))
    t_max = int(np.ceil(times_valid.max()))
    # bins for histogram: every second, we will have bins edges from t_min to t_max+1
    bins = np.arange(t_min, t_max + 2, 60)  # edges
    times = bins[:-1]  # represented seconds
    counts = np.zeros((8, len(times)), dtype=int)

    # 对每个方向做 histogram
    for d in range(8):
        sel = times_valid[dirs_valid == d]
        if sel.size > 0:
            cnt, _ = np.histogram(sel, bins=bins)
            counts[d, :] = cnt
    return times, counts

# 绘图
fig, axes = plt.subplots(len(filenames), 1, figsize=(12, 4 * len(filenames)), sharex=False)
if len(filenames) == 1:
    axes = [axes]
# plt.rcParams.update({'font.size': 20})
plt.rcParams['font.size'] = 18
plt.rcParams['axes.titlesize'] = 24

for ax, fname, label in zip(axes, filenames, labels):
    if not os.path.exists(fname):
        ax.text(0.5, 0.5, f"File not found: {fname}", ha="center", va="center")
        ax.set_title(label + " (file missing)")
        continue

    vehicles = parse_departures_from_rou(fname)
    times, counts = compute_counts_per_second(vehicles, route_to_dir)

    if times.size == 0:
        ax.text(0.5, 0.5, f"No vehicles parsed in {fname}", ha="center", va="center")
        ax.set_title(label)
        continue

    # 可选：对 counts 做滑动平均以便更平滑（例如窗口 5 秒）
    smooth_window = 3  # 改成 >1 可平滑
    if smooth_window > 1:
        from scipy.ndimage import uniform_filter1d
        counts_sm = uniform_filter1d(counts.astype(float), size=smooth_window, axis=1, mode="nearest")
    else:
        counts_sm = counts.astype(float)

    # 绘制 8 条线
    for d in range(8):
        ax.plot(times / 60, counts_sm[d], label=f"{d}: {dir_names[d]}")
    ax.set_xlabel("Time (min)")
    ax.set_ylabel("Vehicles / min (count)")
    ax.set_title(label)
    if label == "Hangzhou 1":
        ax.legend(loc="upper right", ncol=2, fontsize="small")
    # ax.legend(loc="upper right", ncol=2, fontsize="large")
    ax.grid(True)

plt.tight_layout()
plt.show()
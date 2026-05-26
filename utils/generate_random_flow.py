import os
import random
import numpy as np

def generate_random_flow(file_path, stage_num, mean=None):
    os.makedirs(os.path.dirname(file_path), exist_ok=True)
    
    with open(file_path, 'w') as f:
        f.write("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n")
        f.write("\n")
        f.write("<routes xmlns:xsi=\"http://www.w3.org/2001/XMLSchema-instance\" xsi:noNamespaceSchemaLocation=\"http://sumo.dlr.de/xsd/routes_file.xsd\">\n")

        time_begin = 0.00
        time_interval = 2000 // stage_num
        time_end = time_interval + time_begin
        params = [0.01, 0.05, 0.10]
        p = [0.6, 0.3, 0.1]
        direction = ['n', 's', 'e', 'w']
        stage_num = 1 if mean is not None else stage_num
        collector = []
        for i in range(stage_num):
            mean = random.choices(params, p)[0] if mean is None else mean
            param = round(max(0.001, np.random.normal(mean, 0.01)), 3)
            collector.append(param)
            j = i * 17
            flow_data = f"  <flow id=\"f_{j}\" begin=\"{time_begin}\" departPos=\"0.00\" from=\"n_t\" to=\"t_w\" end=\"{time_end}\" period=\"exp({param})\"/>\n"
            f.write(flow_data)
            for j in [_ + i * 17 for _ in [1, 2, 3, 4]]:
                param = round(max(0.001, np.random.normal(mean, 0.01)), 3)
                collector.append(param)
                if j == 2:
                    flow_data = f"  <flow id=\"f_{j}\" begin=\"{time_begin}\" departLane=\"0\" departPos=\"0.00\" from=\"n_t\" to=\"t_e\" end=\"{time_end}\" period=\"exp({param})\"/>\n"
                    f.write(flow_data)
                    continue
                flow_data = f"  <flow id=\"f_{j}\" begin=\"{time_begin}\" departPos=\"0.00\" from=\"n_t\" to=\"t_s\" end=\"{time_end}\" period=\"exp({param})\"/>\n"
                f.write(flow_data)
            param = round(max(0.001, np.random.normal(mean, 0.01)), 3)
            collector.append(param)
            j = 5 + i * 17
            flow_data = f"  <flow id=\"f_{j}\" begin=\"{time_begin}\" departPos=\"0.00\" from=\"s_t\" to=\"t_e\" end=\"{time_end}\" period=\"exp({param})\"/>\n"
            f.write(flow_data)

            for j in [_ + i * 17 for _ in [6, 7, 8, 9]]:
                param = round(max(0.001, np.random.normal(mean, 0.01)), 3)
                collector.append(param)
                if j == 7:
                    flow_data = f"  <flow id=\"f_{j}\" begin=\"{time_begin}\" departLane=\"0\" departPos=\"0.00\" from=\"s_t\" to=\"t_w\" end=\"{time_end}\" period=\"exp({param})\"/>\n"
                    f.write(flow_data)
                    continue
                flow_data = f"  <flow id=\"f_{j}\" begin=\"{time_begin}\" from=\"s_t\" to=\"t_n\" end=\"{time_end}\" period=\"exp({param})\"/>\n"
                f.write(flow_data)

            for j in [_ + i * 17 for _ in [10, 11]]:
                param = round(max(0.001, np.random.normal(mean, 0.01)), 3)
                collector.append(param)
                flow_data = f"  <flow id=\"f_{j}\" begin=\"{time_begin}\" from=\"e_t\" to=\"t_w\" end=\"{time_end}\" period=\"exp({param})\"/>\n"
                f.write(flow_data)
            param = round(max(0.001, np.random.normal(mean, 0.01)), 3)
            collector.append(param)
            j = 12 + i * 17
            flow_data = f"  <flow id=\"f_{j}\" begin=\"{time_begin}\" from=\"e_t\" to=\"t_n\" end=\"{time_end}\" period=\"exp({param})\"/>\n"
            f.write(flow_data)
            param = round(max(0.001, np.random.normal(mean, 0.01)), 3)
            collector.append(param)
            j = 13 + i * 17
            flow_data = f"  <flow id=\"f_{j}\" begin=\"{time_begin}\" departPos=\"0.00\" from=\"e_t\" to=\"t_s\" end=\"{time_end}\" period=\"exp({param})\"/>\n"
            f.write(flow_data)
            param = round(max(0.001, np.random.normal(mean, 0.01)), 3)
            collector.append(param)
            j = 14 + i * 17
            flow_data = f"  <flow id=\"f_{j}\" begin=\"{time_begin}\" from=\"w_t\" to=\"t_e\" end=\"{time_end}\" period=\"exp({param})\"/>\n"
            f.write(flow_data)
            param = round(max(0.001, np.random.normal(mean, 0.01)), 3)
            collector.append(param)
            j = 15 + i * 17
            flow_data = f"  <flow id=\"f_{j}\" begin=\"{time_begin}\" from=\"w_t\" to=\"t_n\" end=\"{time_end}\" period=\"exp({param})\"/>\n"
            f.write(flow_data)
            param = round(max(0.001, np.random.normal(mean, 0.01)), 3)
            collector.append(param)
            j = 16 + i * 17
            flow_data = f"  <flow id=\"f_{j}\" begin=\"{time_begin}\" from=\"w_t\" to=\"t_s\" end=\"{time_end}\" period=\"exp({param})\"/>\n"
            f.write(flow_data)
            time_begin = time_end
            time_end += time_interval
        f.write("</routes>\n")
        return collector


# generate_random_flow('.//road_net//1.rou.xml', 1)
# generate_random_flow('.//road_net//5.rou.xml', 1)
# generate_random_flow('.//road_net//10.rou.xml', 1)
# generate_random_flow('.//road_net//new_target.rou.xml', 4)

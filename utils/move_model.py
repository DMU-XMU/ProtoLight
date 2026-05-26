import os
import shutil

def move_last_file(source_dir, target_dir, new_name, model_position:int = -1):
    """
    将 source_dir 目录下排在最后的文件移动到 target_dir 目录并重命名。
    
    :param source_dir: 源目录路径
    :param target_dir: 目标目录路径
    :param new_name: 新文件名（不包含扩展名）
    """
    # 检查源目录是否存在
    if not os.path.exists(source_dir):
        print(f"源目录 {source_dir} 不存在！")
        return

    # 检查目标目录是否存在，如果不存在则创建
    if not os.path.exists(target_dir):
        os.makedirs(target_dir)
        print(f"目标目录 {target_dir} 不存在，已创建。")

    # 获取源目录下的所有文件
    files = [f for f in os.listdir(source_dir) if os.path.isfile(os.path.join(source_dir, f))]
    
    if not files:
        print(f"源目录 {source_dir} 中没有文件！")
        return

    # 按文件名排序，找到排在最后的文件
    files.sort()
    last_file = files[model_position]
    last_file_path = os.path.join(source_dir, last_file)

    # 获取文件扩展名
    _, file_extension = os.path.splitext(last_file)

    # 构造目标文件路径
    target_file_path = os.path.join(target_dir, f"{new_name}{file_extension}")

    # 移动并重命名文件
    shutil.move(last_file_path, target_file_path)
    print(f"文件 {last_file} 已移动到 {target_file_path}")

for i in range(3):
    source_directory = f".//ckpt//{i}"
    target_directory = ".//last_model"
    new_filename = f"general_meta_{i}"

    move_last_file(source_directory, target_directory, new_filename)



# source_directory = ".//ckpt//h_ppo_meta_test//actor"
# target_directory = ".//last_model"
# new_filename = "h_ppo_meta_test_actor"

# move_last_file(source_directory, target_directory, new_filename, -200)

# source_directory = ".//ckpt//h_ppo_meta_test//critic"
# target_directory = ".//last_model"
# new_filename = "h_ppo_meta_test_critic"

# move_last_file(source_directory, target_directory, new_filename, -200)
import re
import os

def continue_train(log_name, id):
    if id != 'meta_agent':
        # 读取日志文件，提取train_step等信息
        train_steps = []
        with open(log_name, 'r') as f:
            lines = f.readlines()
            for line in lines:
                if 'train step:' in line:
                    train_step = re.search(r'(?<=train step:\s)\d+', line)
                    train_steps.append(int(train_step.group()))
        # 读取ckpt目录下的文件，提取train_step等信息
        path = './ckpt/'
        model_pool = os.listdir(path + f'model_pool/{str(id)}/')
        if model_pool == []:
            model = None
        else:
            model = model_pool[-1]
        if train_steps == []:
            train_steps = 0
        
        return train_step, model, model_pool
    else:
        # 读取日志文件，提取train_step等信息
        train_steps = []
        meta_train_step = 0
        with open(log_name, 'r') as f:
            lines = f.readlines()
            for line in lines:
                if 'meta_train steps' in line:
                    train_step = re.search(r'\[(\d+(?:,\s*\d+)*)\]', line)
                    train_step = [int(i) for i in train_step.group(1).split(',')]
                    train_steps.append(train_step)
                if 'train step:' in line:
                    train_step = re.search(r'(?<=train step:\s)\d+', line)
                    meta_train_step = int(train_step.group())

        # 读取ckpt目录下的文件，提取train_step等信息
        path = './ckpt/'
        model_pool = os.listdir(path + f'model_pool/{str(id)}/')
        if model_pool == []:
            model = None
        else:
            model = model_pool[-1]
        if train_steps == []:
            train_steps = 0

        return train_step, meta_train_step, model, model_pool


# print(continue_train('logger3.log', 'meta_agent'))
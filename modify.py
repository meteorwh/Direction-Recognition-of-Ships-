import os

# 设置你的标签文件夹路径
label_folder = r'database/labels/val'  # 改成你自己的路径

# 遍历文件夹中的所有txt文件
for filename in os.listdir(label_folder):
    if filename.endswith('.txt'):
        file_path = os.path.join(label_folder, filename)
        
        with open(file_path, 'r') as f:
            lines = f.readlines()
        
        new_lines = []
        for line in lines:
            parts = line.strip().split()
            if len(parts) > 0:
                cls = int(parts[0])
                # 只替换1和2
                if cls == 1:
                    cls = 0
                elif cls == 2:
                    cls = 1
                else:
                    print(f"Warning: Unexpected class {cls} in {filename}")
                    continue  # 如果遇到奇怪的类别，跳过这一行，不保存
                new_line = ' '.join([str(cls)] + parts[1:]) + '\n'
                new_lines.append(new_line)

        with open(file_path, 'w') as f:
            f.writelines(new_lines)

print('✅ 标签类别编号精准修改完成！')

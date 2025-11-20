import os
import xml.etree.ElementTree as ET

# 配置
classes = ['1', '2']  # 把你的类别列表填进去，顺序很重要！！！
xml_folder = r'C:/Users/MengXiL/Desktop/BIT/大三/自动目标识别技术/week7/database/labels/train'  # XML标签路径
output_folder = r'C:/Users/MengXiL/Desktop/BIT/大三/自动目标识别技术/week7/database/labels/train'  # 转换后TXT标签保存路径
images_folder = r'C:/Users/MengXiL/Desktop/BIT/大三/自动目标识别技术/week7/database/images/train'  # 图片路径，用来获取图片尺寸

# 确保输出文件夹存在
os.makedirs(output_folder, exist_ok=True)

def convert(size, box):
    dw = 1. / size[0]
    dh = 1. / size[1]
    x_center = (box[0] + box[1]) / 2.0
    y_center = (box[2] + box[3]) / 2.0
    width = box[1] - box[0]
    height = box[3] - box[2]
    return (x_center * dw, y_center * dh, width * dw, height * dh)

for xml_file in os.listdir(xml_folder):
    if not xml_file.endswith('.xml'):
        continue

    tree = ET.parse(os.path.join(xml_folder, xml_file))
    root = tree.getroot()

    # 获取图片尺寸
    size = root.find('size')
    w = int(size.find('width').text)
    h = int(size.find('height').text)

    txt_name = os.path.splitext(xml_file)[0] + '.txt'
    with open(os.path.join(output_folder, txt_name), 'w') as f:
        for obj in root.findall('object'):
            cls = obj.find('name').text
            if cls not in classes:
                continue
            cls_id = classes.index(cls)
            xmlbox = obj.find('bndbox')
            b = (float(xmlbox.find('xmin').text), float(xmlbox.find('xmax').text),
                 float(xmlbox.find('ymin').text), float(xmlbox.find('ymax').text))
            bb = convert((w, h), b)
            f.write(f"{cls_id} {' '.join([str(a) for a in bb])}\n")

print("✅ XML 转 TXT 完成！")

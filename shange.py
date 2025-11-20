import os
import cv2

def crop_objects_from_yolo(image_path, label_path, output_dir):
    img = cv2.imread(image_path)
    if img is None:
        print(f"⚠️ 无法读取图像: {image_path}")
        return

    h, w = img.shape[:2]

    if not os.path.exists(label_path):
        print(f"⚠️ 找不到标签文件: {label_path}")
        return

    with open(label_path, 'r') as f:
        lines = f.readlines()

    filename = os.path.splitext(os.path.basename(image_path))[0]
    os.makedirs(output_dir, exist_ok=True)

    for idx, line in enumerate(lines):
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        cls, cx, cy, bw, bh = map(float, parts)
        x_center = int(cx * w)
        y_center = int(cy * h)
        box_width = int(bw * w)
        box_height = int(bh * h)

        x1 = max(0, x_center - box_width // 2)
        y1 = max(0, y_center - box_height // 2)
        x2 = min(w, x_center + box_width // 2)
        y2 = min(h, y_center + box_height // 2)

        cropped = img[y1:y2, x1:x2]
        out_path = os.path.join(output_dir, f"{filename}_obj{idx}_class{int(cls)}.jpg")
        cv2.imwrite(out_path, cropped)

def batch_crop(images_folder, labels_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)
    image_files = [f for f in os.listdir(images_folder) if f.lower().endswith(('.jpg', '.png', '.jpeg','.bmp'))]

    for img_name in image_files:
        img_path = os.path.join(images_folder, img_name)
        label_name = os.path.splitext(img_name)[0] + '.txt'
        label_path = os.path.join(labels_folder, label_name)

        crop_objects_from_yolo(img_path, label_path, output_folder)

    print(f"✅ 批量裁剪完成，所有目标已保存到：{output_folder}")


if __name__ == '__main__':
    images_folder = 'HRSC_val\images'
    labels_folder = 'HRSC_val\labels'
    output_folder = 'HRSC_val\sult'

    batch_crop(images_folder, labels_folder, output_folder)

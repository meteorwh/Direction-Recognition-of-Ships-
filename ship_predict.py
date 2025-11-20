import os
import cv2
import numpy as np
from tqdm import tqdm


# -------------------- 图像分割 --------------------
def kmeans_segmentation(roi, k=2):
    Z = roi.reshape((-1, 3)).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, centers = cv2.kmeans(Z, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    segmented = centers[labels.flatten()].reshape(roi.shape).astype(np.uint8)
    gray = cv2.cvtColor(segmented, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mask


# -------------------- PCA主轴分析 --------------------
def pca_orientation(mask):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None, None, None

    cnt = max(contours, key=cv2.contourArea)
    data_pts = cnt.reshape(-1, 2).astype(np.float32)
    mean, eigenvectors = cv2.PCACompute(data_pts, mean=None)
    center = tuple(mean[0])
    direction = eigenvectors[0]

    return center, direction, cnt


# -------------------- 船头判断：端点尖锐度 --------------------
def detect_bow(cnt, center, direction):
    projections = [(pt[0][0] - center[0]) * direction[0] + (pt[0][1] - center[1]) * direction[1] for pt in cnt]
    idx_min = int(np.argmin(projections))
    idx_max = int(np.argmax(projections))

    def compute_curvature(cnt, idx, window=5):
        n = len(cnt)
        prev = cnt[(idx - window) % n][0]
        curr = cnt[idx][0]
        next = cnt[(idx + window) % n][0]

        v1 = prev - curr
        v2 = next - curr
        angle = np.arccos(np.clip(np.dot(v1, v2) / 
                                  (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-6), -1.0, 1.0))
        return np.pi - angle  # 尖锐度

    sharpness_min = compute_curvature(cnt, idx_min)
    sharpness_max = compute_curvature(cnt, idx_max)

    return cnt[idx_min][0] if sharpness_min > sharpness_max else cnt[idx_max][0]


# -------------------- 可视化箭头 --------------------
def draw_arrow(img, center, bow_point):
    center = tuple(map(int, center))
    bow_point = tuple(map(int, bow_point))
    cv2.arrowedLine(img, center, bow_point, (0, 0, 255), 2, tipLength=0.2)


# -------------------- 主处理函数 --------------------
def process_ship_image(img_path, save_path=None):
    img = cv2.imread(img_path)
    if img is None:
        print(f"⚠️ 图像无法加载：{img_path}")
        return

    try:
        mask = kmeans_segmentation(img)
        center, direction, cnt = pca_orientation(mask)
        if center is None or direction is None:
            print(f"❌ PCA失败：{img_path}")
            return

        bow_point = detect_bow(cnt, center, direction)
        draw_arrow(img, center, bow_point)

        if save_path:
            cv2.imwrite(save_path, img)
        return img
    except Exception as e:
        print(f"❌ 处理失败：{img_path}, 错误：{e}")


# -------------------- 批处理函数 --------------------
def batch_process_cropped_images(input_folder, output_folder):
    os.makedirs(output_folder, exist_ok=True)
    image_files = [f for f in os.listdir(input_folder) if f.lower().endswith(('.jpg', '.png'))]

    for img_file in tqdm(image_files, desc="⛵ 处理中"):
        input_path = os.path.join(input_folder, img_file)
        output_path = os.path.join(output_folder, img_file)
        process_ship_image(input_path, output_path)

    print(f"✅ 所有图像处理完毕，已保存至：{output_folder}")


if __name__ == '__main__':
    input_folder = 'HRSC_val\sult'         # 裁剪后的图像
    output_folder = 'HRSC_val\sult\sult'        # 保存带箭头的结果

    batch_process_cropped_images(input_folder, output_folder)

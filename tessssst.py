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
def pca_orientation(mask, img_debug=None):
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None, None, None, img_debug

    cnt = max(contours, key=cv2.contourArea)
    data_pts = cnt.reshape(-1, 2).astype(np.float32)
    mean, eigenvectors = cv2.PCACompute(data_pts, mean=None)
    center = tuple(mean[0])
    direction = eigenvectors[0]

    # 可视化 PCA 主轴
    if img_debug is not None:
        c = tuple(map(int, center))
        d = (int(c[0] + 100 * direction[0]), int(c[1] + 100 * direction[1]))
        cv2.line(img_debug, c, d, (0, 255, 0), 2)

    return center, direction, cnt, img_debug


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


# -------------------- 主处理函数（带可视化保存） --------------------
def process_ship_image(img_path, save_folder=None, debug=False):
    img = cv2.imread(img_path)
    if img is None:
        print(f"⚠️ 图像无法加载：{img_path}")
        return

    try:
        # Step1 原图
        if debug and save_folder:
            cv2.imwrite(os.path.join(save_folder, os.path.basename(img_path).replace('.jpg', '_step1_raw.jpg')), img)

        # Step2 分割
        mask = kmeans_segmentation(img)
        if debug and save_folder:
            cv2.imwrite(os.path.join(save_folder, os.path.basename(img_path).replace('.jpg', '_step2_mask.jpg')), mask)

        # Step3 PCA 主轴
        img_pca = img.copy()
        center, direction, cnt, img_pca = pca_orientation(mask, img_pca)
        if center is None or direction is None:
            return
        if debug and save_folder:
            cv2.imwrite(os.path.join(save_folder, os.path.basename(img_path).replace('.jpg', '_step3_pca.jpg')), img_pca)

        # Step4 船头判定
        bow_point = detect_bow(cnt, center, direction)
        draw_arrow(img, center, bow_point)
        if debug and save_folder:
            cv2.imwrite(os.path.join(save_folder, os.path.basename(img_path).replace('.jpg', '_step4_bow.jpg')), img)

        return img
    except Exception as e:
        print(f"❌ 处理失败：{img_path}, 错误：{e}")


# -------------------- 批处理函数 --------------------
def batch_process_cropped_images(input_folder, output_folder, debug=True):
    os.makedirs(output_folder, exist_ok=True)
    image_files = [f for f in os.listdir(input_folder) if f.lower().endswith(('.jpg', '.png'))]

    # 只抽取几张做示例
    sample_files = image_files[:50]

    for img_file in tqdm(sample_files, desc="⛵ 示例处理中"):
        input_path = os.path.join(input_folder, img_file)
        process_ship_image(input_path, output_folder, debug=debug)

    print(f"✅ 示例可视化完成，已保存至：{output_folder}")


if __name__ == '__main__':
    input_folder = 'HRSC_val\sult'        # 裁剪后的图像
    output_folder = 'HRSC_val/view'  # 保存可视化步骤结果

    batch_process_cropped_images(input_folder, output_folder, debug=True)

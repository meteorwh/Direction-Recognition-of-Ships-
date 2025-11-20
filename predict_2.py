from PIL import Image
import torch
from torchvision import transforms
import numpy as np
import cv2

def nms(results, conf_threshold=0.5, iou_threshold=0.5):
    output = []

    for b in range(results.size(0)):
        pred = results[b].cpu()

        # 获取类别分数部分，并计算最终的得分
        class_scores = pred[:, 5:]
        max_scores, max_indices = torch.max(class_scores, dim=1)
        scores = pred[:, 4] * max_scores

        # 置信度过滤
        mask = scores > conf_threshold
        pred = pred[mask]
        max_scores = max_scores[mask]
        max_indices = max_indices[mask]

        if pred.size(0) == 0:
            output.append(torch.zeros((0, 6)))
            continue

        # 更新分数和类别
        pred = pred.clone()
        pred[:, 4] = pred[:, 4] * max_scores  # 最终得分
        pred[:, 5] = max_indices.float()      # 类别索引

        # 坐标格式转换 (cx, cy, w, h) -> (x1, y1, x2, y2)
        pred[:, 0] = pred[:, 0] - pred[:, 2] / 2  # x1
        pred[:, 1] = pred[:, 1] - pred[:, 3] / 2  # y1
        pred[:, 2] = pred[:, 0] + pred[:, 2]      # x2
        pred[:, 3] = pred[:, 1] + pred[:, 3]      # y2

        dets = pred[:, :6]  # [x1, y1, x2, y2, score, class]

        final_dets = []

        # 按类别分组执行 NMS
        for cls in torch.unique(dets[:, 5]):
            cls_mask = dets[:, 5] == cls
            cls_dets = dets[cls_mask]

            # 按分数排序
            scores = cls_dets[:, 4]
            _, order = torch.sort(scores, descending=True)

            keep = []
            while order.size(0) > 0:
                i = order[0]
                keep.append(i.item())

                if order.size(0) == 1:
                    break

                ious = compute_iou(cls_dets[i], cls_dets[order[1:]])
                order = order[1:][ious <= iou_threshold]

            if keep:
                final_dets.append(cls_dets[keep])

        if final_dets:
            output.append(torch.cat(final_dets, dim=0))
        else:
            output.append(torch.zeros((0, 6)))

    return output[0]

def compute_iou(box, boxes):
    # box: [x1, y1, x2, y2, score, class]
    # boxes: N x 6
    xx1 = torch.maximum(box[0], boxes[:, 0])
    yy1 = torch.maximum(box[1], boxes[:, 1])
    xx2 = torch.minimum(box[2], boxes[:, 2])
    yy2 = torch.minimum(box[3], boxes[:, 3])

    w = torch.clamp(xx2 - xx1, min=0.0)
    h = torch.clamp(yy2 - yy1, min=0.0)
    inter = w * h

    area1 = (box[2] - box[0]) * (box[3] - box[1])
    area2 = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])

    union = area1 + area2 - inter + 1e-6  # 防止除零
    iou = inter / union
    return iou

# 打开图像
img = Image.open('D:\BIT\week7/floawers\images/train\image_24.jpg')

# 定义转换操作
transform = transforms.Compose([
    transforms.Resize((640, 640)),  # 调整大小到640x640
    transforms.ToTensor(),  # 转换为Tensor
])

# 将图像转换为Tensor
img_tensor = transform(img)

# 形状从 [3, 640, 640] 变为 [1, 3, 640, 640]
img_tensor = img_tensor.unsqueeze(0)

# 加载模型
model = torch.jit.load('runs/train/test/weights/best.torchscript')
# model = torch.jit.load('yolov5s.torchscript')

# 推理
output = model(img_tensor)

# 查看输出
print(output[0].shape)

#对检测结果进行非极大值抑制
output_nms = nms(output[0])
print(output_nms.shape)

#绘制检测结果
img = np.array(img)
img = cv2.cvtColor(img,cv2.COLOR_RGB2BGR)

#遍历所有检测结果
for det in output_nms.numpy():

    x1 = int(det[0])
    y1 = int(det[1])
    x2 = int(det[2])
    y2 = int(det[3])

    cv2.rectangle(img,(x1,y1),(x2,y2),color=(255,0,0),thickness=2)

cv2.imshow('name',img)
cv2.waitKey(0)

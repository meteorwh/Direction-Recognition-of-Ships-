import torch
import cv2

# 加载模型
model = torch.hub.load('./', 'custom', path='runs/train/guitar1/weights/best.pt', source='local')
model.conf = 0.1
model.eval()
model.to('cuda')  # 如果你有GPU可以换成 'cuda'

# 打开视频文件或摄像头（0 表示摄像头）
video_path = '40fff90d298494cc3f2065eccff4991e.mp4'  # 也可以换成 0
cap = cv2.VideoCapture(video_path)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    # YOLO 推理 (输入必须是 BGR 图像或路径，这里是 frame)
    results = model(frame)

    # 获取渲染图像并显示
    image = results.render()[0]  # 返回的是 BGR 图像
    cv2.imshow('YOLO Video Inference', image)

    # 按 'q' 键退出
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()

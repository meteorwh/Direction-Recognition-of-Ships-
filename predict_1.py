#直接使用YOLO自带工具进行推理
import torch
import cv2

img_path = 'Q40fff90d298494cc3f2065eccff4991e.mp4'
model = torch.hub.load('./','custom',path = 'runs/train/guitar1/weights/best.pt' , source='local')#

#推理设置
model.conf = 0.3
model.eval()
model.to('cpu')

#推理
results = model(img_path)
detect_results = results.xyxy[0].cpu().numpy()
print(detect_results)

#可视化
image = results.render()[0]
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
cv2.imshow('test',image)
cv2.waitKey(0)

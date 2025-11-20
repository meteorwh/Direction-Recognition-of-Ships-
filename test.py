import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--weights", type=str, default="yolov5s.pt", help="initial weights path")
parser.add_argument("--cfg", type=str, default="", help="model.yaml path")
parser.add_argument("--data", type=str, default="data/coco128.yaml", help="dataset.yaml path")

opt = parser.parse_args()

print(vars(opt))
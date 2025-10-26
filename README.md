# YOLOv5 with GPT Agent Detection 

This project is an extension of [YOLOv5](https://github.com/ultralytics/yolov5) that integrates:

- 🧠 `detect_with_gpt.py`: detection with GPT-assisted output reasoning.
- 🧲 Custom attention modules in `models/`, e.g., SimAM, CBAM, CA.
- 🎯 Modified loss functions in `utils/loss.py` using `bbox_iou` variants.

---

## 🔧 Installation

```bash
git clone https://github.com/yourname/yolov5-gpt-attention.git
cd yolov5-gpt-attention
pip install -r requirements.txt
```


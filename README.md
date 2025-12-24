SFFNet钢材缺陷检测[IEEE2024 基于小波的空间与频率融合网络] PyTorch
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f6989887e5bc4380ac4a7a0061e1979a.png)



SFFNet通过充分利用空间信息并处理具有显著灰度变化区域的挑战来提高分割性能。该框架采用两阶段网络设计：第一阶段使用空间方法提取具有足够空间细节和语义信息的特征；第二阶段则在空间和频率域中映射这些特征。在频率域映射中，引入了小波变换特征分解器（Wavelet Transform Feature Decomposer, WTFD），它使用Haar小波变换将特征分解为低频和高频分量，并与空间特征集成。为了弥合频率和空间特征之间的语义差距，并促进不同表示域特征的显著特征选择，设计了多尺度双表示对齐滤波器（Multiscale Dual-Representation Alignment Filter, MDAF），该结构利用多尺度卷积和双交叉注意力机制。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/51fa4f324b6f415da7e64ddcd678bf31.png)




SFFNet在处理具有显著灰度变化的区域时，能够保持足够的空间信息，同时利用频率域特征来提高分割的准确性和鲁棒性。

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/433c9e37a17c43f898171ffecb00bd9f.png)


数据集为钢材缺陷分割数据集NEU-Seg，数据集Ground Truth缺陷标签说明：背景灰度值：0；三类缺陷灰度值分别为：1-夹杂物 (Inclusions)、2-补丁(Patches)、3-划痕(Scratches)。训练集2904张图片，验证集726张，测试集840张。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ea936f693d7b4cb38db9e8bd02e467e0.png)


epoch设置为30，batch size设置为4，学习率为1e-4，模型在测试集的指标为
PA 0.978
CPA 0.924
MIoU 0.848
FWIoU 0.960
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/b51398324cf3449b8b06bd8f1e87343f.png)



code在win11和Ubuntu20.04系统上均无bug运行，提供项目依赖列表requirements. txt文件，pip install -r requirements. txt一键安装项目所需的第三方包


***声明：以下代码仅供参考!***
SFFNet钢材缺陷检测框架构建一个完整的项目。以下是详细的步骤和完整的代码示例。

### 步骤概述
1. **安装依赖**
2. **准备数据集**
3. **配置SFFNet**
4. **训练模型**
5. **评估模型**
6. **构建GUI应用程序**
7. **运行应用程序**

### 1. 安装依赖
首先确保你已经安装了必要的库，包括PyTorch和其他相关库。你可以使用`requirements.txt`文件来安装所有依赖项。

#### requirements.txt

```txt
torch>=1.10.0
torchvision>=0.11.0
numpy
opencv-python-headless
matplotlib
pillow
PyQt5
scikit-image
scipy
```

安装依赖：

```bash
pip install -r requirements.txt
```

### 2. 准备数据集
将你的数据集组织成SFFNet所需的格式。假设你的数据集目录结构如下：

```
dataset/
├── images/
│   ├── train/
│   │   ├── image1.jpg
│   │   └── ...
│   ├── val/
│   │   ├── image1.jpg
│   │   └── ...
│   └── test/
│       ├── image1.jpg
│       └── ...
└── masks/
    ├── train/
    │   ├── image1.png
    │   └── ...
    ├── val/
    │   ├── image1.png
    │   └── ...
    └── test/
        ├── image1.png
        └── ...
```

每个图像文件对应一个掩码文件，掩码文件包含缺陷的像素标签（背景灰度值：0；夹杂物 (Inclusions) 灰度值：1；补丁 (Patches) 灰度值：2；划痕 (Scratches) 灰度值：3）。

### 3. 配置SFFNet
创建一个`config.py`文件来定义数据集路径、超参数等信息。

#### config.py

```python
# config.py
import os

# Data paths
DATA_ROOT = './dataset'
IMAGE_DIR = os.path.join(DATA_ROOT, 'images')
MASK_DIR = os.path.join(DATA_ROOT, 'masks')

TRAIN_IMAGE_DIR = os.path.join(IMAGE_DIR, 'train')
VAL_IMAGE_DIR = os.path.join(IMAGE_DIR, 'val')
TEST_IMAGE_DIR = os.path.join(IMAGE_DIR, 'test')

TRAIN_MASK_DIR = os.path.join(MASK_DIR, 'train')
VAL_MASK_DIR = os.path.join(MASK_DIR, 'val')
TEST_MASK_DIR = os.path.join(MASK_DIR, 'test')

# Hyperparameters
EPOCHS = 30
BATCH_SIZE = 4
LEARNING_RATE = 1e-4

# Model parameters
NUM_CLASSES = 4  # Background + Inclusions + Patches + Scratches
```

### 4. SFFNet 模型实现
实现SFFNet模型。这里我们简化了模型结构以适应你的需求。

#### sffnet.py

```python
# sffnet.py
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

class WaveletTransformFeatureDecomposer(nn.Module):
    def __init__(self):
        super(WaveletTransformFeatureDecomposer, self).__init__()
        self.haar_filter_h = nn.Parameter(torch.tensor([[1., 1.], [1., -1.]]), requires_grad=False)
        self.haar_filter_v = nn.Parameter(torch.tensor([[1., 1.], [-1., 1.]]), requires_grad=False)

    def forward(self, x):
        b, c, h, w = x.size()
        low_freq = F.conv2d(x, self.haar_filter_h.view(1, 1, 2, 2).expand(c, 1, 2, 2), groups=c, stride=2)
        high_freq = F.conv2d(low_freq, self.haar_filter_v.view(1, 1, 2, 2).expand(c, 1, 2, 2), groups=c, stride=2)
        return low_freq, high_freq

class MultiscaleDualRepresentationAlignmentFilter(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(MultiscaleDualRepresentationAlignmentFilter, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1)
        self.ca = CrossAttention(out_channels)

    def forward(self, x, y):
        x = self.conv1(x)
        y = self.conv1(y)
        aligned_x = self.ca(x, y)
        aligned_y = self.ca(y, x)
        x = self.conv2(aligned_x)
        y = self.conv2(aligned_y)
        return x, y

class CrossAttention(nn.Module):
    def __init__(self, channels):
        super(CrossAttention, self).__init__()
        self.query_conv = nn.Conv2d(channels, channels // 8, kernel_size=1)
        self.key_conv = nn.Conv2d(channels, channels // 8, kernel_size=1)
        self.value_conv = nn.Conv2d(channels, channels, kernel_size=1)
        self.gamma = nn.Parameter(torch.zeros(1))

    def forward(self, x, y):
        m_batchsize, C, width, height = x.size()
        proj_query = self.query_conv(x).view(m_batchsize, -1, width * height).permute(0, 2, 1)
        proj_key = self.key_conv(y).view(m_batchsize, -1, width * height)
        energy = torch.bmm(proj_query, proj_key)
        attention = torch.softmax(energy, dim=-1)
        proj_value = self.value_conv(y).view(m_batchsize, -1, width * height)
        out = torch.bmm(proj_value, attention.permute(0, 2, 1))
        out = out.view(m_batchsize, C, width, height)
        out = self.gamma * out + x
        return out

class SFFNet(nn.Module):
    def __init__(self, num_classes):
        super(SFFNet, self).__init__()
        backbone = models.resnet34(pretrained=True)
        self.stage1 = nn.Sequential(*list(backbone.children())[:-3])
        self.wtfd = WaveletTransformFeatureDecomposer()
        self.mdaf = MultiscaleDualRepresentationAlignmentFilter(256, 256)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, num_classes, kernel_size=1)
        )

    def forward(self, x):
        stage1_out = self.stage1(x)
        low_freq, high_freq = self.wtfd(stage1_out)
        aligned_low, aligned_high = self.mdaf(low_freq, high_freq)
        concat_feat = torch.cat((aligned_low, aligned_high), dim=1)
        output = self.decoder(concat_feat)
        return output
```

### 5. 数据加载器
创建数据加载器来处理图像和掩码。

#### dataloader.py

```python
# dataloader.py
import os
import numpy as np
from PIL import Image
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

class SteelDefectDataset(Dataset):
    def __init__(self, image_dir, mask_dir, transform=None):
        self.image_dir = image_dir
        self.mask_dir = mask_dir
        self.transform = transform
        self.images = sorted(os.listdir(image_dir))
        self.masks = sorted(os.listdir(mask_dir))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_path = os.path.join(self.image_dir, self.images[idx])
        mask_path = os.path.join(self.mask_dir, self.masks[idx])

        image = Image.open(img_path).convert("RGB")
        mask = Image.open(mask_path)

        if self.transform:
            image = self.transform(image)
            mask = self.transform(mask)

        return image, mask

transform = transforms.Compose([
    transforms.Resize((256, 256)),
    transforms.ToTensor()
])

def get_dataloaders(batch_size):
    train_dataset = SteelDefectDataset(TRAIN_IMAGE_DIR, TRAIN_MASK_DIR, transform=transform)
    val_dataset = SteelDefectDataset(VAL_IMAGE_DIR, VAL_MASK_DIR, transform=transform)
    test_dataset = SteelDefectDataset(TEST_IMAGE_DIR, TEST_MASK_DIR, transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader
```

### 6. 训练脚本
编写训练脚本来训练SFFNet模型。

#### train.py

```python
# train.py
import torch
import torch.optim as optim
from tqdm import tqdm
from config import *
from sffnet import SFFNet
from dataloader import get_dataloaders
import matplotlib.pyplot as plt

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = SFFNet(NUM_CLASSES).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

train_loader, val_loader, _ = get_dataloaders(BATCH_SIZE)

def train_one_epoch(epoch):
    model.train()
    running_loss = 0.0
    for images, masks in tqdm(train_loader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
        images = images.to(device)
        masks = masks.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks.long())
        loss.backward()
        optimizer.step()

        running_loss += loss.item()

    print(f'Epoch [{epoch+1}/{EPOCHS}], Loss: {running_loss/len(train_loader):.4f}')

def validate_one_epoch(epoch):
    model.eval()
    total_loss = 0.0
    with torch.no_grad():
        for images, masks in val_loader:
            images = images.to(device)
            masks = masks.to(device)

            outputs = model(images)
            loss = criterion(outputs, masks.long())
            total_loss += loss.item()

    print(f'Validation Epoch [{epoch+1}/{EPOCHS}], Loss: {total_loss/len(val_loader):.4f}')

for epoch in range(EPOCHS):
    train_one_epoch(epoch)
    validate_one_epoch(epoch)

torch.save(model.state_dict(), 'sffnet_steel_defect.pth')
```

### 7. 评估脚本
编写评估脚本来评估模型性能。

#### evaluate.py

```python
# evaluate.py
import torch
from config import *
from sffnet import SFFNet
from dataloader import get_dataloaders
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = SFFNet(NUM_CLASSES).to(device)
model.load_state_dict(torch.load('sffnet_steel_defect.pth'))
model.eval()

_, _, test_loader = get_dataloaders(BATCH_SIZE)

def compute_metrics(true_masks, pred_masks):
    true_masks_flat = true_masks.flatten()
    pred_masks_flat = pred_masks.flatten()

    pa = accuracy_score(true_masks_flat, pred_masks_flat)
    cpa = np.mean([accuracy_score(true_masks_flat == i, pred_masks_flat == i) for i in range(NUM_CLASSES)])
    miou = np.mean([np.sum(np.logical_and(true_masks_flat == i, pred_masks_flat == i)) / 
                    np.sum(np.logical_or(true_masks_flat == i, pred_masks_flat == i)) 
                    for i in range(1, NUM_CLASSES)])  # Exclude background class
    fwious = []
    for i in range(1, NUM_CLASSES):
        intersection = np.sum(np.logical_and(true_masks_flat == i, pred_masks_flat == i))
        union = np.sum(np.logical_or(true_masks_flat == i, pred_masks_flat == i))
        if union != 0:
            fwious.append(intersection / union)
        else:
            fwious.append(0)
    fwiou = np.average(fwious, weights=np.bincount(true_masks_flat)[1:])  # Weighted by class frequency

    return pa, cpa, miou, fwiou

true_masks_all = []
pred_masks_all = []

with torch.no_grad():
    for images, masks in test_loader:
        images = images.to(device)
        masks = masks.to(device)

        outputs = model(images)
        preds = torch.argmax(outputs, dim=1).cpu().numpy()
        true_masks_all.extend(masks.cpu().numpy())
        pred_masks_all.extend(preds)

true_masks_all = np.array(true_masks_all)
pred_masks_all = np.array(pred_masks_all)

pa, cpa, miou, fwiou = compute_metrics(true_masks_all, pred_masks_all)

print(f'PA: {pa:.3f}')
print(f'CPA: {cpa:.3f}')
print(f'MIoU: {miou:.3f}')
print(f'FWIoU: {fwiou:.3f}')
```

### 8. 构建GUI应用程序
使用PyQt5构建一个简单的GUI应用程序，允许用户上传图像并查看检测结果。

#### GUI 应用程序

```python
[<title="Steel Defect Detection GUI using SFFNet">]
import sys
import torch
import numpy as np
from PyQt5.QtWidgets import QApplication, QMainWindow, QLabel, QPushButton, QVBoxLayout, QWidget, QFileDialog, QMessageBox
from PyQt5.QtGui import QPixmap, QImage
from PIL import Image
import cv2

class SteelDefectDetectionApp(QMainWindow):
    def __init__(self):
        super().__init__()

        self.setWindowTitle("Steel Defect Detection Using SFFNet")
        self.setGeometry(100, 100, 800, 600)

        self.original_image_label = QLabel(self)
        self.detected_image_label = QLabel(self)
        self.upload_button = QPushButton("Upload Image", self)
        self.upload_button.clicked.connect(self.upload_image)
        self.process_button = QPushButton("Process Image", self)
        self.process_button.clicked.connect(self.process_image)
        self.process_button.setEnabled(False)

        layout = QVBoxLayout()
        layout.addWidget(self.original_image_label)
        layout.addWidget(self.detected_image_label)
        layout.addWidget(self.upload_button)
        layout.addWidget(self.process_button)

        container = QWidget()
        container.setLayout(layout)
        self.setCentralWidget(container)

        # Load pre-trained model
        from config import NUM_CLASSES
        from sffnet import SFFNet
        self.model = SFFNet(NUM_CLASSES)
        self.model.load_state_dict(torch.load('sffnet_steel_defect.pth'))
        self.model.eval()

    def upload_image(self):
        options = QFileDialog.Options()
        file_name, _ = QFileDialog.getOpenFileName(self, "QFileDialog.getOpenFileName()", "", "Images (*.png *.xpm *.jpg);;All Files (*)", options=options)
        if file_name:
            self.image_path = file_name
            pixmap = QPixmap(file_name)
            self.original_image_label.setPixmap(pixmap.scaled(350, 350))
            self.process_button.setEnabled(True)

    def process_image(self):
        if hasattr(self, 'image_path'):
            image = Image.open(self.image_path).convert('RGB')
            original_image_np = np.array(image)
            processed_image = self.preprocess_image(image)
            processed_image_tensor = torch.tensor(processed_image).unsqueeze(0).to('cuda' if torch.cuda.is_available() else 'cpu')

            with torch.no_grad():
                output = self.model(processed_image_tensor)
                pred_mask = torch.argmax(output, dim=1).squeeze().cpu().numpy()

            colored_mask = self.colorize_mask(pred_mask)
            overlayed_image = self.overlay_mask(original_image_np, colored_mask)

            detected_pixmap = QPixmap.fromImage(self.convert_to_qimage(overlayed_image))
            self.detected_image_label.setPixmap(detected_pixmap.scaled(350, 350))
        else:
            QMessageBox.warning(self, "Warning", "Please upload an image first.")

    def preprocess_image(self, image):
        transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor()
        ])
        return transform(image).numpy()

    def colorize_mask(self, mask):
        colors = [(0, 0, 0), (255, 0, 0), (0, 255, 0), (0, 0, 255)]  # Background, Inclusions, Patches, Scratches
        colored_mask = np.zeros((mask.shape[0], mask.shape[1], 3), dtype=np.uint8)
        for label, color in enumerate(colors):
            colored_mask[mask == label] = color
        return colored_mask

    def overlay_mask(self, image, mask, alpha=0.5):
        overlay = image.copy()
        overlay = cv2.addWeighted(overlay, 1 - alpha, mask, alpha, 0)
        return overlay

    def convert_to_qimage(self, pil_image):
        if pil_image.ndim == 3 and pil_image.dtype == np.uint8:
            format = QImage.Format_RGB888
        elif pil_image.ndim == 2 and pil_image.dtype == np.uint8:
            format = QImage.Format_Grayscale8
        else:
            raise ValueError(f"Unsupported image shape or dtype: {pil_image.shape}, {pil_image.dtype}")

        qimage = QImage(pil_image.tobytes(), pil_image.shape[1], pil_image.shape[0], format)
        return qimage

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = SteelDefectDetectionApp()
    window.show()
    sys.exit(app.exec_())
```

### 解释
1. **安装依赖**：确保安装了所有必要的库。
2. **准备数据集**：按照SFFNet的要求组织数据集。
3. **配置SFFNet**：创建`config.py`文件定义数据集路径和超参数信息。
4. **SFFNet模型实现**：实现SFFNet模型。
5. **数据加载器**：创建数据加载器来处理图像和掩码。
6. **训练脚本**：编写训练脚本来训练SFFNet模型。
7. **评估脚本**：编写评估脚本来评估模型性能。
8. **构建GUI应用程序**：
   - 创建主窗口和布局。
   - 添加按钮用于上传和处理图像。
   - 实现图像上传功能。
   - 实现图像处理功能，调用模型进行检测并显示结果。
9. **运行应用程序**：保存上述脚本到相应的Python文件中，然后运行训练和评估脚本：

```bash
python train.py
python evaluate.py
python steel_defect_gui.py
```

\

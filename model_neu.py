"""NEU surface-defect classifier, designed for the FPGA AI Suite streaming architecture.

Only layers the AGX5 streaming arch can run: Conv2d (no padding), ReLU, MaxPool2d(2),
Linear (mapped to a conv by the compiler) and Softmax. No BatchNorm; Dropout is only
active in training and disappears from the exported (eval) graph.

Shapes for the default 64x64 input, base=16:
    1x64x64 -conv3-> 16x62x62 -pool-> 16x31x31
            -conv3-> 32x29x29 -pool-> 32x14x14
            -conv3-> 64x12x12 -pool-> 64x6x6  -> 2304 -> fc 64 -> fc 6 -> softmax
(Smaller fallback if the FPGA area is too tight: base=8, fc_hidden=32 -> 43k params, ~92% acc.)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_CLASSES = 6
IMG_SIZE = 64


class Net(nn.Module):
    def __init__(self, base=16, fc_hidden=64, num_classes=NUM_CLASSES, img_size=IMG_SIZE, dropout=0.3):
        super().__init__()
        self.conv1 = nn.Conv2d(1, base, kernel_size=3)
        self.conv2 = nn.Conv2d(base, base * 2, kernel_size=3)
        self.conv3 = nn.Conv2d(base * 2, base * 4, kernel_size=3)
        s = img_size
        for _ in range(3):
            s = (s - 2) // 2
        self.flat = base * 4 * s * s
        self.fc1 = nn.Linear(self.flat, fc_hidden)
        self.fc2 = nn.Linear(fc_hidden, num_classes)
        self.drop = nn.Dropout(dropout)

    def logits(self, x):
        """Raw scores; use this with CrossEntropyLoss during training."""
        x = F.max_pool2d(F.relu(self.conv1(x)), 2)
        x = F.max_pool2d(F.relu(self.conv2(x)), 2)
        x = F.max_pool2d(F.relu(self.conv3(x)), 2)
        x = x.flatten(1)
        x = self.drop(F.relu(self.fc1(x)))
        return self.fc2(x)

    def forward(self, x):
        """Class probabilities (softmax is part of the exported graph, as in the Arrow lab)."""
        return F.softmax(self.logits(x), dim=1)

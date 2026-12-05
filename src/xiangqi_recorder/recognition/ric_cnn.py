"""Mạng nơ-ron bất biến xoay RIC-CNN và bộ nhận diện đa bước cho quân cờ tướng."""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import torchvision.transforms as transforms
from PIL import Image

from xiangqi_recorder.constants import DEFAULT_CONF_THRESHOLD, RIC_LABEL_TO_STANDARD
from xiangqi_recorder.recognition.base import Detection
from xiangqi_recorder.recognition.proposals import HoughCircleProposal, ProposalStrategy


class RotInvConvNet(nn.Module):
    """Mạng RIC-CNN sử dụng deformable convolution bất biến với góc xoay quân cờ."""

    def __init__(self, batch_size: int, device: torch.device) -> None:
        super().__init__()
        self.device = device

        # conv11
        self.coords11 = self.generate_coordinates(batch_size, 32, 32)
        self.conv11 = nn.Conv2d(3, 32, 3, padding=1, stride=1)
        self.bn11 = nn.BatchNorm2d(32)

        # conv12
        self.coords12 = self.generate_coordinates(batch_size, 32, 32)
        self.conv12 = nn.Conv2d(32, 32, 3, padding=1, stride=1)
        self.bn12 = nn.BatchNorm2d(32)
        self.mp12 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        # conv21
        self.coords21 = self.generate_coordinates(batch_size, 16, 16)
        self.conv21 = nn.Conv2d(32, 64, 3, padding=1, stride=1)
        self.bn21 = nn.BatchNorm2d(64)

        # conv22
        self.coords22 = self.generate_coordinates(batch_size, 16, 16)
        self.conv22 = nn.Conv2d(64, 64, 3, padding=1, stride=1)
        self.bn22 = nn.BatchNorm2d(64)
        self.mp22 = nn.MaxPool2d(kernel_size=2, stride=2, padding=0)

        # conv31
        self.coords31 = self.generate_coordinates(batch_size, 8, 8)
        self.conv31 = nn.Conv2d(64, 128, 3, padding=1, stride=1)
        self.bn31 = nn.BatchNorm2d(128)

        # conv32
        self.coords32 = self.generate_coordinates(batch_size, 8, 8)
        self.conv32 = nn.Conv2d(128, 128, 3, padding=1, stride=1)
        self.bn32 = nn.BatchNorm2d(128)
        self.ap32 = nn.AvgPool2d(kernel_size=8, stride=8, padding=0)

        # out
        self.fc = nn.Linear(128, 14)

    def generate_coordinates(
        self, batch_size: int, input_height: int, input_width: int
    ) -> torch.Tensor:
        coords = torch.zeros(input_height, input_width, 2 * 3 * 3)
        center_x = input_height / 2.0 - 0.5
        center_y = input_width / 2.0 - 0.5

        x_grid = torch.arange(0, input_height, dtype=torch.float32)
        y_grid = torch.arange(0, input_width, dtype=torch.float32)
        grid_x, grid_y = torch.meshgrid(x_grid, y_grid, indexing="ij")

        delta_x = grid_x - center_x
        delta_y = grid_y - center_y
        two_pi = 2.0 * math.pi
        theta = torch.atan2(delta_y, delta_x) % two_pi
        theta = torch.round(10000.0 * theta) / 10000.0

        step = two_pi / 8.0
        coords[:, :, 0] = torch.cos(theta + step * 0.0) + 1.0
        coords[:, :, 1] = torch.sin(theta + step * 0.0) + 1.0
        coords[:, :, 2] = torch.cos(theta + step * 1.0) + 1.0
        coords[:, :, 3] = torch.sin(theta + step * 1.0) + 0.0
        coords[:, :, 4] = torch.cos(theta + step * 2.0) + 1.0
        coords[:, :, 5] = torch.sin(theta + step * 2.0) - 1.0
        coords[:, :, 6] = torch.cos(theta + step * 3.0) + 0.0
        coords[:, :, 7] = torch.sin(theta + step * 3.0) + 1.0
        coords[:, :, 10] = torch.cos(theta + step * 4.0) + 0.0
        coords[:, :, 11] = torch.sin(theta + step * 4.0) - 1.0
        coords[:, :, 12] = torch.cos(theta + step * 5.0) - 1.0
        coords[:, :, 13] = torch.sin(theta + step * 5.0) + 1.0
        coords[:, :, 14] = torch.cos(theta + step * 6.0) - 1.0
        coords[:, :, 15] = torch.sin(theta + step * 6.0) + 0.0
        coords[:, :, 16] = torch.cos(theta + step * 7.0) - 1.0
        coords[:, :, 17] = torch.sin(theta + step * 7.0) - 1.0

        coords = coords.expand(batch_size, -1, -1, -1).permute(0, 3, 1, 2).contiguous()
        return coords.to(self.device)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(
            self.bn11(
                torchvision.ops.deform_conv2d(
                    x, self.coords11, self.conv11.weight, padding=(1, 1)
                )
            )
        )
        x = self.mp12(
            F.relu(
                self.bn12(
                    torchvision.ops.deform_conv2d(
                        x, self.coords12, self.conv12.weight, padding=(1, 1)
                    )
                )
            )
        )

        x = F.relu(
            self.bn21(
                torchvision.ops.deform_conv2d(
                    x, self.coords21, self.conv21.weight, padding=(1, 1)
                )
            )
        )
        x = self.mp22(
            F.relu(
                self.bn22(
                    torchvision.ops.deform_conv2d(
                        x, self.coords22, self.conv22.weight, padding=(1, 1)
                    )
                )
            )
        )

        x = F.relu(
            self.bn31(
                torchvision.ops.deform_conv2d(
                    x, self.coords31, self.conv31.weight, padding=(1, 1)
                )
            )
        )
        x = self.ap32(
            F.relu(
                self.bn32(
                    torchvision.ops.deform_conv2d(
                        x, self.coords32, self.conv32.weight, padding=(1, 1)
                    )
                )
            )
        )

        x = self.fc(x.view(x.size(0), -1))
        return x


# Alias tương thích ngược với tên lớp cũ
Rot_Inv_ConvNet = RotInvConvNet


def build_ric_cnn_transform() -> transforms.Compose:
    """Chuỗi tiền xử lý ảnh cắt quân cờ đầu vào cho RIC-CNN (32x32 chuẩn hóa ImageNet)."""
    return transforms.Compose(
        [
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )


class RicCnnPieceDetector:
    """Bộ nhận diện quân cờ hai bước: đề xuất vùng ứng viên + phân loại bằng RIC-CNN."""

    def __init__(
        self,
        model_path: str | Path | None = None,
        proposal_strategy: ProposalStrategy | None = None,
        conf_threshold: float = DEFAULT_CONF_THRESHOLD,
        crop_box_size: int = 56,
        device: str | torch.device | None = None,
        model: nn.Module | None = None,
        transform: Any | None = None,
        board_polygon: np.ndarray | None = None,
    ) -> None:
        self.proposal_strategy: ProposalStrategy = (
            proposal_strategy or HoughCircleProposal()
        )
        self.conf_threshold = conf_threshold
        self.crop_box_size = crop_box_size
        self.board_polygon = board_polygon
        self.transform = transform or build_ric_cnn_transform()

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        if model is not None:
            self.model = model.to(self.device)
            self.model.eval()
            self.model_path = Path(model_path) if model_path is not None else None
        else:
            if model_path is None:
                raise ValueError("Cần truyền 'model_path' hoặc đối tượng 'model'.")
            path = Path(model_path)
            if not path.exists():
                raise FileNotFoundError(
                    f"Không tìm thấy trọng số RIC-CNN tại '{path}'"
                )
            self.model_path = path
            net = RotInvConvNet(batch_size=1, device=self.device).to(self.device)
            net.load_state_dict(torch.load(str(path), map_location=self.device))
            net.eval()
            self.model = net

    @property
    def name(self) -> str:
        return "RIC-CNN"

    def detect(self, frame: np.ndarray) -> list[Detection]:
        """Tìm vùng ứng viên, cắt ảnh quân cờ và phân loại bằng RIC-CNN."""
        img_gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        img_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_h, img_w = img_rgb.shape[:2]

        candidates = self.proposal_strategy(img_gray, self.board_polygon)
        half_box = self.crop_box_size // 2
        detections: list[Detection] = []

        with torch.no_grad():
            for cand in candidates:
                x, y = int(cand["x"]), int(cand["y"])
                start_y = max(0, y - half_box)
                end_y = min(img_h, y + half_box)
                start_x = max(0, x - half_box)
                end_x = min(img_w, x + half_box)

                cropped_img = img_rgb[start_y:end_y, start_x:end_x]
                if (
                    cropped_img.size == 0
                    or cropped_img.shape[0] < 2
                    or cropped_img.shape[1] < 2
                ):
                    continue

                img_pil = Image.fromarray(cropped_img)
                img_tensor = self.transform(img_pil).unsqueeze(0).to(self.device)

                logits = self.model(img_tensor)
                probs = F.softmax(logits, dim=1)
                conf, pred_idx = torch.max(probs, dim=1)
                conf_score = float(conf.item())

                if conf_score < self.conf_threshold:
                    continue

                cls_name = RIC_LABEL_TO_STANDARD[int(pred_idx.item())]
                x1, y1 = float(x - half_box), float(y - half_box)
                x2, y2 = float(x + half_box), float(y + half_box)
                detections.append(Detection(cls_name, x1, y1, x2, y2, conf_score))

        return detections

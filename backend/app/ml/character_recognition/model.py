"""Residual CNN architecture for 52 case-sensitive English letter classes (A-Z, a-z)."""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn

EMNIST52_CLASSES: List[str] = [
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J", "K", "L", "M",
    "N", "O", "P", "Q", "R", "S", "T", "U", "V", "W", "X", "Y", "Z",
    "a", "b", "c", "d", "e", "f", "g", "h", "i", "j", "k", "l", "m",
    "n", "o", "p", "q", "r", "s", "t", "u", "v", "w", "x", "y", "z",
]

EMNIST52_MEAN = 0.1736
EMNIST52_STD = 0.3317

AMBIGUOUS_CHARACTER_NOTES: Dict[str, str] = {
    "O": "Visually ambiguous with lowercase 'o' and digit '0' without surrounding word context.",
    "o": "Visually ambiguous with uppercase 'O' and digit '0' when isolated.",
    "I": "Visually ambiguous with lowercase 'l' and digit '1' in simplified sans-serif handwriting.",
    "l": "Visually ambiguous with uppercase 'I' and digit '1' when written as a single vertical stroke.",
    "S": "Visually ambiguous with lowercase 's' and digit '5'.",
    "s": "Visually ambiguous with uppercase 'S' and digit '5'.",
    "Z": "Visually ambiguous with lowercase 'z' and digit '2'.",
    "z": "Visually ambiguous with uppercase 'Z' and digit '2'.",
    "C": "Uppercase 'C' and lowercase 'c' differ primarily by relative baseline scale.",
    "c": "Lowercase 'c' and uppercase 'C' share identical stroke geometry when isolated.",
    "K": "Uppercase 'K' and lowercase 'k' frequently overlap in isolated character boxes.",
    "k": "Lowercase 'k' and uppercase 'K' frequently overlap in isolated character boxes.",
    "P": "Uppercase 'P' and lowercase 'p' differ mainly by descender position relative to baseline.",
    "p": "Lowercase 'p' and uppercase 'P' share similar loop geometry in isolated crops.",
    "V": "Uppercase 'V' and lowercase 'v' share identical geometry when isolated.",
    "v": "Lowercase 'v' and uppercase 'V' share identical geometry when isolated.",
    "W": "Uppercase 'W' and lowercase 'w' share identical geometry when isolated.",
    "w": "Lowercase 'w' and uppercase 'W' share identical geometry when isolated.",
    "X": "Uppercase 'X' and lowercase 'x' share identical geometry when isolated.",
    "x": "Lowercase 'x' and uppercase 'X' share identical geometry when isolated.",
}


class ResidualBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        self.shortcut = (
            nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
            if stride != 1 or in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.relu(out + self.shortcut(x))
        return out


class CharacterResNetLight(nn.Module):
    """Lightweight Residual CNN for 52 case-sensitive English letter classes (A-Z, a-z)."""

    def __init__(self, num_classes: int = 52) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
        )
        self.layer1 = ResidualBlock(32, 64, stride=1)
        self.layer2 = ResidualBlock(64, 128, stride=2)
        self.layer3 = ResidualBlock(128, 256, stride=2)
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return self.head(x)

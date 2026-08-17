
import torch
import torch.nn as nn
import torch.nn.functional as F


def conv_bn(in_c, out_c, k, s=1, p=0):
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, k, stride=s, padding=p, bias=False),
        nn.BatchNorm2d(out_c),
        nn.ReLU(inplace=True),
    )


class EyeBranch(nn.Module):
    # share weights across left and right eye

    OUT_DIM = 256

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            conv_bn(3, 48, 7, s=2, p=3),     # -> 50 x 80
            nn.MaxPool2d(2),                  # -> 25 x 40
            conv_bn(48, 96, 5, p=2),          # -> 25 x 40
            nn.MaxPool2d(2),                  # -> 12 x 20
            conv_bn(96, 192, 3, p=1),
            conv_bn(192, 256, 3, p=1),
            nn.MaxPool2d(2),                  # -> 6 x 10
        )

    def forward(self, x):
        x = self.features(x)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        return torch.flatten(x, 1)


class FaceBranch(nn.Module):

    OUT_DIM = 256

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            conv_bn(3, 48, 7, s=2, p=3),     # -> 56
            nn.MaxPool2d(2),                  # -> 28
            conv_bn(48, 96, 5, p=2),
            nn.MaxPool2d(2),                  # -> 14
            conv_bn(96, 192, 3, p=1),
            conv_bn(192, 256, 3, p=1),
            nn.MaxPool2d(2),                  # -> 7
        )

    def forward(self, x):
        x = self.features(x)
        x = F.adaptive_avg_pool2d(x, (1, 1))
        return torch.flatten(x, 1)


class PoseBranch(nn.Module):
    OUT_DIM = 64

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(3, 32), nn.BatchNorm1d(32), nn.ReLU(inplace=True),
            nn.Linear(32, self.OUT_DIM), nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.net(x)


class GazeNet(nn.Module):
    def __init__(self, shared_eye_weights=True, dropout=0.3):
        super().__init__()
        self.shared_eye_weights = shared_eye_weights

        self.left_branch = EyeBranch()
        self.right_branch = self.left_branch if shared_eye_weights else EyeBranch()
        self.face_branch = FaceBranch()
        self.pose_branch = PoseBranch()

        self.eye_fc = nn.Sequential(
            nn.Linear(EyeBranch.OUT_DIM * 2, 256),
            nn.BatchNorm1d(256), nn.ReLU(inplace=True), nn.Dropout(dropout),
        )
        self.face_fc = nn.Sequential(
            nn.Linear(FaceBranch.OUT_DIM, 128),
            nn.BatchNorm1d(128), nn.ReLU(inplace=True), nn.Dropout(dropout),
        )

        fusion_in = 256 + 128 + PoseBranch.OUT_DIM
        self.head = nn.Sequential(
            nn.Linear(fusion_in, 256), nn.BatchNorm1d(256), nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, 64), nn.ReLU(inplace=True),
            nn.Linear(64, 2),
        )

    def forward(self, left_eye, right_eye, face, pose):
        eye = torch.cat([self.left_branch(left_eye), self.right_branch(right_eye)], dim=1)
        eye = self.eye_fc(eye)
        fac = self.face_fc(self.face_branch(face))
        pos = self.pose_branch(pose)
        return self.head(torch.cat([eye, fac, pos], dim=1))


def build_model(shared_eye_weights=True, dropout=0.3):
    return GazeNet(shared_eye_weights=shared_eye_weights, dropout=dropout)


if __name__ == "__main__":
    m = build_model()
    out = m(torch.randn(2, 3, 100, 160), torch.randn(2, 3, 100, 160),
            torch.randn(2, 3, 112, 112), torch.randn(2, 3))
    print("output:", out.shape)
    print(f"params: {sum(p.numel() for p in m.parameters()):,}")

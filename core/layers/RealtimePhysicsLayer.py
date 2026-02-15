import torch
import torch.nn as nn
import torch.nn.functional as F

class RealtimePhysicsLayer(nn.Module):
    """Compute five physics feature maps from Br, Bp, Bt.
    The layer returns spatially-resolved maps (B, 5, H, W):
        0 – Lorentz force intensity per pixel (Br^2 + Bp^2 + Bt^2)
        1 – Unsigned magnetic flux |Br|
        2 – Shear angle acos(|Br| / (|Br| + |H|))
        3 – Magnitude of Br gradient (vertical / radial proxy)
        4 – Magnitude of horizontal gradient of (Bp, Bt)
    All operations are differentiable and GPU-friendly.
    """

    def __init__(self, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        # Pre-define Sobel kernels for gradient on x and y
        sobel_x = torch.tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=torch.float32)
        sobel_y = sobel_x.t()
        self.register_buffer("sobel_x", sobel_x.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", sobel_y.view(1, 1, 3, 3))

    def forward(self, brbpbt: torch.Tensor) -> torch.Tensor:
        """brbpbt: (B, 3, H, W) normalized tensor"""
        B, C, H, W = brbpbt.shape
        assert C == 3, "Expecting 3 physical channels (Br,Bp,Bt)"
        Br, Bp, Bt = brbpbt[:, 0:1], brbpbt[:, 1:2], brbpbt[:, 2:3]

        # Lorentz force per pixel
        lorentz = (Br ** 2 + Bp ** 2 + Bt ** 2)  # (B,1,H,W)

        # Unsigned flux per pixel
        flux = Br.abs()

        # Mean shear angle
        br_mag = Br.abs() + self.eps
        hp_mag = (Bp ** 2 + Bt ** 2).sqrt() + self.eps
        # Approximate shear: arccos(|Br| / (|Br| + |H|))
        cos_theta = (br_mag / (br_mag + hp_mag)).clamp(min=-1 + 1e-4, max=1 - 1e-4)
        shear = torch.acos(cos_theta)  # (B,1,H,W)

        # Gradients via Sobel (depthwise conv)
        grad_br_x = F.conv2d(Br, self.sobel_x, padding=1) / 8.0
        grad_br_y = F.conv2d(Br, self.sobel_y, padding=1) / 8.0
        grad_br = torch.sqrt(grad_br_x ** 2 + grad_br_y ** 2)
        vert_grad = grad_br

        grad_bp_x = F.conv2d(Bp, self.sobel_x, padding=1) / 8.0
        grad_bp_y = F.conv2d(Bp, self.sobel_y, padding=1) / 8.0
        grad_bt_x = F.conv2d(Bt, self.sobel_x, padding=1) / 8.0
        grad_bt_y = F.conv2d(Bt, self.sobel_y, padding=1) / 8.0
        grad_hp = torch.sqrt(grad_bp_x ** 2 + grad_bp_y ** 2 + grad_bt_x ** 2 + grad_bt_y ** 2)
        horiz_grad = grad_hp

        physics = torch.cat([lorentz, flux, shear, vert_grad, horiz_grad], dim=1)  # (B,5,H,W)
        return physics

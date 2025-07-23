import torch
import torch.nn as nn
import torch.nn.functional as F

class RealtimePhysicsLayer(nn.Module):
    def __init__(self, eps: float = 1e-6, mu0: float = 4e-7 * torch.pi):
        super().__init__()
        self.eps = eps
        self.mu0 = mu0
        
        # Sobel kernels for gradients
        sobel_r = torch.tensor([[1, 0, -1], [2, 0, -2], [1, 0, -1]], dtype=torch.float32)  # r-direction
        sobel_theta = sobel_r.t()  # θ-direction
        self.register_buffer("sobel_r", sobel_r.view(1, 1, 3, 3))
        self.register_buffer("sobel_theta", sobel_theta.view(1, 1, 3, 3))

    def forward(self, brbpbt: torch.Tensor) -> torch.Tensor:
        B, C, H, W = brbpbt.shape
        Br, Bp, Bt = brbpbt[:, 0:1], brbpbt[:, 1:2], brbpbt[:, 2:3]
        
        # 1. Compute all current density components (Jr, Jp, Jz) using Ampère's law
        grad_Bp_dr = F.conv2d(Bp, self.sobel_r, padding=1) / 8.0  # ∂Bp/∂r
        grad_Br_dtheta = F.conv2d(Br, self.sobel_theta, padding=1) / 8.0  # ∂Br/∂θ
        grad_Bt_dr = F.conv2d(Bt, self.sobel_r, padding=1) / 8.0  # ∂Bt/∂r
        grad_Bp_dtheta = F.conv2d(Bp, self.sobel_theta, padding=1) / 8.0  # ∂Bp/∂θ
        
        # Current components (Ampère's law in cylindrical coordinates)
        Jr = ( -grad_Bt_dtheta ) / self.mu0  # Jr = (1/μ₀)(∂Bθ/∂z - ∂Bz/∂θ) ≈ 0 (忽略∂Bz/∂θ)
        Jp = ( grad_Bt_dr ) / self.mu0       # Jθ = (1/μ₀)(∂Bz/∂r - ∂Br/∂z) ≈ ∂Bt/∂r
        Jz = (grad_Bp_dr - grad_Br_dtheta) / self.mu0  # Jz = (1/μ₀)(∂Bθ/∂r - ∂Br/∂θ)

        # 2. Full Lorentz force density: |J × B|
        J_cross_B_r = Jp * Bt - Jz * Bp
        J_cross_B_theta = Jz * Br - Jr * Bt
        J_cross_B_z = Jr * Bp - Jp * Br
        lorentz_force = torch.sqrt(J_cross_B_r**2 + J_cross_B_theta**2 + J_cross_B_z**2 + self.eps)

        # 3. Other physics features (unchanged)
        flux = Br.abs()
        grad_br_dr = F.conv2d(Br, self.sobel_r, padding=1) / 8.0
        grad_br_dtheta = F.conv2d(Br, self.sobel_theta, padding=1) / 8.0
        vert_grad = torch.sqrt(grad_br_dr**2 + grad_br_dtheta**2 + self.eps)
        
        grad_bp_dr = F.conv2d(Bp, self.sobel_r, padding=1) / 8.0
        grad_bp_dtheta = F.conv2d(Bp, self.sobel_theta, padding=1) / 8.0
        grad_bt_dr = F.conv2d(Bt, self.sobel_r, padding=1) / 8.0
        grad_bt_dtheta = F.conv2d(Bt, self.sobel_theta, padding=1) / 8.0
        horiz_grad = torch.sqrt(
            grad_bp_dr**2 + grad_bp_dtheta**2 + 
            grad_bt_dr**2 + grad_bt_dtheta**2 + self.eps
        )

        return torch.cat([lorentz_force, flux, Jz, vert_grad, horiz_grad], dim=1)
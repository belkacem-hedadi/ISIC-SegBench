import torch
import torch.nn.functional as F

def selective_scan_fn(u, delta, A, B, C, D=None, z=None, delta_bias=None, delta_softplus=False, return_last_state=False):
    """
    A pure PyTorch implementation of selective scan for compatibility.
    """
    dtype = u.dtype
    u = u.float()
    delta = delta.float()
    if delta_bias is not None:
        # Handle potential broadcasting issues
        if delta_bias.dim() == 1:
            delta = delta + delta_bias.view(1, -1, 1)
        else:
            delta = delta + delta_bias
            
    if delta_softplus:
        delta = F.softplus(delta)
    
    batch, dim, L = u.shape
    dstate = A.shape[1]
    
    # Discretize A: (D, N) -> (B, D, L, N)
    deltaA = torch.exp(delta.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(2)) 
    
    # Discretize B: B can be (B, N, L) or (B, G, N, L)
    if B.dim() == 3:
        # (B, N, L) -> (B, 1, N, L) -> (B, D, L, N)
        deltaB_u = delta.unsqueeze(-1) * B.unsqueeze(1).transpose(2, 3) * u.unsqueeze(-1)
    else:
        # (B, G, N, L) -> (B, D, L, N)
        G = B.shape[1]
        B = B.repeat_interleave(dim // G, dim=1)
        deltaB_u = delta.unsqueeze(-1) * B.transpose(2, 3) * u.unsqueeze(-1)
    
    hs = []
    h = torch.zeros(batch, dim, dstate, device=u.device, dtype=torch.float32)
    for i in range(L):
        h = deltaA[:, :, i] * h + deltaB_u[:, :, i]
        
        # C can be (B, N, L) or (B, G, N, L)
        if C.dim() == 3:
            y = (h * C[:, :, i].unsqueeze(1)).sum(dim=-1)
        else:
            G = C.shape[1]
            Ci = C[:, :, :, i].repeat_interleave(dim // G, dim=1)
            y = (h * Ci).sum(dim=-1)
        hs.append(y)
    
    y = torch.stack(hs, dim=2) # (B, D, L)
    
    if D is not None:
        y = y + u * D.view(1, -1, 1)
    
    if z is not None:
        y = y * F.silu(z.float())
        
    return y.to(dtype)

def selective_scan_ref(*args, **kwargs):
    return selective_scan_fn(*args, **kwargs)

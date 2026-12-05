import torch


def linear_schedule_64(T: int, beta_1: float, beta_T: float) -> dict:
    betas = torch.linspace(beta_1, beta_T, T, dtype=torch.float64)
    alphas = 1.0 - betas
    abar = torch.cumprod(alphas, 0)
    abar_prev = torch.cat([torch.ones(1, dtype=torch.float64), abar[:-1]])
    post_var = betas * (1.0 - abar_prev) / (1.0 - abar)       # phương sai posterior beta~_t
    return dict(betas=betas, alphas=alphas, abar=abar, post_var=post_var)
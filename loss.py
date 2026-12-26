import torch
import torch.nn as nn


class MILRankingLoss(nn.Module):
    def __init__(self, lambda_smooth=8e-5, lambda_sparse=8e-5):
        super(MILRankingLoss, self).__init__()
        self.lambda_smooth = lambda_smooth
        self.lambda_sparse = lambda_sparse

    def forward(self, anomaly_scores, normal_scores):
        anom_max = anomaly_scores.max(dim=1).values
        norm_max = normal_scores.max(dim=1).values

        ranking_loss = torch.mean(torch.clamp(1 - anom_max + norm_max, min=0))
        smoothness = torch.mean(torch.diff(anomaly_scores, dim=1) ** 2)
        sparsity = torch.mean(anomaly_scores)

        return (
            ranking_loss
            + self.lambda_smooth * smoothness
            + self.lambda_sparse * sparsity
        )

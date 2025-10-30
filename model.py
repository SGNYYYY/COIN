import torch
import torch.nn.functional as F
import torch.nn as nn
def c_triplet_loss(X, Y, margin=0.4):
    # Normalize X and Y (for cosine similarity)
    X = F.normalize(X, dim=-1)
    Y = F.normalize(Y, dim=-1)

    # Compute pairwise distances
    dist = torch.cdist(X, Y, p=2)

    # For each X[i], select nearest Y[j] as positive
    positive_indices = dist.argmin(dim=1)
    positives = torch.gather(dist, 1, positive_indices.view(-1, 1)).squeeze()

    # For each X[i], select furthest Y[k] as negative
    negative_indices = dist.argmax(dim=1)
    negatives = torch.gather(dist, 1, negative_indices.view(-1, 1)).squeeze()

    # Compute Triplet Loss
    loss = F.relu(positives - negatives + margin).mean()
    return loss

def add_binomial_noise(x, p=0.2):
    """
    给每个基因表达值添加二项分布噪声
    x: 输入张量（如基因表达矩阵）
    p: 添加噪声的概率
    """
    noise = torch.bernoulli(torch.full_like(x, p))  # 生成0/1噪声
    x_noisy = x + noise
    return x_noisy

class FX(nn.Module):
    def __init__(self, dropout_rate, input_dim, h_dim, z_dim):
        super(FX, self).__init__()
        self.EnE = torch.nn.Sequential(
            nn.Linear(input_dim, h_dim),
            nn.BatchNorm1d(h_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate))
    def forward(self, x):
        output = self.EnE(x)
        #print(output.shape)    ####torch.Size([32, 512]), torch.Size([8, 512])
        return output

class MTLP(nn.Module):    ### drug response predictor ###
    def __init__(self, dropout_rate, h_dim, z_dim):
        super(MTLP, self).__init__()
        print("{} and {}".format(h_dim, z_dim))
        self.Sh = nn.Linear(h_dim, z_dim)
        self.bn1 = nn.BatchNorm1d(z_dim)
        self.Drop = nn.Dropout(p=dropout_rate)
        self.Predictor = nn.Sequential(
            nn.Linear(z_dim, z_dim),
            nn.Dropout(p=dropout_rate),
            nn.LeakyReLU(),
            nn.Linear(z_dim, z_dim),
            nn.Dropout(p=dropout_rate),
            nn.LeakyReLU(),
            nn.Linear(z_dim, z_dim),
            nn.Dropout(p=dropout_rate),
            nn.LeakyReLU(),
            nn.Linear(z_dim, 1),
            nn.Sigmoid())

    def forward(self, X):
        ZX = F.relu(self.Drop(self.bn1(self.Sh((X)))))
        yhat = self.Predictor(ZX)
        return yhat


# decoder , reconstruct feature
class Decoder(nn.Module):
    def __init__(self, dropout_rate, input_dim, h_dim):
        super(Decoder, self).__init__()
        self.Dec = nn.Sequential(
            nn.Linear(h_dim, input_dim),
            nn.BatchNorm1d(input_dim),
            nn.ReLU(),
            nn.Dropout(p=dropout_rate)
        )
    def forward(self, x):
        output = self.Dec(x)
        return output
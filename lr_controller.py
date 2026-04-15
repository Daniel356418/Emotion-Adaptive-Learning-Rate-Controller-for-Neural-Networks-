import torch
import torch.nn as nn

class LRController(nn.Module):
    def __init__(self):
        super(LRController, self).__init__()

        # Lightweight neural controller
        # Input: [emotion_score, loss, loss_delta]
        # Output: learning-rate multiplier
        self.model = nn.Sequential(
            nn.Linear(3, 16),
            nn.ReLU(),

            nn.Linear(16, 8),
            nn.ReLU(),

            nn.Linear(8, 1),
            nn.Sigmoid()   # ensures output in [0, 1]
        )

    def forward(self, x):
        """
        x shape: [batch_size, 3]
        Output: learning-rate multiplier in range [0.5, 1.5]
        """
        return 0.5 + self.model(x)


# ------------------- TEST BLOCK -------------------
if __name__ == "__main__":
    controller = LRController()

    # Simulated NORMALIZED inputs
    # emotion_score ∈ [-1, 1]
    # loss ∈ [0, 1]
    # loss_delta ∈ [-1, 1]
    test_input = torch.tensor([[0.8, 0.6, -0.1]], dtype=torch.float32)

    with torch.no_grad():
        lr_multiplier = controller(test_input)

    print("LR Multiplier:", lr_multiplier.item())

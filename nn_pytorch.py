import time 
import math
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim


torch.manual_seed(1);

TRAIN_SIZE = 1000 #number of images we are actually using for training?
epochs = 10 # number of iterations of training
learning_rate = 1e-2 # the leap in weight changes 
batch_size = 8 # number of images we take per forward feed

torch.set_float32_matmul_precision("high") # enables tensorFloat-32 for improved compatible on GPU, 
#basically uses the tensor cores in the GPU for arthematic logic

X_train_np = np.fromfile("data/X_train.bin", dtype=np.float32).reshape(
60000, 784)
y_train_np = np.fromfile("data/y_train.bin", dtype=np.int32)
X_test_np = np.fromfile("data/X_test.bin", dtype=np.float32).reshape(
10000, 784)
y_test_np = np.fromfile("data/y_test.bin", dtype=np.int32)



mean, std = 0.1307, 0.3081 #3
X_train_np = (X_train_np - mean) / std
X_test_np = (X_test_np - mean) / std

train_data = torch.from_numpy(X_train_np[:TRAIN_SIZE].reshape(-1, 1, 28, 28)).to("cuda")
#converts numpy arrays to PyTorch tensors and moves them to GPU immediately
train_labels = torch.from_numpy(y_train_np[:TRAIN_SIZE]).long().to("cuda")
test_data = torch.from_numpy(X_test_np.reshape(-1, 1, 28, 28)).to("cuda")
test_labels = torch.from_numpy(y_test_np).long().to("cuda")


class MLP(nn.Module):
    def __init__(self, in_features, hidden_features, num_classes):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(in_features, hidden_features) #input layer to hidden layer connections
        self.relu = nn.ReLU() # activation function
        self.fc2 = nn.Linear(hidden_features, num_classes) #hidden feature layer to output layer

    def forward(self, x):
        x = x.reshape(batch_size, 28 * 28) #1
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        return x


model = MLP(in_features=784, hidden_features=256, num_classes=10).to("cuda")


with torch.no_grad(): # this block of code is not counted in the backward grad operations
    fan_in_fc1 = model.fc1.weight.size(1) #3
    scale_fc1 = (6.0 / fan_in_fc1) ** 0.5
    model.fc1.weight.uniform_(-scale_fc1, scale_fc1)
    model.fc1.bias.zero_()

    fan_in_fc2 = model.fc2.weight.size(1) #4
    scale_fc2 = (6.0 / fan_in_fc2) ** 0.5
    model.fc2.weight.uniform_(-scale_fc2, scale_fc2)
    model.fc2.bias.zero_()

    # basically initializing the initial weights of the input layer


criterion = nn.CrossEntropyLoss() #calculating the loss
optimizer = optim.SGD(
    model.parameters(),
    lr= learning_rate
)
timing_stats = {
    "data_loading": 0.0,
    "forward": 0.0,
    "loss_computation": 0.0,
    "backward": 0.0,
    "weight_updates": 0.0
}

epoch_losses = []

def train_timed(model, criterion, optimizer, epoch, timing_stats,
epoch_losses):
    model.train()
    epoch_loss = 0.0
    iters_per_epoch = math.ceil(TRAIN_SIZE / batch_size)

    for i in range(iters_per_epoch):
        data_start = time.time()
        data = train_data[i * batch_size : (i + 1) * batch_size]
        target = train_labels[i * batch_size : (i + 1) * batch_size]
        data_end = time.time()
        timing_stats['data_loading'] += data_end -data_start #1

        optimizer.zero_grad()

        forward_start = time.time()
        outputs = model(data)
        forward_end = time.time()
        timing_stats['forward'] += forward_end -forward_start #2

        loss_start = time.time()
        loss = criterion(outputs, target)
        epoch_loss += loss.item()
        loss_end = time.time()
        timing_stats['loss_computation'] += loss_end -loss_start #3

        backward_start = time.time()
        loss.backward()
        backward_end = time.time()
        timing_stats['backward'] += backward_end -backward_start #4

        update_start = time.time()
        optimizer.step()
        optimizer.zero_grad()
        update_end = time.time()
        timing_stats['weight_updates'] += update_end - update_start #5

    epoch_losses.append(epoch_loss / iters_per_epoch) 
    

for epoch in range(epochs):
    train_timed(
        model,
        criterion,
        optimizer,
        epoch,
        timing_stats,
        epoch_losses
    )

    print(f"Epoch [{epoch + 1}/{epochs}], "
          f"Loss: {epoch_losses[-1]:.4f}")

print("\n--- Training Timing Statistics ---")

for operation, duration in timing_stats.items():
    print(f"{operation:20s}: {duration:.6f} seconds")

print(f"\nTotal Time: {sum(timing_stats.values()):.6f} seconds")
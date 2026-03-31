import numpy as np
import matplotlib.pyplot as plt
sqft  = np.array([600, 800, 1000, 1200, 1400, 1600, 1800, 2000, 2200, 2400])
price = np.array([150000, 180000, 210000, 240000, 270000, 300000, 330000, 360000, 390000, 420000])
w=0
b=0
learning_rate = 0.0000001
epochs = 1000
N = len(sqft)
loss_history = []
for i in range(epochs):
    predicted_price = w * sqft + b
    error = predicted_price - price
    loss = (error ** 2).mean()
    dw = (2 / N) * (error * sqft).sum()
    db = (2 / N) * error.sum()
    w = w - learning_rate * dw
    b = b - learning_rate * db
    loss_history.append(loss)
print("Training complete!")
print(f"Learned equation:  price = {w:.2f} x sqft + {b:.2f}")
plt.plot(loss_history)
plt.title("Loss vs Epoch")
plt.xlabel("Epoch (how many times we learned)")
plt.ylabel("Loss (how wrong the model is)")
plt.show()
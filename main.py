import numpy as np

inputs = np.array([
    [0,0],
    [0,1],
    [1,0],
    [1,1]
])

y_true = np.array([
    [0],
    [1],
    [1],
    [0]
])

np.random.seed(10)
w1 = np.random.randn(2,3)
b1 = np.zeros((1,3))
w2 = np.random.randn(3,1)
b2 = np.zeros((1,1))

learning_rate = 0.5

def sigmoid(z) :
    return 1 / ( 1 + np.exp(-z))

def sigmoid_derivative(a) :
    return a * ( 1 - a)

for epoch in range(10000) :
    z1 = np.dot(inputs , w1) + b1
    a1 = sigmoid(z1)
    z2 = np.dot(a1, w2 ) + b1
    y_pred = sigmoid(z2)

    loss_func = np.mean((y_true - y_pred)**2)

    d_z2 = (y_pred - y_true) * sigmoid_derivative(y_pred)
    d_w2 = np.dot(a1.T,d_z2)
    d_b2 = np.sum(d_z2, axis=0, keepdims=True)

    d_z1 = np.dot(d_z2, w2.T) * sigmoid_derivative(d_b2)
    d_w1 = np.dot(inputs.T, d_z1)
    d_b1 = np.sum(d_z1, axis=0, keepdims=True)

    w1 -= learning_rate * d_w1
    b1 -= learning_rate * d_b1
    w2 -= learning_rate * d_w2
    b2 -= learning_rate * d_b2

print("LOSS", round(loss_func))
print("Predictions : ", round(y_pred,2))
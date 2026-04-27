import numpy as np
import pandas as pd
from matplotlib import pyplot as plt

data = pd.read_csv("dataset/mnist_test.csv")
data = np.array(data)
m, n = data.shape
np.random.shuffle(data)

train_data = data[0:int(0.8*m),:] #takes 80% of rows and all columns
val_data = data[int(0.8*m):m,:] #int(0.8 * 100) = 80  => data[80:100, :] and all columns

X_train = data[:,:-1]
Y_train = data[:,-1]


def init_params():
    W1 = np.random.rand(10,784) - 0.5
    B1 = np.random.rand(10,1) - 0.5
    W2 = np.random.rand(10,10) - 0.5
    B2 = np.random.rand(10,1) - 0.5
    return W1, B1, W2,B2
def ReLU(x):
    return np.maximum(x,0)

def softmax(x):
    return np.exp(x)/sum(np.exp(x))
def one_hot_converter(Y):
    one_hot_Y = np.zeros((Y.size, Y.max() +1))
    one_hot_Y[np.arange(Y.size),Y] = 1
    return one_hot_Y.T

def get_prediction(A2):
    return np.argmax(A2,0)

def get_accuracy(prediction,Y):
    return np.sum(prediction == Y )/ Y.size

def forward_prop(W1, B1, W2,B2, X):
    Z1 = W1.dot(X) + B1
    A1 = ReLU(Z1)
    Z2 = W2.dot(A1) + B2
    A2 = softmax(Z2)
    return Z1, A1, Z2, A2
def back_prop(Z1, A1, Z2, A2,W1, B1, W2,B2, X,Y):
    one_hot_Y = one_hot_converter(Y)
    dZ2 = A2 - one_hot_Y
    dW2 = 1 / m * dZ2.dot(A1.T)
    dB2 = 1/m * np.sum(dZ2)
    dZ1 = W2.T.dot(dZ2) * (Z1 > 0)
    dW1 = 1 / m * dZ1.dot(X.T)
    dB1 = 1 / m * np.sum(dZ1)



    return  dW2, dB2, dW1, dB1
def upd_prop(W1, B1, W2, B2, dW1,dW2,dB1,dB2, lr):
    W1 = W1 - lr * dW1
    B1 = B1 - lr * dB1
    W2 = W2 - lr * dW2
    B2 = B2 - lr * dB2

    return W1, B1, W2, B2

def gradient_descent(X,Y,alpha,iterations):
    W1, B1, W2, B2 = init_params()


    for i in iterations:
        Z1, A1, Z2, A2 = forward_prop(W1, B1, W2, B2, X)
        dW2, dB2, dW1, dB1 = back_prop(Z1, A1, Z2, A2, W1, B1, W2, B2, X,Y)
        W1, B1, W2, B2 = upd_prop(W1, B1, W2, B2, dW1,dW2,dB1,dB2, alpha)

        if(i%20==0):
            print("iteration:",i)
            print("Accuracy : " , get_accuracy(get_prediction(A2), Y))
            return W1, B1, W2, B2



W1, B1, W2, B2 = gradient_descent(X_train,Y_train,0.1,100)
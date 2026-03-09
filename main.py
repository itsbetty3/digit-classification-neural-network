import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

#隱藏層的activation function
def ReLU(n):
    return np.maximum(0, n)
#ReLU'，計算delta1時需要使用到
def ReLU_(n):
    return np.where(n > 0, 1, 0)
#輸出層的activation function
def softmax(n):
    sums = []
    for i in range(n.shape[1]):
        sums += [sum(np.exp(n[:, i]))]
    s = np.exp(n) / np.array(sums)
    return s
#loss function
def cross_entropy(y, a):
    return -np.sum(y * np.log(a+1e-7)) #加上1e-7是為了防止有log(0)的情況發生

#將labels轉換成One-Hot Vector
def one_hot_encode(y, category_num = 4):
    #把類別0、3、8、9分別轉成0、1、2、3
    for i in range(len(y)):
        if y[i] == 0:
            y[i] = 0
        elif y[i] == 3:
            y[i] = 1
        elif y[i] == 8:
            y[i] = 2
        elif y[i] == 9:
            y[i] = 3
    
    N = y.shape[0]
    one_hot = np.zeros((N, category_num))
    one_hot[np.arange(N), y.flatten()] = 1
    return one_hot.reshape(N, category_num)

#處理train.csv的資料
train = pd.read_csv("./train.csv")
#train中的資料，取出前80%存入temp_train，取出後20%存入temp_validation
temp_train = train.iloc[:int(len(train) * 0.8)]
temp_validation = train.iloc[int(len(train) * 0.8):]
#處理訓練集的資料，將類別存入train_label，pixels存入train_pixels
train_label = np.array(temp_train['label'])
train_label = train_label.reshape(-1, 1)
train_pixels = np.array(temp_train.iloc[:, 1:])
train_pixels = train_pixels.reshape(-1, 784)
#處理驗證集的資料，將類別存入validation_label，pixels存入validation_pixels
validation_label = np.array(temp_validation['label'])
validation_label = validation_label.reshape(-1, 1)
validation_pixels = np.array(temp_validation.iloc[:, 1:])
validation_pixels = validation_pixels.reshape(-1, 784)

#超參數設定
epoch = 0 #最終世代數
max_epoch = 300 #最大世代數
lr = 0.0003 #learning rate 學習率，命名為lr
mini_batch_size = 32 #Mini-Batch，批次大小
train_size = train_pixels.shape[0] #訓練集的大小
validation_size = validation_pixels.shape[0] #驗證集的大小
train_batch_num = train_size // mini_batch_size #訓練集在做Mini-Batch要跑的迴圈大小
validation_batch_num = validation_size // mini_batch_size #驗證集在做Mini-Batch要跑的迴圈大小
average_loss = 0.02 #訓練集的錯誤度量
layers = 3 #總layer數量
layer0_neurons = 784 #輸入層layer0的神經元個數
layer1_neurons = 8 #隱藏層layer1的神經元個數
layer2_neurons = 4 #輸出層layer2的神經元個數
#設定w1、b1、w2、b2
np.random.seed(5)
w1 = np.random.uniform(-0.1, 0.1, (layer1_neurons, layer0_neurons))            
b1 = np.random.uniform(-0.1, 0.1, (layer1_neurons, 1)) 

w2 = np.random.uniform(-0.1, 0.1, (layer2_neurons, layer1_neurons))               
b2 = np.random.uniform(-0.1, 0.1, (layer2_neurons, 1))

train_accuracy_values = [] #紀錄Mini-Batch中訓練準確率的list
train_loss_values = [] #紀錄Mini-Batch中訓練集的loss的list
validation_accuracy_values = [] #紀錄Mini-Batch中驗證準確率的list
validation_loss_values = [] #紀錄Mini-Batch中驗證集的loss的list

#開始進行運算
while epoch < max_epoch:
    
    epoch += 1
    train_loss = 0 #紀錄訓練集在Mini-Batch中的loss
    train_accuracy_count = 0 #紀錄訓練集在Mini-Batch中的準確次數
    
    #每次做Mini-Batch之前都先將資料打亂
    np.random.seed(0)
    indices = np.arange(len(train_pixels))
    np.random.shuffle(indices)
    train_pixels = np.array(train_pixels)[indices]
    train_label = np.array(train_label)[indices]
    
    for i in range(train_batch_num):
        #每一次取出大小為mini_batch_size的訓練集資料做訓練
        batch_start = i * mini_batch_size
        batch_end = batch_start + mini_batch_size
        batch_pixels = np.array(train_pixels[batch_start:batch_end])
        batch_label = np.array(train_label[batch_start:batch_end])
        
        y_batch = one_hot_encode(batch_label) #轉換為One-Hot Vector
        a0 = batch_pixels 
        
        #forward propagation
        n1 = np.matmul(w1, a0.T) + b1
        a1 = ReLU(n1)
        n2 = np.matmul(w2, a1) + b2
        a2 = softmax(n2)
        
        #backward propagation
        delta2 = a2.T - y_batch
        delta1 = np.matmul(w2.T, delta2.T) * ReLU_(n1)
        
        pred = np.argmax(a2.T, axis=1).reshape(-1, 1) #得到預測結果的最大值位置
        y = np.argmax(y_batch, axis=1).reshape(-1, 1) #得到訓練集中的類別的最大值位置
        #比較最大值位置是否一樣，一樣則紀錄在訓練準確次數中
        for j in range(mini_batch_size):
            if pred[j] == y[j]:
                train_accuracy_count += 1
        #計算loss值
        batch_loss = 0
        for j in range(mini_batch_size):
            batch_loss += cross_entropy(y_batch.T[:, j], a2[:, j])
        train_loss += float(batch_loss)
        #update parameters
        w1 = w1 - lr * np.matmul(delta1, a0) / mini_batch_size
        delta1 = np.mean(delta1, axis=1).reshape(layer1_neurons, 1)
        b1 = b1 - lr * delta1
        
        w2 = w2 - lr * np.matmul(delta2.T, a1.T) / mini_batch_size
        delta2 = np.mean(delta2, axis=0).reshape(layer2_neurons, 1)
        b2 = b2 - lr * delta2
        
    #對驗證集做運算
    validation_loss = 0 #紀錄驗證集在Mini-Batch中的loss
    validation_accuracy_count = 0 #紀錄驗證集在Mini-Batch中的準確次數
    
    for i in range(validation_batch_num):
        #每一次取出大小為mini_batch_size的驗證集資料做驗證
        batch_start = i * mini_batch_size
        batch_end = batch_start + mini_batch_size
        batch_pixels = np.array(validation_pixels[batch_start:batch_end])
        batch_label = np.array(validation_label[batch_start:batch_end])
        
        validation_y = one_hot_encode(batch_label) #轉換為One-Hot Vector
        validation_a0 = batch_pixels
        #計算出validation_a2的過程
        validation_n1 = np.matmul(w1, validation_a0.T) + b1
        validation_a1 = ReLU(validation_n1)
        validation_n2 = np.matmul(w2, validation_a1) + b2
        validation_a2 = softmax(validation_n2)
        
        validation_pred = np.argmax(validation_a2.T, axis=1).reshape(-1, 1) #得到預測結果的最大值位置
        validation_y_target = np.argmax(validation_y, axis=1).reshape(-1, 1) #得到驗證集中的類別的最大值位置
        #比較最大值位置是否一樣，一樣則紀錄在驗證準確次數中
        for j in range(mini_batch_size):
            if validation_pred[j] == validation_y_target[j]:
                validation_accuracy_count += 1
        #計算loss值
        batch_loss = 0   
        for j in range(mini_batch_size):
            batch_loss += cross_entropy(validation_y.T[:, j], validation_a2[:, j])
        validation_loss += float(batch_loss)
        
    #每跑完一次世代，分別計算出訓練準確率、訓練loss值、驗證準確率和驗證loss值，並存入個別的list中
    train_accuracy_values += [train_accuracy_count / train_size]
    train_loss_values += [train_loss / train_size]
    validation_accuracy_values += [validation_accuracy_count / validation_size]
    validation_loss_values += [validation_loss / validation_size]
    
    #設立終止條件（訓練loss值小於錯誤度量
    if train_loss_values[-1] < average_loss:
        break
    
#計算最終訓練準確率
train_total = 0
for i in range(len(train_accuracy_values)):
     train_total += train_accuracy_values[i]
train_accuracy = train_total / len(train_accuracy_values) * 100
#計算最終驗證準確率
validation_total = 0
for i in range(len(validation_accuracy_values)):
     validation_total += validation_accuracy_values[i]
validation_accuracy = validation_total / len(validation_accuracy_values) * 100

#資料輸出
print(f"Layers:{layers}")
print("Each_Layer_neurons:")
print(f"Layer0:{layer0_neurons}")
print(f"Layer1:{layer1_neurons}")
print(f"Layer2:{layer2_neurons}")
print(f"Max Epoch: {epoch}")
print(f"Learning Rate: {lr}")
print(f"Mini Batch size: {mini_batch_size}")
print(f"Train accuracy:{train_accuracy:.2f}%")
print(f"Validation accuracy:{validation_accuracy:.2f}%")

#預測test的類別
test = pd.read_csv("./test.csv")
test_a0 = np.array(test)

#計算出test_a2的過程
test_n1 = np.matmul(w1, test_a0.T) + b1
test_a1 = ReLU(test_n1)
test_n2 = np.matmul(w2, test_a1) + b2
test_a2 = softmax(test_n2)

test_pred = np.argmax(test_a2.T, axis=1).reshape(-1, 1) #得到預測結果的最大值位置
with open('test_output.txt', 'w') as file:
    #把最大值位置分別對應成正確的類別
    for i in range(test_pred.shape[0]):
        if test_pred[i] == [0]:
            print('0', file=file)
        elif test_pred[i] == [1]:
            print('3', file=file)
        elif test_pred[i] == [2]:
            print('8', file=file)
        elif test_pred[i] == [3]:
            print('9', file=file)
#處理並輸出圖表
plt.plot(range(1, len(train_loss_values)+1), train_loss_values)
plt.plot(range(1, len(validation_loss_values)+1), validation_loss_values)
plt.xlabel('Epoch') #設定x軸的label
plt.ylabel('Loss') #設定y軸的label
plt.legend(["train - cross entropy", "validation - cross entropy"], loc = "upper right")
plt.savefig('./output.png') #儲存圖片
plt.clf() #關閉圖片
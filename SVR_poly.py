#!/usr/bin/python
# -*- coding:utf-8 -*-
import numpy as np
import matplotlib as mpl
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn import svm
import time

start_time = time.time()

if __name__ == "__main__":
    # pandas读入
    data = pd.read_csv('SSDVA_shift22.csv')
    x = data[['Current']]
    y = data['Freq22']
    print(x)
    print(y)
    # # 生成等间距的索引划分数据集
    indices = np.linspace(0, len(x) - 1, num=4, dtype=int)

    # 使用索引划分数据集
    x_train = x.loc[indices]
    y_train = y.loc[indices]
    x_test = x.drop(indices)
    y_test = y.drop(indices)

    # 选用高斯核函数的SVM
    svr_rbf = svm.SVR(kernel='rbf', gamma=0.5, C=50)
    # 拟合函数
    svr_rbf.fit(x_train, y_train.ravel())

    # 打印SVR模型的参数
    print("SVR Model Parameters:")
    print(f"Kernel: {svr_rbf.kernel}")
    print(f"C: {svr_rbf.C}")
    print(f"Gamma: {svr_rbf.gamma}")
    print(f"Epsilon: {svr_rbf.epsilon}")
    print(f"Degree: {svr_rbf.degree}")
    print(f"Coef0: {svr_rbf.coef0}")
    print(f"Tol: {svr_rbf.tol}")
    print(f"Shrinking: {svr_rbf.shrinking}")
    print(f"Cache Size: {svr_rbf.cache_size}")
    print(f"Verbose: {svr_rbf.verbose}")
    print(f"Max Iter: {svr_rbf.max_iter}")

    # 在测试集进行预测
    y_hat = svr_rbf.predict(x_test)  # 在测试集进行预测

    end_time = time.time()
    execution_time = end_time - start_time
    mse = np.average((y_hat - y_test) ** 2)  # Mean Squared Error
    rmse = np.sqrt(mse)  # Root Mean Squared Error
    print('MSE = ', mse)
    print('RMSE = ', rmse)
    print('train_R2 = ', svr_rbf.score(x_train, y_train.ravel()))
    print('test_R2 = ', svr_rbf.score(x_test, y_test.ravel()))

    # 作图
    mpl.rcParams['font.sans-serif'] = [u'simHei']
    mpl.rcParams['axes.unicode_minus'] = False
    # 绘图
    fig, ax = plt.subplots(figsize=(4, 3), facecolor='w')
    ax.tick_params(direction='in')
    plt.rcParams['font.sans-serif'] = ['Times New Roman']

    # 使用 .values 获取 NumPy 数组
    ax.plot(x_train['Current'].values, y_train.values, 'ko', linewidth=1, label='train data', markersize=4)
    ax.plot(x_test['Current'].values, y_test.values, 'k^', linewidth=1, label='test data', markersize=4)
    ax.plot(x_test['Current'].values, y_hat, 'r^', linewidth=1, label='SVR model', markersize=4)

    plt.legend()
    plt.show()
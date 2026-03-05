import numpy as np
import matplotlib.pyplot as plt
import time

def Jacobi(N, A, B, x):

    D = np.diag(A)  
    L = np.tril(A, -1)
    U = np.triu(A, 1)
    iterations = 0

    M = -np.dot((np.diag(1 / D)), (L + U))
    w = np.dot((np.diag(1 / D)), B)

    r_norm = []
    i_norm = np.linalg.norm(np.dot(A, x) - B)
    
    r_norm.append(i_norm)

    start_time = time.time()
    while i_norm > 1e-9 and i_norm < 1e9:
        x = np.dot(M, x) + w
        i_norm = np.linalg.norm(np.dot(A, x) - B)
        r_norm.append(i_norm)
        iterations += 1

    exe_time = time.time() - start_time

    # plt.figure(figsize=(10, 6))
    # plt.plot(range(iterations + 1), r_norm, label='Jacobi')
    # plt.yscale('log')
    # plt.xlabel('Iteration')
    # plt.ylabel('Residual Norm')
    # plt.title('Jacobi Method Convergence')
    # plt.legend()
    # plt.grid()

    return iterations, r_norm, exe_time

def Gauss_Seidel(N, A, B, x):

    # D = np.diag(A)  
    # L = np.tril(A, -1)
    # U = np.triu(A, 1)
    iterations = 0

    # T = (D + L)

    # w = np.dot((np.diag(1 / D)), B)

    r_norm = []
    i_norm = np.linalg.norm(np.dot(A, x) - B)
    r_norm.append(i_norm)
    
    start_time = time.time()
    while i_norm > 1e-9 and i_norm < 1e9:
        # x = -np.dot(((1 / T)), np.dot(U, x)) + w
        for i in range(N):
            sum1 = np.dot(A[i, :i], x[:i])
            sum2 = np.dot(A[i, i + 1:], x[i + 1:])
            x[i] = (B[i] - sum1 - sum2) / A[i, i]

        i_norm = np.linalg.norm(np.dot(A, x) - B)
        r_norm.append(i_norm)
        iterations += 1

    exe_time = time.time() - start_time

    # plt.figure(figsize=(10, 6))
    # plt.plot(range(iterations + 1), r_norm, label='Gauss-Seidel')
    # plt.yscale('log')
    # plt.xlabel('Iteration')
    # plt.ylabel('Residual Norm')
    # plt.title('Gauss-Seidel Method Convergence')
    # plt.legend()
    # plt.grid()

    return iterations, r_norm, exe_time

#metoda stanisława Loux zwana LU
def LU(N, A, B, x):

    U = np.zeros((N, N))
    L = np.zeros((N, N))

    start_time = time.time()
    
    # doolittle's method
    for i in range(N):
        for j in range(i, N):
            U[i, j] = A[i, j] - np.dot(L[i, :i], U[:i, j])
        for j in range(i + 1, N):
            L[j, i] = (A[j, i] - np.dot(L[j, :i], U[:i, i])) / U[i, i]
        L[i, i] = 1


    y = np.zeros(N)
    for i in range(N):
        y[i] = B[i] - np.dot(L[i, :i], y[:i])


    for i in range(N - 1, -1, -1):
        x[i] = (y[i] - np.dot(U[i, i + 1:], x[i + 1:])) / U[i, i]

    residuum = np.linalg.norm(np.dot(A, x) - B)

    exe_time = time.time() - start_time
    
    return residuum, exe_time

        


import numpy as np
import math
import matplotlib.pyplot as plt
import time

from solutions import Jacobi, Gauss_Seidel, LU

N = 1236
a1 = 9
a2 = a3 = -1
f = 7
a1_c = 3
a2_c = a3_c = -1

def zadanieA():
    main_diagonal = [a1] * N
    first_diagonal = [a2] * (N - 1)
    second_diagonal = [a3] * (N - 2)

    A_matrix = np.diag(main_diagonal) + np.diag(first_diagonal, k=-1) + np.diag(first_diagonal, k=1) + \
                np.diag(second_diagonal, k=-2) + np.diag(second_diagonal, k=2)


    B_matrix = np.zeros(N)
    for i in range(N):
        B_matrix[i] = math.sin(i * f + 1)

    x = np.ones(N)
    return A_matrix, B_matrix, x

def zadanieB(A_matrix, B_matrix, x):
    print("Jacobi:")
    iter_j, r_norm_j, exe_time_j = Jacobi(N, A_matrix, B_matrix, x)
    print("Iteracje:", iter_j, "Norma reszt:", r_norm_j[-1], "Czas:", exe_time_j)
    print("Gauss-Seidel:")
    iter_gs, r_norm_gs, exe_time_gs = Gauss_Seidel(N, A_matrix, B_matrix, x)
    print("Iteracje:", iter_gs, "Norma reszt:", r_norm_gs[-1], "Czas:", exe_time_gs)
    print("LU:")
    print(LU(N, A_matrix, B_matrix, x))

    plt.figure(figsize=(10, 6))
    plt.plot(range(iter_j+1), r_norm_j, label='Jacobi', color='blue', marker='|')
    plt.plot(range(iter_gs+1), r_norm_gs, label='Gauss-Seidel', color='orange', marker='|')
    plt.yscale('log')
    plt.xlabel('Iteration')
    plt.ylabel('Residual Norm')
    plt.title('Zbieżność metod Jacobiego i Gaussa-Seidela')
    plt.legend()
    plt.grid()

def zadanieC():
    main_diagonal_c = [a1_c] * N
    first_diagonal_c = [a2_c] * (N - 1)
    second_diagonal_c = [a3_c] * (N - 2)
    A_matrix_c = np.diag(main_diagonal_c) + np.diag(first_diagonal_c, k=-1) + np.diag(first_diagonal_c, k=1) + \
                np.diag(second_diagonal_c, k=-2) + np.diag(second_diagonal_c, k=2)

    B_matrix_c = np.zeros(N)
    for i in range(N):
        B_matrix_c[i] = math.sin(i * f + 1)

    x_c = np.ones(N)
    print("Jacobi_C:")
    iter_j_c, r_norm_j_c, exe_time_j_c = Jacobi(N, A_matrix_c, B_matrix_c, x_c)
    print("Iteracje:", iter_j_c, "Norma reszt:", r_norm_j_c[-1], "Czas:", exe_time_j_c)
    print("Gauss-Seidel_C:")
    iter_gs_c, r_norm_gs_c, exe_time_gs_c = Gauss_Seidel(N, A_matrix_c, B_matrix_c, x_c)
    print("Iteracje:", iter_gs_c, "Norma reszt:", r_norm_gs_c[-1], "Czas:", exe_time_gs_c)

    
    plt.figure(figsize=(10, 6))
    plt.plot(range(iter_j_c+1), r_norm_j_c, label='Jacobi', color='blue', marker='|')
    plt.plot(range(iter_gs_c+1), r_norm_gs_c, label='Gauss-Seidel', color='orange', marker='|')
    plt.yscale('log')
    plt.xlabel('Iteration')
    plt.ylabel('Residual Norm')
    plt.title('Zbieżność metod Jacobiego i Gaussa-Seidela')
    plt.legend()
    plt.grid()

    return A_matrix_c, B_matrix_c, x_c

def zadanieD(A_matrix_c, B_matrix_c, x_c):
    print("LU_c:")
    print(LU(N, A_matrix_c, B_matrix_c, x_c))

def zadanieE():
    N_values = [100, 500, 1000, 1500, 2000, 3000, 4000]
    times_jacobi = []
    times_gauss_seidel = []
    times_lu = []

    for N in N_values:
        main_diagonal = [a1] * N
        first_diagonal = [a2] * (N - 1)
        second_diagonal = [a3] * (N - 2)

        A_matrix = np.diag(main_diagonal) + np.diag(first_diagonal, k=-1) + np.diag(first_diagonal, k=1) + \
                    np.diag(second_diagonal, k=-2) + np.diag(second_diagonal, k=2)

        B_matrix = np.zeros(N)
        for i in range(N):
            B_matrix[i] = math.sin(i * f + 1)

        x = np.ones(N)

        start_time = time.time()
        iter_j, t1, t2 = Jacobi(N, A_matrix, B_matrix, x)
        times_jacobi.append(time.time() - start_time)
        print("Iteracje:", iter_j, "Czas:", times_jacobi[-1])

        start_time = time.time()
        iter_gs, t1, t2 = Gauss_Seidel(N, A_matrix, B_matrix, x)
        times_gauss_seidel.append(time.time() - start_time)
        print("Iteracje:", iter_gs, "Czas:", times_gauss_seidel[-1])

        start_time = time.time()
        LU(N, A_matrix, B_matrix, x)
        times_lu.append(time.time() - start_time)
        print("Czas:", times_lu[-1])

        print(N)

    plt.figure(figsize=(10, 6))
    plt.plot(N_values, times_jacobi, label='Jacobi', marker='|')
    plt.plot(N_values, times_gauss_seidel, label='Gauss-Seidel', marker='|')
    plt.plot(N_values, times_lu, label='LU', marker='|')
    plt.xlabel('Liczba niewiadomych (N)')
    plt.ylabel('Czas wykonania (s)')
    plt.title('Czas wykonania metod (skala linowa)')
    plt.legend()
    plt.grid()

    plt.figure(figsize=(10, 6))
    plt.plot(N_values, times_jacobi, label='Jacobi', marker='|')
    plt.plot(N_values, times_gauss_seidel, label='Gauss-Seidel', marker='|')
    plt.plot(N_values, times_lu, label='LU', marker='|')
    plt.yscale('log')
    plt.xlabel('Liczba niewiadomych (N)')
    plt.ylabel('Czas wykonania (s)')
    plt.title('Czas wykonania metod (skala logarytmiczna)')
    plt.legend()
    plt.grid()

# A_matrix, B_matrix, x = zadanieA()
# zadanieB(A_matrix, B_matrix, x)
# A_matrix_c, B_matrix_c, x_c = zadanieC()
# zadanieD(A_matrix_c, B_matrix_c, x_c)
zadanieE()

plt.show()



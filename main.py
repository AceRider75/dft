import numpy as np

def dft_matrix(N):
    """
    Compute the NxN Discrete Fourier Transform (DFT) matrix.
    W[k, n] = exp(-j*2*pi*k*n/N)
    """
    n = np.arange(N)
    k = n.reshape((N, 1))
    W = np.exp(-2j * np.pi * k * n / N)
    return W


def unitary_dft_matrix(N):
    """
    Compute the unitary DFT matrix.
    """
    return dft_matrix(N) / np.sqrt(N)


def main():
    N = 4

    # Generate DFT matrix
    W = dft_matrix(N)
    print("DFT Matrix:")
    print(W)

    # Generate unitary DFT matrix
    Wu = unitary_dft_matrix(N)
    print("\nUnitary DFT Matrix:")
    print(Wu)

    # Verify DFT using FFT
    x = np.random.rand(N)
    X_dft = W @ x
    X_fft = np.fft.fft(x)

    print("\nInput Signal:")
    print(x)

    print("\nDFT using matrix multiplication:")
    print(X_dft)

    print("\nDFT using numpy FFT:")
    print(X_fft)

    print("\nVerification:", np.allclose(X_dft, X_fft))


if __name__ == "__main__":
    main()

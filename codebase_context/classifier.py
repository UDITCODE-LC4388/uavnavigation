import numpy as np

def sarle_bimodality_coefficient(x):
    """
    Computes Sarle's Bimodality Coefficient for a 1D array of values.
    BC = (g^2 + 1) / k
    where g is skewness and k is kurtosis.
    A BC close to 1 indicates bimodal data, and a BC close to 0 indicates unimodal data.
    """
    x = np.asarray(x).flatten()
    n = len(x)
    if n < 4:
        return 0.0
    
    mean = np.mean(x)
    std = np.std(x, ddof=1)
    if std == 0:
        return 0.0
        
    m2 = np.mean((x - mean) ** 2)
    m3 = np.mean((x - mean) ** 3)
    m4 = np.mean((x - mean) ** 4)
    
    # Skewness
    g = m3 / (m2 ** 1.5)
    # Kurtosis (uncorrected)
    k = m4 / (m2 ** 2)
    
    # Standard formula BC = (g^2 + 1) / k
    # Some formulations apply sample size corrections:
    # BC_corrected = (g^2 + 1) / (k + (3 * (n-1)**2) / ((n-2) * (n-3)))
    # We will use the standard uncorrected version which is robust for large grids (80x80 = 6400 pixels).
    bc = (g ** 2 + 1) / k
    return float(bc)

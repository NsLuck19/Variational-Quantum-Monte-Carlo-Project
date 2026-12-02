import numpy as np
import matplotlib.pyplot as plt
from numerics import laplacian_3d


# Based on psi(theta,r) = e^(-theta * r), where r is the distance of a point's position from the origin
def wavefunction(position, theta):
    return np.exp(-theta * np.linalg.norm(position))


# Based on v = -1/r
def potential(position):   
    return -1/(np.linalg.norm(position))  



def investigate_laplacian(): # Investigating the implementation of my laplacian function is correct numerically
    
    positions= [np.array([1.0, 0.0, 0.0]), np.array([0.3, 0.4, 0.0]), np.array([1.0, 2.0, -1.0])]
    thetas= [0.8, 1.0, 1.2]
    h= 0.001


    for theta in thetas:
        for position in positions:

            r = np.linalg.norm(position)

            numerical= laplacian_3d(wavefunction, position, h, theta)
            exact= (theta**2 - 2*theta/r) * wavefunction(position, theta)

            print(f"\nPosition= {position}, Theta= {theta}")
            print("Numerical Laplacian: " , numerical)
            print("Exact Laplacian: " , exact)
            print("Absolute Error: ", abs(numerical - exact))



def main():
    investigate_laplacian()


if __name__ == "__main__":
    main()

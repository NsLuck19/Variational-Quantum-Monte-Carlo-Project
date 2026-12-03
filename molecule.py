import numpy as np
import matplotlib.pyplot as plt
from numerics import laplacian_molecule

def nuclear_positions(separation):   # Keeps the positions of our nuclei on the x axis
    q1= np.array([-separation / 2, 0.0, 0.0])
    q2= np.array([separation / 2, 0.0, 0.0])
    return q1, q2

def potential(electron_positions, separation): # Dimensionless potential
    potential_sum= 0
    nuclear= nuclear_positions(separation)

    for i in [0, 1]:
        for j in [0,1]:
            # Terms for potential via electron-nuclei interactions
            potential_term= -1/np.linalg.norm(electron_positions[i] - nuclear[j])
            potential_sum += potential_term

    # Term describing potential due to electron-electron interaction
    potential_sum += 1/np.linalg.norm(electron_positions[0] - electron_positions[1]) 

    # Term describing potential due to nuclei - nuclei interaction
    potential_sum += 1/np.linalg.norm(separation)

    return potential_sum

def wavefunction(electron_positions, theta, separation):
    theta1, theta2, theta3= theta
    q1, q2= nuclear_positions(separation)
    r1, r2= electron_positions

    d11= np.linalg.norm(r1 - q1)
    d12= np.linalg.norm(r1 - q2)
    d21= np.linalg.norm(r2 - q1)
    d22= np.linalg.norm(r2 - q2)

    r12= np.linalg.norm(r1 - r2)

    term_1= np.exp(-theta1 * (d11 + d22))
    term_2= np.exp(-theta1 * (d12 + d21))
    term_3= np.exp(-theta2/(1 + (theta3 * r12)))

    return (term_1 + term_2) * term_3

def local_energy(electron_positions, theta, separation, h= 0.001):
    laplacian= laplacian_molecule(wavefunction, electron_positions, h, theta, separation)

    psi= wavefunction(electron_positions, theta, separation)

    return -0.5 * (laplacian / psi) + potential(electron_positions, separation)


def investigate_potential():
    print("\nTesting whether or not my potential function is correct: ")
    electrons= np.array([[ 0.0, 1.0, 0.0], [0.0, -1.0, 0.0]])
    separation= 2.0

    function_test= potential(electrons, separation)
    expected= 1 - 2 * np.sqrt(2) # Expected based on electrons at (0, 1, 0) and (0, -1, 0), with nuclei separated by 2 units

    print("Potential: ", function_test)
    print("Expected: ", expected)
    print("Absolute difference: ", abs(function_test - expected))


def investigate_wavefunction():
    separation= 2.0

    # First Check
    print("\nTesting with a simple analytical value for comparison:")
    electrons= np.array([[0.0, 1.0, 0.0],[0.0, -1.0, 0.0]]) # Variable describes the positions of electrons in two electron system
    r1= electrons[0]
    r2= electrons[1]
    
    theta= np.array([1.0, 0.0, 0.5])
    
    function_test1= wavefunction(electrons, theta, separation)
    expected= 2 * np.exp(-2 * np.sqrt(2))
    
    print("Wavefunction: ", function_test1)
    print("Expected: ", expected)
    print("Absolute difference: ", abs(expected - function_test1))

    # Second Check
    print("\nTesting if wavefunction is symmetrical under exhange of electrons: ")
    electrons= np.array([[0.2, 0.5, -0.3], [-0.4, 0.1, 0.8]])

    theta= np.array([1.0, 0.5, 0.5])

    original= wavefunction(electrons, theta, separation)
    exchanged= wavefunction(electrons[::-1], theta, 2.0)


    print("Original Wavefunction Value: ", original)
    print("Exchanged Wavefunction Value: ", exchanged)
    print("Electron-exchange difference: ", abs(original - exchanged))


def investigate_laplacian():

    def test_function(positions, theta, separation):  # Testing a function: Ax_1**2  + By_1**2 + Cz_1**2 + Dx_2**2 + Ey_2**2 + Fz_2**2
        weights= np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])

        return np.sum(weights * positions**2)


    positions= np.array([[0.2, -0.3, 0.4], [-0.5, 0.6, 0.7]])

    theta= np.array([1.0, 0.5, 0.5])
    separation= 2.0

    # I accidentally mistyped h as 0.01 and found that it gave a lower absolute error (i did it for the second and fourth order numerical derivatives)
    # This is so that the data is next to eachother, I will be using h= 0.01
    # Note from future: Might've benen just a flke: 0.001 was better when used on the wavefunction
    for h in [0.01, 0.001]: 
        numerical= laplacian_molecule(test_function, positions, h, theta, separation)

        print(f"h= {h}: Laplacian= {numerical}")
        print("Absolute error: ", abs(numerical - 42))


def investigate_local_energy():
    electrons= np.array([[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]])
    theta= np.array([1.0, 0.0, 0.5])
    separation= 2.0

    energy= local_energy(electrons, theta, separation)
    expected= -np.sqrt(2)

    print("\nLocal Energy: ", energy)
    print("Expected: ", expected)
    print("Absolute Difference: ", abs(energy - expected))



    





def main():
    #investigate_potential()
    #investigate_wavefunction()
    #investigate_laplacian()
    investigate_local_energy()
    
    

if __name__ == "__main__":
    main()
import numpy as np
import matplotlib.pyplot as plt
from numerics import laplacian_molecule
from numerics import metropolis_step_molecule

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


def sample_positions(theta, separation, rng, n_samples= 10000, n_burn= 100, proposal_width= 1.0):
    electron_positions= np.array(nuclear_positions(separation), dtype= float)

    electron_positions[0, 1] += 0.5
    electron_positions[1, 1] -= 0.5

    samples= []
    accepted_count = 0

    for step in range(n_burn + n_samples):
        electron_positions, accepted = metropolis_step_molecule(wavefunction, electron_positions,
                                                                 proposal_width, rng, theta, separation)

        if step >= n_burn:
            samples.append(electron_positions.copy())
            accepted_count += int(accepted)


    acceptance_fraction= accepted_count / n_samples

    return np.asarray(samples), acceptance_fraction


def log_wavefunction_derivatives(electron_positions, theta, separation):
        theta1, theta2, theta3= theta
        q1, q2= nuclear_positions(separation)
        r1, r2= electron_positions
    
        d11= np.linalg.norm(r1 - q1)
        d12= np.linalg.norm(r1 - q2)
        d21= np.linalg.norm(r2 - q1)
        d22= np.linalg.norm(r2 - q2)
    
        r12= np.linalg.norm(r1 - r2)

        s1= d11 + d22
        s2= d12 + d21

        a= np.exp(-theta1 * s1)
        b= np.exp(-theta1 * s2)

        derivative1= -(s1 * a + s2 * b)/ (a + b)
        derivative2= -1 / (1 + theta3 * r12)
        derivative3= (theta2 * r12) / (1 + theta3 * r12)**2

        return np.array([derivative1, derivative2, derivative3]) 


def estimate_energy_and_gradient(samples, theta, separation, h= 0.001):
    local_energies= np.array([local_energy(positions, theta, separation, h)
    for positions in samples])

    log_derivatives= np.array([log_wavefunction_derivatives(positions, theta, separation) 
                               for positions in samples])

    energy= np.mean(local_energies)

    gradient= np.zeros(3)

    for i in range(3):
        gradient[i]= 2* np.mean((local_energies - energy) * log_derivatives[:,i])


    return energy, gradient

def optimise_theta(theta_initial, separation, learning_rate= 0.1, gradient_tolerance= 0.01, max_iterations= 100, seed= 42):
    theta= np.array(theta_initial, dtype= float)
    rng= np.random.default_rng(seed)
    
    history= []
    small_gradient_count= 0
    converged= False
    
    for iteration in range(max_iterations):
        samples, acceptance= sample_positions(theta, separation, rng)
    
        energy, gradient= estimate_energy_and_gradient(samples, theta, separation)
    
        history.append([iteration, *theta, energy, *gradient])
    
        print(f"Iteration {iteration}: theta= {theta}, energy= {energy:.8f}, gradient= {gradient}")
    
    
        if np.linalg.norm(gradient) < gradient_tolerance:
            small_gradient_count += 1
    
        else:
            small_gradient_count = 0
    
    
        if small_gradient_count >= 3:
            converged = True
            break
    
        if iteration == max_iterations - 1:
            break
    
        theta_new= theta - learning_rate * gradient
    
        if theta_new[0] <= 0 or theta_new[2] < 0:
            raise ValueError( "Update violates theta1 > 0 or theta3 >= 0,produced a non-positive theta, Try a smaller learning rate")
    
        theta= theta_new
    
    
    return theta, np.asarray(history), converged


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
    # Note from future: Might've benen just a flke: 0.001 was better when used on the wavefunction..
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



def investigate_sampling():
    theta= np.array([1.0, 0.5, 0.5])
    separation= 1.4
    rng= np.random.default_rng(42)

    samples, acceptance= sample_positions(theta, separation, rng)

    print("Sample shape: " ,samples.shape)
    print("Acceptance fraction: ", acceptance)


    fig, (ax_trace, ax_density)= plt.subplots(1, 2, figsize= (11,4))


    ax_trace.plot(samples[:10000, 0, 0], label= "Electron 1", linewidth= 0.7)
    ax_trace.plot(samples[:10000, 1, 0], label= "Electron 2", linewidth= 0.7)
    ax_trace.set_xlabel("Iterations after burn in")
    ax_trace.set_ylabel("Electron x-coordinate")
    ax_trace.set_title("Moleculer metropolis traces")
    ax_trace.legend()


    combined_positions= samples.reshape(-1, 3)

    histogram= ax_density.hist2d(combined_positions[:,0], combined_positions[:,1], bins= 50, density= True,
                          cmap= "viridis")


    q1, q2= nuclear_positions(separation)
    ax_density.scatter([q1[0], q2[0]], [q1[1], q2[1]], marker= "x", color= "white", s= 60)

    ax_density.set_xlabel("x")
    ax_density.set_ylabel("y")
    ax_density.set_aspect("equal")
    ax_density.set_title("Trial-State projected density")

    fig.colorbar(histogram[3], ax= ax_density, label= "Projected electron probability density")

    fig.tight_layout()

    plt.savefig(f"figures/MoleculeTraces_and_Histogram_Diagnostic.png")
    # Image is for: theta= (1.0, 0.5, 0.5), separation= 1.4, seed= 42, n_samples= 10000, n_burns = 100
    # proposal_width (for metropolis range) = 1.0)
    plt.show()


    return samples


def investigate_log_derivatives():
    positions= np.array([[0.2, 0.5, -0.3], [-0.4, 0.1, 0.8]])
    theta= np.array([1.0, 0.5, 0.5])
    separation= 1.4
    delta= 1e-5

    analytical= log_wavefunction_derivatives(positions, theta, separation)

    for j in range(3):
        shift= np.zeros(3)
        shift[j]= delta

        numerical= (np.log(wavefunction(positions, theta + shift, separation)) 
        - np.log(wavefunction(positions, theta - shift, separation))) / (2 * delta)


        print(f"\nParameter theta {j + 1}:")
        print(f"Analytical: {analytical[j]}")
        print(f"Numerical: {numerical}")
        print(f"Absolute difference: {abs(numerical - analytical[j])}")

def investigate_energy_and_gradient():
    theta= np.array([1.0, 0.5, 0.5])
    separation= 1.4
    rng= np.random.default_rng(42)

    samples, acceptance= sample_positions(theta, separation, rng)

    energy, gradient= estimate_energy_and_gradient(samples, theta, separation)

    print(f"Acceptance fraction: {acceptance}")
    print(f"Estimated energy: {energy}")
    print(f"Estimated gradient: {gradient}")



def investigate_optimisation():
    theta_initial= np.array([1.0, 0.5, 0.5])
    

    separation= 1.4

    theta_opt, history, converged= optimise_theta(theta_initial, separation, max_iterations= 500)
    


    print(f"\nFinal parameters: {theta_opt}")
    print(f"Stopping condition satisfied: {converged}")




        



def main():
    #investigate_potential()
    #investigate_wavefunction()
    #investigate_laplacian()
    #investigate_local_energy()

    # Testing sampling, should provide a shape of (10000, 2, 3)
    #investigate_sampling()

    #investigate_log_derivatives()
    #investigate_energy_and_gradient()

    investigate_optimisation()
    # Results of optimisation: theta_opt= [1.18043736 0.30679874 0.54498031]
    
    

if __name__ == "__main__":
    main()
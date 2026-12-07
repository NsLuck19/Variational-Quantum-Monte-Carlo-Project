import numpy as np
import matplotlib.pyplot as plt
from numerics import laplacian_molecule
from numerics import metropolis_step_molecule
from pathlib import Path
from scipy.optimize import curve_fit



OUTPUT_DIR= Path(__file__).resolve().parent / "molecule results"
OUTPUT_DIR.mkdir(exist_ok= True)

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


def estimate_energy_and_gradient(samples, theta, separation, h= 0.001, return_local_energies= False):
    local_energies= np.array([local_energy(positions, theta, separation, h)
    for positions in samples])


    log_derivatives= np.array([log_wavefunction_derivatives(positions, theta, separation) 
                               for positions in samples])

    energy= np.mean(local_energies)

    gradient= np.zeros(3)

    for i in range(3):
        gradient[i]= 2* np.mean((local_energies - energy) * log_derivatives[:,i])

    if return_local_energies:
        return energy, gradient, local_energies
    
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


def morse_potential(separation, parameters, energy_single):
    d, a, r0= parameters

    return d * (1 - np.exp(-a * (separation - r0)))**2 - d + 2 * energy_single


def fit_morse(separations, energies, errors, energy_single):
    initial_parameters= np.array([0.15, 1.0, 1.4])   # A guess based on the information we have on the project sheet
    log_parameters= np.log(initial_parameters)

    delta= 1e-5
    tolerance= 1e-5
    max_iterations= 1000
    learning_rate= 1.0
    converged= False

    def chi_squared(log_values):
        parameters= np.exp(log_values)

        with np.errstate(over= "ignore", invalid= "ignore"):
            predicted= morse_potential(separations, parameters, energy_single)

        return np.sum(((predicted - energies) / errors) **2)
    

    def objective(log_values):
        return chi_squared(log_values) / len(separations)

    for iteration in range(max_iterations):
        gradient= np.zeros(3)

        for i in range(3):
            shift= np.zeros(3)
            shift[i]= delta

            gradient[i]= (objective(log_parameters + shift) - objective(log_parameters - shift)) / (2 * delta)


        if np.linalg.norm(gradient) < tolerance:
            converged= True
            break
            
        current_objective= objective(log_parameters)
        learning_rate= 0.1


        for attempt in range(60):
            trial= log_parameters - learning_rate * gradient
            trial_objective= objective(trial)

            required_value= (current_objective - 1e-4 * learning_rate * np.dot(gradient, gradient))



            if (np.isfinite(trial_objective) and trial_objective <= required_value):
                log_parameters= trial
                break

            learning_rate*=0.5


        else:
            raise RuntimeError("Could not find suitable fitting step.")

    parameters= np.exp(log_parameters)
    reduced_chi_squared= chi_squared(log_parameters) / (len(separations) - 3)  # Remember that 3 is due to there being 3 fitted parameters

    return parameters, reduced_chi_squared, converged, iteration + 1


def estimate_morse_uncertainties(separations, errors, parameters, energy_single):
    delta= 1e-5
    derivatives= np.zeros((len(separations), 3))

    for i in range(3):
        shift= np.zeros(3)
        shift[i]= delta

        derivative= (morse_potential(separations, parameters + shift, energy_single) 
                     - morse_potential(separations, parameters - shift,energy_single)) / (2 * delta)

        derivatives[:,i]= derivative/ errors


    covariance= np.linalg.inv(derivatives.T @ derivatives)

    uncertainties= np.zeros(3)

    for i in range(3):
        uncertainties[i]= np.sqrt(covariance[i, i])

    return uncertainties, covariance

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


def evaluate_optimised_state(theta_opt, separation):
    rng= np.random.default_rng(130106)

    samples, acceptance= sample_positions(theta_opt, separation, rng, n_samples= 50000, n_burn= 100, proposal_width=1.0)

    energy, gradient, local_energies= estimate_energy_and_gradient(samples, theta_opt, separation, return_local_energies= True)

    print(f"\nIndependent Evaluation: ")
    print(f"Fixed parameter: {theta_opt}, Separation= {separation}")
    print(f"Acceptance fraction: {acceptance}")
    print(f"Estimated energy: {energy}")
    print(f"Estimated gradient: {gradient}")
    print(f"Gradient norm: {np.linalg.norm(gradient)}")


    block_errors= {}

    for block_size in [500, 1000, 2000]:
        n_blocks= len(local_energies) // block_size

        blocks= local_energies[:n_blocks * block_size].reshape(n_blocks, block_size)

        block_means= np.mean(blocks, axis= 1)

        standard_error=  np.std(block_means, ddof= 1) / np.sqrt(n_blocks)
        block_errors[block_size] = standard_error

        print(f"Block size= {block_size}, blocks= {n_blocks}, energy SE= {standard_error}") 


    return energy, gradient, samples, block_errors

def plot_optimised_density(samples, separation, show= True):

    combined_positions= samples.reshape(-1, 3)

    fig, ax= plt.subplots()

    histogram= ax.hist2d( combined_positions[:, 0], combined_positions[:, 1], bins= 60, density= True, cmap= "viridis")

    q1, q2= nuclear_positions(separation)
    ax.scatter([q1[0], q2[0]], [q1[1], q2[1]], marker= "x", color= "white", s= 60, label= "Nuclei")

    fig.colorbar(histogram[3], ax= ax, label= "Projected electron probability density")

    ax.set_xlabel("x")
    ax.set_ylabel("y")

    ax.set_aspect("equal")
    ax.set_title(f"Optimised trial-state density: R= {separation}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / f"optimised_density_R{separation}.png", dpi= 200)


    if show:
        plt.show()

    plt.close(fig)
        
def ground_state_to_separation_investigation():
    theta_initial= [1.18043736, 0.30679874, 0.54498031] # Based on optimised theta for r= 1.4
    separations= [1.0, 1.2, 1.4, 1.6, 2.0, 2.5, 3.0, 4.0]

    results= []

    for separation in separations:
        print(f"\nNuclear separation= {separation}")

        theta_opt, history, converged= optimise_theta(theta_initial, separation, max_iterations= 1000)

        energy, gradient, samples, block_errors= evaluate_optimised_state(theta_opt, separation)

        results.append([separation, *theta_opt, energy, block_errors[500], block_errors[1000], block_errors[2000],
                       np.linalg.norm(gradient), int(converged), len(history)])

        np.savetxt(
            OUTPUT_DIR / "energy_curve.csv",
            np.asarray(results),
            delimiter=",",
            header=(
                "separation,theta1,theta2,theta3,energy,"
                "SE500,SE1000,SE2000,gradient_norm,"
                "converged,iterations"
            ),
            comments=""
        )

        if not converged:
            print("Iteration limit reached; this point needs checking.")

        plot_optimised_density(samples, separation, show=False)

    return np.asarray(results)


def investigate_morse_fit():
    data= np.genfromtxt(OUTPUT_DIR / "energy_curve.csv", delimiter= ",", names= True)

    separations= data["separation"]
    energies= data["energy"]
    errors= data["SE1000"]

    energy_single= -0.5000000000435406

    parameters, reduced_chi_squared,converged, iterations= fit_morse(separations, energies, errors, energy_single)

    parameter_errors, covariance= estimate_morse_uncertainties(separations, errors, parameters, energy_single)

    d, a, r0= parameters


    print(f"Bond dissociation energy: {d} +- {parameter_errors[0]}")
    print(f"Fitting constant a: {a} +- {parameter_errors[1]}")
    print(f"Bond length r0: {r0} +- {parameter_errors[2]}")
    print(f"Reduced chi-squared: {reduced_chi_squared}")
    print(f"Converged: {converged}, Fitting iterations: {iterations}")


    r_plot= np.linspace(separations.min(), separations.max(), 500)

    fig, ax= plt.subplots()

    ax.errorbar(separations, energies, yerr= errors, fmt= "o", capsize= 3, label= "VMC estimates")
    ax.plot(r_plot, morse_potential(r_plot, parameters, energy_single), label= "Morse fit")


    ax.set_xlabel("Nuclear separation R")
    ax.set_ylabel("Energy")
    ax.legend()
    fig.tight_layout()

    fig.savefig(OUTPUT_DIR / "morse_fit.png", dpi= 200)
    plt.show()

    return parameters



def main():
    #investigate_potential()
    #investigate_wavefunction()
    #investigate_laplacian()
    #investigate_local_energy()

    # Testing sampling, should provide a shape of (10000, 2, 3)
    #investigate_sampling()

    #investigate_log_derivatives()
    #investigate_energy_and_gradient()

    #investigate_optimisation()
    # Results of optimisation: theta_opt= [1.18043736 0.30679874 0.54498031]

    #theta_opt = np.array([1.18043736, 0.30679874, 0.54498031])

    #energy, gradient, samples = evaluate_optimised_state(theta_opt, separation= 1.4)

    #plot_optimised_density(samples, separation= 1.4)

    #ground_state_to_separation_investigation()

    investigate_morse_fit()

   
    
    

if __name__ == "__main__":
    main()
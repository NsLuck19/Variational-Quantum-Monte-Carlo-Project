import numpy as np
import matplotlib.pyplot as plt
from numerics import laplacian_3d
from numerics import metropolis_step_3d


# Based on psi(theta,r) = e^(-theta * r), where r is the distance of a point's position from the origin
def wavefunction(position, theta):
    return np.exp(-theta * np.linalg.norm(position))


# Based on v = -1/r
def potential(position):   
    return -1/(np.linalg.norm(position))

def local_energy(wavefunction, position, theta, h):
    laplacian= laplacian_3d(wavefunction, position, h, theta)

    return -(laplacian / (2 * wavefunction(position, theta)))  + potential(position)

def estimate_energy_and_gradient(samples, theta, h= 0.001):
    local_energies= []

    for position in samples:
        energy= np.array(local_energy(wavefunction, position, theta, h))
        local_energies.append(energy)

    radii = np.linalg.norm(samples, axis= 1)
    mean_energy= np.mean(local_energies)

    gradient = -2 * np.mean((local_energies - mean_energy) * radii)

    return np.mean(local_energies), gradient


def sample_positions(theta, rng, n_samples= 10000, n_burn= 100, proposal_width= 1.0):
    # Follows same logic as sampling investigation, but allows me to have a function separate from my investigation that's more reusable

    position= np.array([1.0, 0.0, 0.0])
    samples= []

    for step in range(n_burn + n_samples):
        position, accepted = metropolis_step_3d(wavefunction, position, proposal_width, rng, theta)

        if step >= n_burn:
            samples.append(position.copy())


    return np.asarray(samples)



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


def investigate_local_energy(): 
    # Using this to test the validity of my local_energy function (Using theta= 1 as a test)

    positions= [np.array([1.0, 0.0, 0.0]), np.array([0.3, 0.4, 0.0]), np.array([1.0, 2.0, -1.0])]
    theta= 1.0
    exact_local= -0.5
    h= 0.001

    for position in positions:
        numerical_local= local_energy(wavefunction, position, theta, h)

        print(f"\n Position: {position}")
        print(f"Numerical Local Energy: {numerical_local}", f" Exact = {exact_local}")
        print(f"Absolute Error: ", abs(numerical_local - exact_local))


def investigate_equilibration(theta= 1.0):  # Checking if 100 burn steps is still a valid choice in 3D
    """ My investigation to see how the metropolis algorithm equilibriates in 3D, base case: theta= 1.0"""
    proposal_width= 1.0
    n_burn= 100
    n_sweeps= 100000

    starting_positions= [np.array([0.8, 0.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([8.0, 0.0, 0.0])]

    plt.figure()

    for run, start in enumerate(starting_positions):
        rng= np.random.default_rng(42 + run)
        position= start.copy()

        samples= []

        for _ in range(n_sweeps + n_burn):
            position, accepted= metropolis_step_3d(wavefunction, position, proposal_width, rng, theta)
            samples.append(position.copy())


        samples= np.asarray(samples)
        radii= np.linalg.norm(samples, axis= 1)

        plt.plot(radii[:600], label= f"Starting radius= {np.linalg.norm(start):g}")

    plt.axvline(n_burn, color= "black", linestyle= "--", label= "100 steps")
    plt.xlabel("Iteration")
    plt.ylabel("Radius r")
    plt.title(f"Hydrogen equilibration at theta= {theta}")
    plt.legend()
    plt.tight_layout()
    #plt.savefig(f"Variational-Quantum-Monte-Carlo-Project/figures/3d_Metropolis_Equilibriation_Check_theta{theta}.png")
    plt.show()

def investigate_sampling(theta= 1.0):
    #This function will be used to test that any sampling follows targeted distributions
    """ My investigation to test validity of metropolis sampling by seeing if it follows a targeted distribution """
 
    n_samples= 10000
    ## I got this idea from ChatGPT as I was struggling to debug the code to work for theta =! 1, based on the characteristic length ~1/theta
    proposal_width= 1.0 / theta   
    n_burn= 100

    rng= np.random.default_rng(42)
    position= np.array([1.0 / theta, 0.0, 0.0])

    samples= []
    accepted_count= 0

    for step in range(n_samples + n_burn):
        position, accepted= metropolis_step_3d(wavefunction, position, proposal_width, rng, theta)

        if step >= n_burn:
            samples.append(position.copy())
            accepted_count += int(accepted)

    samples= np.asarray(samples)

    radii = np.linalg.norm(samples, axis= 1)

    print("Mean radius: ", np.mean(radii))
    print("Exact mean radius: ",  3 / (2 * theta))


    # This is the analytical radial probability density
    r_plot= np.linspace(0, max(6 / theta, radii.max()), 500 )
    radial_density= (4 * theta**3 * r_plot**2 * np.exp(-2 * theta * r_plot))

    plt.figure()
    plt.hist(radii, bins= 40, density= True, alpha= 0.5, label= "Metropolis samples")
    plt.plot(r_plot, radial_density, label= "Exact radial density")

    plt.xlabel("Radius r")
    plt.ylabel("Radial probability density")
    plt.title(f"Hydrogen Sampling: theta= {theta}")
    plt.legend()
    plt.tight_layout()
    #plt.savefig(f"Variational-Quantum-Monte-Carlo-Project/figures/hydrogen_radial_sampling_theta{theta}.png")
    plt.show()

   # Remember image is for: Seed= 42, proposal width= 1.0, burn= 100 , (retained) sample count= 10000
    print("Sample array shape: ", samples.shape)   # Used to make sure the shape of sample should be correct, it should be (10000,3)
    print("Acceptance Fraction ", accepted_count / n_samples)
    print("Coordinate means: " ,np.mean(samples, axis= 0))


    return samples

def optimise_theta(theta_initial, learning_rate= 0.1, gradient_tolerance= 0.00001, max_iterations= 1000, seed= 42):
    rng= np.random.default_rng(seed)
    theta= theta_initial
    history= []
    small_gradient_count= 0
    converged= False


    for iteration in range(max_iterations):
        samples= sample_positions(theta, rng)

        energy, gradient= estimate_energy_and_gradient(samples, theta)

        history.append([iteration, theta, energy, gradient])

        print(f"Iteration {iteration}: theta= {theta:.6f}, energy= {energy:.8f}, gradient= {gradient:.6f}")


        if abs(gradient) < gradient_tolerance:
            small_gradient_count += 1

        else:
            small_gradient_count = 0


        if small_gradient_count >= 3:
            converged = True
            break

        if iteration == max_iterations - 1:
            break

        theta_new= theta - learning_rate * gradient

        if theta_new <= 0:
            raise ValueError( "Update produced a non-positive theta, Try a smaller learning rate")

        theta= theta_new


    return theta, np.asarray(history), converged


def investigate_optimisation(theta_initial):
    # This function will be for investigating the theta value that minimises the estimated energy

    theta_opt, history, converged= optimise_theta(theta_initial)
    print("Final theta: ", theta_opt)
    print("Stopping condition satisfied: ", converged)


    iterations= history[:,0]
    thetas= history[:,1]
    energies= history[:,2]

    fig, (ax_theta, ax_energy)= plt.subplots(1, 2, figsize= (11, 4))

    ax_theta.plot(iterations, thetas)
    ax_theta.axhline(1.0, color= "black", linestyle= "--", label= "Exact optimum")
    ax_theta.set_xlabel("Iteration")
    ax_theta.set_ylabel("Theta")
    ax_theta.legend()

    ax_energy.plot(iterations, energies)
    ax_energy.axhline(-0.5, color= "black", linestyle= "--", label= "Exact minimum")
    ax_energy.set_xlabel("Iteration")
    ax_energy.set_ylabel("Energy")
    ax_energy.legend()

    fig.tight_layout()
    plt.savefig(f"Variational-Quantum-Monte-Carlo-Project/figures/Energy_minimisation.png")
    plt.show()


def evaluate_optimised_state(theta_opt):
    # This will be for evaluating the sampling at the optimised theta value
    # Energy will be estimated + The projected density may be plotted

    rng= np.random.default_rng(130106) # Seed is my birthday lol

    samples= sample_positions(theta_opt, rng, n_samples= 50000, n_burn= 100, proposal_width= 1.0)

    local_energies= []

    for position in samples:
        loc_energy= np.array([local_energy(wavefunction, position, theta_opt, 0.001)])
        local_energies.append(loc_energy)

    local_energies = np.asarray(local_energies)

    energy = np.mean(local_energies)

    print("\n Independent Evaluation: ")
    print("Optimised theta: ", theta_opt)
    print("Estimated energy: ", energy)
    print("Absolute difference from -0.5: ", abs(energy - (-0.5)))


    for block_size in [500, 1000, 2000]:
        n_blocks = len(local_energies) // block_size

        blocks= local_energies[:n_blocks * block_size].reshape(n_blocks, block_size)
        block_means= np.mean(blocks, axis= 1)

        standard_error= (np.std(block_means, ddof= 1) / np.sqrt(n_blocks))

        print(f"Block size= {block_size}, blocks= {n_blocks}")
        print(f"Estimate SE= {standard_error:.3e}")


    fig, ax = plt.subplots()

    histogram= ax.hist2d(samples[:, 0], samples[:, 1], bins= 60, density= True, cmap= "viridis")

    fig.colorbar(histogram[3], ax= ax, label= "Projected Probability Density")


    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_aspect("equal")
    ax.set_title(f"Hydrogen electron density: Optimised theta= {theta_opt: .6f}")
    fig.tight_layout()
    #plt.savefig(f"Variational-Quantum-Monte-Carlo-Project/figures/Electron_Density_Histogram.png")

    plt.show()

    return energy, samples

def main():
    #investigate_laplacian()
    #investigate_local_energy()
    #investigate_equilibration(theta= 2)
    #investigate_sampling(100)

    # rng= np.random.default_rng(42)
    # for theta in [0.8, 1.0, 1.2]:
    #     samples = sample_positions(theta, rng)
    #     energy, gradient= estimate_energy_and_gradient(samples, theta)

    #     print(f"\ntheta= {theta}")
    #     print("Estimated energy: ", energy)
    #     print("Estimated gradient: ", gradient)
    #     print("Analytical gradient: ", theta - 1)

    #     print(f"Theta= {theta}: estimated energy= {energy}")

    # theta_opt, history, converged= optimise_theta(theta_initial= 0.8)
    # print("Final theta: ", theta_opt)
    # print("Stopping criterion satisfied: ", converged)


    # Note: The saved graph corresponds to a starting value of 0.8, a learning rate of 0.1, a gradient tolerance of 0.00001, 
    #                    Seed= 42, proposal width= 1.0, burn= 100 , (retained) sample count= 10000, max iterations= 1000
    
    #investigate_optimisation(theta_initial= 0.8)

    theta_opt= optimise_theta(theta_initial= 0.8)[0]
    evaluate_optimised_state(theta_opt)
    


    

    


if __name__ == "__main__":
    main()

### A Pluto.jl notebook ###
# v0.20.13

using Markdown
using InteractiveUtils

# This Pluto notebook uses @bind for interactivity. When running this notebook outside of Pluto, the following 'mock version' of @bind gives bound variables a default value (instead of an error).
macro bind(def, element)
    #! format: off
    return quote
        local iv = try Base.loaded_modules[Base.PkgId(Base.UUID("6e696c72-6542-2067-7265-42206c756150"), "AbstractPlutoDingetjes")].Bonds.initial_value catch; b -> missing; end
        local el = $(esc(element))
        global $(esc(def)) = Core.applicable(Base.get, el) ? Base.get(el) : iv(el)
        el
    end
    #! format: on
end

# ╔═╡ 4b2244bd-a753-40d7-8624-4d7c4f1b22ff
using CSV, LsqFit,Random ,PlutoUI,Plots,DataFrames,Interpolations, Statistics,Symbolics,Distributions

# ╔═╡ 577a07eb-ac49-44fb-bbc0-f950f41287b6
include("DeltaMethod.jl")

# ╔═╡ b7c4e6d7-ce14-4e7b-9093-7311ec23a904
md"
# An Agent-Base Numerical Model of Tissue Differentiation


The provided Julia code defines a numerical model to simulate cell division and cell differentiation. In brief, teh model is desgned to tracks the number of   **progenitor cells (P)**, and the number of non-cycling **differentiated cells (D)** that accumulate.

-----

## Model Description

The simulation operates in discrete time steps. The core of the model is a `for` loop that iterates over a specified number of time steps (`num_steps`). the model includes the different types of cells. 

* **Progenitor Cells ($P$):** These are the cells that can divide. The simulation starts with an initial number of progenitors, `P0`.
* **Differentiated Cells ($D$):** These cells are generated from the population of progenitors. They do not divide or cycle and simply accumulate in the system.

The system is govenrned by to main parameters:

  * **Cell Cycle Time ($T$):** Defines when a given progentor cell divides. The model is designed in a way that progenitor cells with age higher than the value of the cell cycle time `T`, perform a division event.

  * **Division Outcome ($ppdd$):** The parameter `ppdd` controls the different potential outcomes of a division event. It ranges from -1 to 1.
      * If `ppdd` = 1, the probability of producing two new progenitors is 100%. The system will experience exponential growth.
      * If `ppdd` = -1, the probability of producing two differentiated cells is 100%. The progenitor population will decline.
      * If `ppdd` is between -1 and 1, the probability of producing progenitors is calculated linearly as $(1 + ppdd) / 2$. A random number generator is used to decide the outcome of each individual division based on this probability.

  * **Growth fraction ($gamma$):** This parameters establishes the rate of progenitors that are actively cycling

The model is organized as follows:

The main function `cell_division_model_gamma` takes as input the intial population of progenitors and differentiated cells (P₀::Int and D₀::Int), the two parameters (T::Number and ppdd::Number), the lenght of the simulation in hours (num_steps::Int) and the number of simulations (num_simulations::Int)

The output of the function returns two arrays: one containing the progenitor cell count at each time step and the other containing the differentiated cell count. 

"

# ╔═╡ 25c716cd-30bd-4fcd-a960-04e43190445e
function cell_division_model_gamma(P0::Int, D0::Int,T::Number, ppdd::Number, num_steps::Int, gamma::Number, num_simulations::Int)
    """
    Simulates a cell division process by tracking the age of each individual progenitor cell.

    Args:
        P0 (Int): The initial number of progenitor cells.
        T (Number): The cell cycle time for progenitor cells.
        ppdd (Number): The probability parameter for division outcome.
            - ppdd = 1: All divisions produce two new progenitors.
            - ppdd = -1: All divisions produce two differentiated cells.
            - ppdd is between -1 and 1: A linear probability calculation is applied.
        num_steps (Int): The number of time steps to simulate.
        num_simulations (Int): The number of times to run the simulation.

    Returns:
        Tuple: A tuple containing two matrices:
               - The first matrix stores progenitor cell counts for each simulation (rows).
               - The second matrix stores differentiated cell counts for each simulation (rows).
    """

    if !(-1 <= ppdd <= 1)
        error("ppdd must be between -1 and 1.")
    end

	 if !(0 <= gamma <= 1)
        error("gamma must be between 0 and 1.")
    end

    ppdd_variable=ones(num_steps)*ppdd
	gamma_variable=ones(num_steps)*gamma
	T_variable=ones(num_steps)*T

	#ppdd_variable=[1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]
	#gamma_variable=[1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]
	#T_variable= 
	
    #prob_progenitor = (1 + ppdd_variable) / 2

    progenitor_counts_matrix = zeros(Int, num_simulations, num_steps + 1)
    differentiated_counts_matrix = zeros(Int, num_simulations, num_steps + 1)

    for sim in 1:num_simulations
        # Initialize progenitor cells with random ages
        progenitor_ages = rand(0.0 :T, P0)
        
        current_differentiated = D0
        
        # Store initial state
        progenitor_counts_matrix[sim, 1] = length(progenitor_ages)
        differentiated_counts_matrix[sim, 1] = current_differentiated

        for t in 1:num_steps
            dividing_cells_indices = []
            
            # Find cells that are ready to divide
            for i in 1:length(progenitor_ages)
				 if rand() < gamma_variable[t]
                progenitor_ages[i] += 1.0 # Increment age
				 end
                if progenitor_ages[i] >= T_variable[t] + rand(-1:2,1)[1] # added this random to remove the sincronicity in cell cycle
                    push!(dividing_cells_indices, i)
                end
            end
            
            # Process divisions
            if !isempty(dividing_cells_indices)
                # Sort indices in reverse to safely delete from the list
                sort!(dividing_cells_indices, rev=true)
                
                for i in dividing_cells_indices
                    # Remove the dividing cell
                    deleteat!(progenitor_ages, i)

       prob_progenitor = (1 + ppdd_variable[t]) / 2
					
                    # Decide the outcome of the division
                    if rand() < prob_progenitor
                        # Add two new progenitor cells with age 0
						# CHANGE THIS, NEWBORN CELLS SHOULD NOT HAVE ALL AGE 0
						newage=0#rand(0:1,1)[1]
                        push!(progenitor_ages, newage/2, -newage)
                    else
                        # Two differentiated cells are produced
                        current_differentiated += 2
                    end
                end
            end
            
            # Store the updated counts
            progenitor_counts_matrix[sim, t + 1] = length(progenitor_ages)
            differentiated_counts_matrix[sim, t + 1] = current_differentiated
        end
    end
    
    return progenitor_counts_matrix, differentiated_counts_matrix
end

# Example usage:
# P0 = 10 (initial progenitors)
# T = 5 (cell cycle time)
# ppdd = 0.5 (probability bias towards progenitors)
# num_steps = 20 (simulation duration)
# num_simulations = 5 (number of times to run the simulation)

# progenitor_results, differentiated_results = cell_division_model_age(10, 5, 0.5, 20, 5)

# To view the results:
# println("Progenitor cell counts matrix (age-based): \n", progenitor_results)
# println("\nDifferentiated cell counts matrix (age-based): \n", differentiated_results)

# ╔═╡ f6ec41de-519d-4772-ba82-5883ca3300b1
md"Since we are interested in see how well the total number of cells fits to a expoenntial function, we start by defining the function for the fitting."

# ╔═╡ 1c92dde2-3cae-4a76-b9d2-a26b926bc1f6
 model_exponential(x, p) = (p[1] * exp.(p[2] * x))

# ╔═╡ 99806756-3c79-4f79-a203-20327a464828
md" Now we define the function to call to obatin the fitting parameters "

# ╔═╡ 21fbec8c-a071-4e4f-8e1c-676dea341d76
function ExponentialFit(x, y, p0)
    # Define the exponential function
    #model(x, p) = (p[1] * exp.(p[2] * x))

    # Perform the curve fitting
     fit = curve_fit(model_exponential, x, y, p0)

    # Extract the optimal parameters
    params = fit.param
	error = confidence_interval(fit, 0.05)

	fit = params[1] .* exp.(params[2] .*x)
	fitted_up= (error[1][2]) .* exp.((error[2][2]) .*x)
	fitted_down= (error[1][1]) .* exp.((error[2][1]) .*x)

	ribbon_up = fitted_up .- fit
	ribbon_down = fit .- fitted_down
	
    return params,error,fit,ribbon_up,ribbon_down
end

# ╔═╡ a0e9d367-2a06-4f94-ba29-2c3aed6e77d3
md" The dynamics of the three cell populations P (green), D (red) and Total (T=D+P, blue) for fixed parameters values is shown in the plot below for 10 simulations. We include in dashed blue the exponential fitting of the total number of cells)"

# ╔═╡ 67a2a5bb-68ca-4584-a0c3-c350a7c56526
begin
	P0_slide = @bind P₀ Slider(1000:500:3000, default=2000)
	D0_slide = @bind D₀ Slider(0:10:200, default=0)
    pp_dd_slide = @bind ppdd Slider(-1:0.1:1, default=0.2)
	T_slide = @bind T Slider(3:1:7, default=5)
	gamma_slide = @bind γ Slider(0:0.1:1, default=1)
	md"""
	**Adjust the sliders to set the input parameters of the simulation**
	
	value of P₀: $(P0_slide)
	
	value of D₀: $(D0_slide)
	
	value of pp-dd: $(pp_dd_slide)

	value of T: $(T_slide)

	value of γ: $(gamma_slide)

	"""
end

# ╔═╡ dfd7e904-214e-40e6-9b74-e51e3baccad9
begin
	num_steps = 28 # (simulation duration)
		num_simulations = 10 #(number of times to run the simulation)
		
		progenitor_counts, differentiated_counts= cell_division_model_gamma(P₀::Int, D₀::Int,T::Number, ppdd::Number, num_steps::Int,γ::Number,num_simulations::Int)
		
		pl111 = plot()
		for ii = 1:size(progenitor_counts,1)
				 plot!(collect(0:num_steps), progenitor_counts[ii,:], c = :red, line = :line, label = false,alpha=0.25)
			
					plot!(collect(0:num_steps), differentiated_counts[ii,:] , c = :green, line = :line, label = false,alpha=0.25)
	
				plot!(collect(0:num_steps), differentiated_counts[ii,:] + progenitor_counts[ii,:] , c = :blue, line = :line, label = false, alpha=0.25)
	
	
		end
	

	progenitor_counts_mean=mean(progenitor_counts[1:end,:], dims=1)
		differentiated_counts_mean=mean(differentiated_counts[1:end,:], dims=1)
		x=collect(0:num_steps)

	#parameters_T3 = fit_exponentialD(x,progenitor_counts_mean[:]+differentiated_counts_mean[:],[1.0, 1.0,1.0])
	
	#T_fitted3=parameters_T3[3] .+ parameters_T3[1] .* exp.(parameters_T3[2] .*x)
			#	plot!(x,T_fitted3,line = (:black,:dash, 3), label=" T fit")

		fit_T_fixed = ExponentialFit(x,progenitor_counts_mean[:]+differentiated_counts_mean[:],[1.0, 1.0])

	plot!(x,fit_T_fixed[3],line = (:blue,:dash, 0.5),ribbon = (fit_T_fixed[4],fit_T_fixed[5]),fillcolor=:blue,fillalpha=0.2,label=" T fit",legendfontsize=14,xticks = 0:8:num_steps,xtickfontsize=14,ytickfontsize=14,yguidefontsize=14,xguidefontsize=14,alpha=0.25,ylims = (0,10000),xlims = (0,num_steps),xlabel ="Time [Hours]",title ="cell Cycle = $T pp - dd = $ppdd gamma = $γ",ylabel ="Number of cells")


	pl111

	savefig(pl111,"fixed1.svg")

	pl111
end

# ╔═╡ 3c965b63-a34b-4f91-8033-42c46f6e1fec
md"## Variable parameters 

now we will see what happens if we use a pp-dd that is variable in time"

# ╔═╡ b9eb1aa4-f5b9-40ea-80fb-c4bef6bd3ee0
function cell_division_model_variable(P0::Int, D0::Int,T::Number, ppdd::Number, num_steps::Int, gamma::Number, num_simulations::Int)
    """
    Simulates a cell division process by tracking the age of each individual progenitor cell.

    Args:
        P0 (Int): The initial number of progenitor cells.
        T (Number): The cell cycle time for progenitor cells.
        ppdd (Number): The probability parameter for division outcome.
            - ppdd = 1: All divisions produce two new progenitors.
            - ppdd = -1: All divisions produce two differentiated cells.
            - ppdd is between -1 and 1: A linear probability calculation is applied.
        num_steps (Int): The number of time steps to simulate.
        num_simulations (Int): The number of times to run the simulation.

    Returns:
        Tuple: A tuple containing two matrices:
               - The first matrix stores progenitor cell counts for each simulation (rows).
               - The second matrix stores differentiated cell counts for each simulation (rows).
    """

    if !(-1 <= ppdd <= 1)
        error("ppdd must be between -1 and 1.")
    end

	 if !(0 <= gamma <= 1)
        error("gamma must be between 0 and 1.")
    end

    ppdd_variable=ones(num_steps)*ppdd
	gamma_variable=ones(num_steps)*gamma
	T_variable=ones(num_steps)*T

	#ppdd_variable=[1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]
	#gamma_variable=[1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]
	#T_variable= 
	#ppdd_variable=[1,1,1,1,1,1,1,1,0.9,0.8,0.7,0.6,0.5,0.4,0.3,0.2,0.1,0.0,-0.1,-0.2,-0.3,-0.4,-0.5,-0.6,-0.7,-0.8,-0.9,-1.0]

  ppdd_variable=[0.9,0.9,0.9,0.9,0.9,0.9,0.9,0.9,0.9,0.9,0.9,0.9,0.9,0.9,-0.4,-0.4,-0.4,-0.4,-0.4,-0.4,-0.4,-0.4,-0.4,-0.4,-0.4,-0.4,-0.4,-0.4]
	
    #prob_progenitor = (1 + ppdd_variable) / 2

    progenitor_counts_matrix = zeros(Int, num_simulations, num_steps + 1)
    differentiated_counts_matrix = zeros(Int, num_simulations, num_steps + 1)

    for sim in 1:num_simulations
        # Initialize progenitor cells with random ages
        progenitor_ages = rand(0.0 :T, P0)
        
        current_differentiated = D0
        
        # Store initial state
        progenitor_counts_matrix[sim, 1] = length(progenitor_ages)
        differentiated_counts_matrix[sim, 1] = current_differentiated

        for t in 1:num_steps
            dividing_cells_indices = []
            
            # Find cells that are ready to divide
            for i in 1:length(progenitor_ages)
				 if rand() < gamma_variable[t]
                progenitor_ages[i] += 1.0 # Increment age
				 end
                if progenitor_ages[i] >= T_variable[t] + rand(-1:2,1)[1] # added this random to remove the sincronicity in cell cycle
                    push!(dividing_cells_indices, i)
                end
            end
            
            # Process divisions
            if !isempty(dividing_cells_indices)
                # Sort indices in reverse to safely delete from the list
                sort!(dividing_cells_indices, rev=true)
                
                for i in dividing_cells_indices
                    # Remove the dividing cell
                    deleteat!(progenitor_ages, i)

       prob_progenitor = (1 + ppdd_variable[t]) / 2
					
                    # Decide the outcome of the division
                    if rand() < prob_progenitor
                        # Add two new progenitor cells with age 0
						# CHANGE THIS, NEWBORN CELLS SHOULD NOT HAVE ALL AGE 0
						newage=0#rand(0:1,1)[1]
                        push!(progenitor_ages, newage/2, -newage)
                    else
                        # Two differentiated cells are produced
                        current_differentiated += 2
                    end
                end
            end
            
            # Store the updated counts
            progenitor_counts_matrix[sim, t + 1] = length(progenitor_ages)
            differentiated_counts_matrix[sim, t + 1] = current_differentiated
        end
    end
    
    return progenitor_counts_matrix, differentiated_counts_matrix
end

# Example usage:
# P0 = 10 (initial progenitors)
# T = 5 (cell cycle time)
# ppdd = 0.5 (probability bias towards progenitors)
# num_steps = 20 (simulation duration)
# num_simulations = 5 (number of times to run the simulation)

# progenitor_results, differentiated_results = cell_division_model_age(10, 5, 0.5, 20, 5)

# To view the results:
# println("Progenitor cell counts matrix (age-based): \n", progenitor_results)
# println("\nDifferentiated cell counts matrix (age-based): \n", differentiated_results)

# ╔═╡ 0dd0bbf8-f304-42b6-b03f-6556d59ffe91
begin

	progenitor_counts_variable, differentiated_counts_variable= cell_division_model_variable(P₀::Int, D₀::Int,T::Number, ppdd::Number, num_steps::Int,γ::Number,num_simulations::Int)
	
	pl5 = plot()
			for ii = 1:size(progenitor_counts_variable,1)
					     pl=plot!(collect(0:num_steps), progenitor_counts_variable[ii,:], c = :red, line = :line, label = false, xticks = 0:1:15, xlims = (0,num_steps),alpha=0.25)
				
						pl=plot!(collect(0:num_steps), differentiated_counts_variable[ii,:] , c = :green, line = :line, label = false)
		
					pl=plot!(collect(0:num_steps), differentiated_counts_variable[ii,:] + progenitor_counts_variable[ii,:] , c = :blue, line = :line, label = false)
		
		
			end

progenitor_counts_variable_mean=mean(progenitor_counts_variable[1:end,:], dims=1)
		differentiated_counts_variable_mean=mean(differentiated_counts_variable[1:end,:], dims=1)
		
	
		#parameters_T4 = fit_exponentialD(x,progenitor_counts_variable_mean[:]+differentiated_counts_variable_mean[:],[0.0, 0.0,1.0])
	
	#T_fitted4=parameters_T4[3] .+ parameters_T4[1] .* exp.(parameters_T4[2] .*x)
				#plot!(x,T_fitted4,line = (:black,:dash, 3), label=" T fit",legendfontsize=14)

		fit_T_variable = ExponentialFit(x,progenitor_counts_variable_mean[:]+differentiated_counts_variable_mean[:],[1.0, 1.0])

	plot!(x,fit_T_variable[3],line = (:blue,:dash, 0.5),ribbon = (fit_T_variable[4],fit_T_variable[5]),fillcolor=:blue,fillalpha=0.2,label=" T fit",legendfontsize=14,xticks = 0:8:num_steps,xtickfontsize=14,ytickfontsize=14,yguidefontsize=14,xguidefontsize=14,alpha=0.25,ylims = (0,10000),xlims = (0,num_steps),xlabel ="Time [Hours]",title ="cell Cycle = $T pp - dd = $ppdd gamma = $γ",ylabel ="Number of cells")

	savefig(pl5,"variable2.svg")
	
	pl5
end

# ╔═╡ a30a8255-d496-45a1-9d54-fef83ace5984
function fit_exponentialD2(x, y, p0)
    # Define the exponential function
    #model(x, p) = (p[1] * exp.(p[2] * x))

    # Perform the curve fitting
    fit = curve_fit(model_exponential, x, y, p0)

    # Extract the optimal parameters
    params = fit.param

    return params 
end

# ╔═╡ 0f1e49ce-2707-4dcc-81bc-0770ef31985f
md"## Compare with experiments wt

Now we will input in our model the dynamics measured by teh experimetal data of the developing retina, that is variable in ppdd, T and gamma. "

# ╔═╡ 1bb34399-7bec-4eb8-86ee-42e3057417aa
function cell_division_model_exp(P0::Int, D0::Int,T::Number, ppdd::Number, num_steps::Int, gamma::Number, num_simulations::Int)
    """
    Simulates a cell division process by tracking the age of each individual progenitor cell.

    Args:
        P0 (Int): The initial number of progenitor cells.
        T (Number): The cell cycle time for progenitor cells.
        ppdd (Number): The probability parameter for division outcome.
            - ppdd = 1: All divisions produce two new progenitors.
            - ppdd = -1: All divisions produce two differentiated cells.
            - ppdd is between -1 and 1: A linear probability calculation is applied.
        num_steps (Int): The number of time steps to simulate.
        num_simulations (Int): The number of times to run the simulation.

    Returns:
        Tuple: A tuple containing two matrices:
               - The first matrix stores progenitor cell counts for each simulation (rows).
               - The second matrix stores differentiated cell counts for each simulation (rows).
    """

    if !(-1 <= ppdd <= 1)
        error("ppdd must be between -1 and 1.")
    end

	 if !(0 <= gamma <= 1)
        error("gamma must be between 0 and 1.")
    end

    ppdd_variable=ones(num_steps)*0.5
	gamma_variable=ones(num_steps)*0.9
	T_variable=ones(num_steps)*8
P0=1800
	#ppdd_variable=[1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]
	#gamma_variable=[1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]
	ppdd_variable=[0.999902,0.975417,0.930209,0.877252,0.823097,0.771188,0.723133,0.679505,0.640318,0.605307,0.574082,0.546223,0.521322,0.499002,0.478921,0.460779,0.444315,0.429299,0.415532,0.402841,0.391076,0.380105,0.369813,0.3601,0.350878,0.342069,0.333606,0.325428]

	T_variable=round.([11.9923,11.641,11.1209,10.5402,9.95451,9.39451,8.87607,8.40606,7.98613,7.61504,7.28998,7.0076,6.76441,6.55701,6.38225,6.2373,6.11968,6.0272,5.95792,5.9102,5.88263,5.87398,5.88319,5.90936,5.95174,6.00964,6.08249,6.16981])

	gamma_variable=[1.0,0.977676,0.956922,0.937739,0.920126,0.904086,0.889617,0.876718,0.865391,0.855635,0.84745,0.840836,0.835793,0.832322,0.830422,0.830092,0.831334,0.834147,0.838531,0.844485,0.852012,0.86111,0.871778,0.884017,0.897828,0.91321,0.930163,0.948686]
	
    #prob_progenitor = (1 + ppdd_variable) / 2

    progenitor_counts_matrix = zeros(Int, num_simulations, num_steps + 1)
    differentiated_counts_matrix = zeros(Int, num_simulations, num_steps + 1)

    for sim in 1:num_simulations
        # Initialize progenitor cells with random ages
        progenitor_ages = rand(0.0 :T_variable[1], P0)
        
        current_differentiated = D0
        
        # Store initial state
        progenitor_counts_matrix[sim, 1] = length(progenitor_ages)
        differentiated_counts_matrix[sim, 1] = current_differentiated

        for t in 1:num_steps
            dividing_cells_indices = []
            
            # Find cells that are ready to divide
            for i in 1:length(progenitor_ages)
				 if rand() < gamma_variable[t]
                progenitor_ages[i] += 1.0 # Increment age
				 end
                if progenitor_ages[i] >= T_variable[t] + rand(-1:2,1)[1] # added this random to remove the sincronicity in cell cycle
                    push!(dividing_cells_indices, i)
                end
            end
            
            # Process divisions
            if !isempty(dividing_cells_indices)
                # Sort indices in reverse to safely delete from the list
                sort!(dividing_cells_indices, rev=true)
                
                for i in dividing_cells_indices
                    # Remove the dividing cell
                    deleteat!(progenitor_ages, i)

       prob_progenitor = (1 + ppdd_variable[t]) / 2
					
                    # Decide the outcome of the division
                    if rand() < prob_progenitor
                        # Add two new progenitor cells with age 0
						# CHANGE THIS, NEWBORN CELLS SHOULD NOT HAVE ALL AGE 0
						newage=0#rand(0:1,1)[1]
                        push!(progenitor_ages, newage/2, -newage)
                    else
                        # Two differentiated cells are produced
                        current_differentiated += 2
                    end
                end
            end
            
            # Store the updated counts
            progenitor_counts_matrix[sim, t + 1] = length(progenitor_ages)
            differentiated_counts_matrix[sim, t + 1] = current_differentiated
        end
    end
    
    return progenitor_counts_matrix, differentiated_counts_matrix
end

# Example usage:
# P0 = 10 (initial progenitors)
# T = 5 (cell cycle time)
# ppdd = 0.5 (probability bias towards progenitors)
# num_steps = 20 (simulation duration)
# num_simulations = 5 (number of times to run the simulation)

# progenitor_results, differentiated_results = cell_division_model_age(10, 5, 0.5, 20, 5)

# To view the results:
# println("Progenitor cell counts matrix (age-based): \n", progenitor_results)
# println("\nDifferentiated cell counts matrix (age-based): \n", differentiated_results)

# ╔═╡ cc20f5dd-1957-48b8-9cd5-a290fa38c31c
begin

	progenitor_counts_exp, differentiated_counts_exp= cell_division_model_exp(P₀::Int, D₀::Int,T::Number, ppdd::Number, num_steps::Int,γ::Number,num_simulations::Int)
	
	pl55 = plot()
			for ii = 1:size(progenitor_counts_exp,1)
					     pl=plot!(collect(0:num_steps), progenitor_counts_exp[ii,:], c = :red, line = :line, label = false,alpha=0.25)
				
						pl=plot!(collect(0:num_steps), differentiated_counts_exp[ii,:] , c = :green, line = :line, label = false,alpha=0.25)
		
					pl=plot!(collect(0:num_steps), differentiated_counts_exp[ii,:] + progenitor_counts_exp[ii,:] , c = :blue, line = :line, label = false)
		
		
			end
	

			progenitor_counts_exp_mean=mean(progenitor_counts_exp[1:end,:], dims=1)
			differentiated_counts_exp_mean=mean(differentiated_counts_exp[1:end,:], dims=1)
			
		
		fit_T_wt = ExponentialFit(x,progenitor_counts_exp_mean[:]+differentiated_counts_exp_mean[:],[1.0, 1.0])

	plot!(x,fit_T_wt[3],line = (:blue,:dash, 0.5),ribbon = (fit_T_wt[4],fit_T_wt[5]),fillcolor=:blue,fillalpha=0.2,label=" T fit",legendfontsize=14,ylims = (0,9000),xlims = (0,num_steps),xticks = 0:8:num_steps,xtickfontsize=14,ytickfontsize=14,yguidefontsize=14,xguidefontsize=14,xlabel ="Time [Hours]",alpha=0.25,title ="cell Cycle = $T pp - dd = $ppdd gamma = $γ",ylabel ="Number of cells")

	P_wt_fit=[1958.27,2078.97,2206.48,2341.1,2483.15,2632.95,2790.8,2957.01,3131.9,3315.77,3508.94,3711.67,3924.25,4146.93,4379.97,4623.59,4877.98,5143.31,5419.7,5707.28,6006.08,6316.13,6637.38,6969.76,7313.14,7667.31,8032.02,8406.97]

	plot!(collect(0:num_steps-1),P_wt_fit,line = (:red,:dash, 2),label=" P wt")
	
	D_wt_fit=[0.0,1.10489,7.13902,21.2701,46.1535,84.182,137.563,208.361,298.543,409.989,544.536,703.912,889.813,1103.89,1347.76,1623.01,1931.15,2273.69,2652.1,3067.87,3522.4,4017.09,4553.31,5132.46,5755.87,6424.85,7140.71,7904.74]

	plot!(collect(0:num_steps-1),D_wt_fit,line = (:green,:dash, 2),label=" D wt")

	plot!(collect(0:num_steps-1),P_wt_fit .+ D_wt_fit,line = (:blue,:dash, 2),label=" T wt")
	
	savefig(pl55,"wt_variablePD.svg")
	
	pl55
end

# ╔═╡ b148e3f1-45fd-4ce9-97d5-230bedb0cc4d
md"we see that if we do not include the modulation in T, and use a fixed value of T=7 (to achieve similar numbers, the exponential fitting is worse)"

# ╔═╡ 03c2e8b9-3a2a-4b6f-b6d5-b0c6f61676c3
md"# Compare with experimets with ciclopamine."

# ╔═╡ d3f3e2c9-e47b-45e4-9296-437a24ee6645
function cell_division_model_cyclo(P0::Int, D0::Int,T::Number, ppdd::Number, num_steps::Int, gamma::Number, num_simulations::Int)
    """
    Simulates a cell division process by tracking the age of each individual progenitor cell.

    Args:
        P0 (Int): The initial number of progenitor cells.
        T (Number): The cell cycle time for progenitor cells.
        ppdd (Number): The probability parameter for division outcome.
            - ppdd = 1: All divisions produce two new progenitors.
            - ppdd = -1: All divisions produce two differentiated cells.
            - ppdd is between -1 and 1: A linear probability calculation is applied.
        num_steps (Int): The number of time steps to simulate.
        num_simulations (Int): The number of times to run the simulation.

    Returns:
        Tuple: A tuple containing two matrices:
               - The first matrix stores progenitor cell counts for each simulation (rows).
               - The second matrix stores differentiated cell counts for each simulation (rows).
    """

    if !(-1 <= ppdd <= 1)
        error("ppdd must be between -1 and 1.")
    end

	 if !(0 <= gamma <= 1)
        error("gamma must be between 0 and 1.")
    end

    ppdd_variable=ones(num_steps)*ppdd
	gamma_variable=ones(num_steps)*gamma
	T_variable=ones(num_steps)*7

	#ppdd_variable=[1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]
	#gamma_variable=[1,1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0]
	ppdd_variable=[0.999822,0.978224,0.9476,0.916246,0.886734,0.85992,0.835944,0.814654,0.795788,0.779061,0.764194,0.750937,0.739071,0.728403,0.718765,0.710016,0.70203,0.694701,0.687935,0.68165,0.675775,0.670246,0.665008,0.660012,0.655212,0.65057,0.64605,0.6416]

	T_variable=round.([11.9888,11.4249,10.7499,10.1073,9.53469,9.04036,8.62168,8.27213,7.98423,7.75085,7.56556,7.42291,7.31837,7.24816,7.2092,7.19902,7.21566,7.25756,7.32347,7.41249,7.52395,7.65735,7.81239,7.9889,8.18685,8.40629,8.64736,8.91027])

	gamma_variable=[1.0,0.977676,0.956922,0.937739,0.920126,0.904086,0.889617,0.876718,0.865391,0.855635,0.84745,0.840836,0.835793,0.832322,0.830422,0.830092,0.831334,0.834147,0.838531,0.844485,0.852012,0.86111,0.871778,0.884017,0.897828,0.91321,0.930163,0.948686]
	
    #prob_progenitor = (1 + ppdd_variable) / 2

    progenitor_counts_matrix = zeros(Int, num_simulations, num_steps + 1)
    differentiated_counts_matrix = zeros(Int, num_simulations, num_steps + 1)

    for sim in 1:num_simulations
        # Initialize progenitor cells with random ages
        progenitor_ages = rand(0.0 :T_variable[1], P0)
        
        current_differentiated = D0
        
        # Store initial state
        progenitor_counts_matrix[sim, 1] = length(progenitor_ages)
        differentiated_counts_matrix[sim, 1] = current_differentiated

        for t in 1:num_steps
            dividing_cells_indices = []
            
            # Find cells that are ready to divide
            for i in 1:length(progenitor_ages)
				 if rand() < gamma_variable[t]
                progenitor_ages[i] += 1.0 # Increment age
				 end
                if progenitor_ages[i] >= T_variable[t] + rand(-1:2,1)[1] # added this random to remove the sincronicity in cell cycle
                    push!(dividing_cells_indices, i)
                end
            end
            
            # Process divisions
            if !isempty(dividing_cells_indices)
                # Sort indices in reverse to safely delete from the list
                sort!(dividing_cells_indices, rev=true)
                
                for i in dividing_cells_indices
                    # Remove the dividing cell
                    deleteat!(progenitor_ages, i)

       prob_progenitor = (1 + ppdd_variable[t]) / 2
					
                    # Decide the outcome of the division
                    if rand() < prob_progenitor
                        # Add two new progenitor cells with age 0
						# CHANGE THIS, NEWBORN CELLS SHOULD NOT HAVE ALL AGE 0
						newage=0#rand(0:1,1)[1]
                        push!(progenitor_ages, newage/2, -newage)
                    else
                        # Two differentiated cells are produced
                        current_differentiated += 2
                    end
                end
            end
            
            # Store the updated counts
            progenitor_counts_matrix[sim, t + 1] = length(progenitor_ages)
            differentiated_counts_matrix[sim, t + 1] = current_differentiated
        end
    end
    
    return progenitor_counts_matrix, differentiated_counts_matrix
end

# Example usage:
# P0 = 10 (initial progenitors)
# T = 5 (cell cycle time)
# ppdd = 0.5 (probability bias towards progenitors)
# num_steps = 20 (simulation duration)
# num_simulations = 5 (number of times to run the simulation)

# progenitor_results, differentiated_results = cell_division_model_age(10, 5, 0.5, 20, 5)

# To view the results:
# println("Progenitor cell counts matrix (age-based): \n", progenitor_results)
# println("\nDifferentiated cell counts matrix (age-based): \n", differentiated_results)

# ╔═╡ bd66af77-2d77-4262-8ead-a9901bb0970b
begin

	progenitor_counts_cyclo, differentiated_counts_cyclo= cell_division_model_cyclo(P₀::Int, D₀::Int,T::Number, ppdd::Number, num_steps::Int,γ::Number,num_simulations::Int)
	
	pl56= plot()
			for ii = 1:size(progenitor_counts_cyclo,1)
					     pl=plot!(collect(0:num_steps), progenitor_counts_cyclo[ii,:], c = :red, line = :line, label = false, xticks = 0:1:15, xlims = (0,num_steps),alpha=0.25)
				
						pl=plot!(collect(0:num_steps), differentiated_counts_cyclo[ii,:] , c = :green, line = :line, label = false, alpha=0.25, xticks = 0:8:num_steps, xlims = (0,num_steps),xtickfontsize=14,ytickfontsize=14,yguidefontsize=14,xguidefontsize=14)
		
					pl=plot!(collect(0:num_steps), differentiated_counts_cyclo[ii,:] + progenitor_counts_cyclo[ii,:] , c = :blue, line = :line, label = false,ylims = (0,20000),xlims = (0,num_steps),xlabel ="Time [Hours]",alpha=0.25,title ="cell Cycle = $T pp - dd = $ppdd gamma = $γ",ylabel ="Number of cells")
		
		
			end

			progenitor_counts_cyclo_mean=mean(progenitor_counts_cyclo[1:end,:], dims=1)
			differentiated_counts_cyclo_mean=mean(differentiated_counts_cyclo[1:end,:], dims=1)

	fit_T_cyclo = ExponentialFit(x,progenitor_counts_cyclo_mean[:]+differentiated_counts_cyclo_mean[:],[1.0, 1.0])

	plot!(x,fit_T_cyclo[3],line = (:blue,:dash, 0.5),ribbon = (fit_T_cyclo[4],fit_T_cyclo[5]),fillcolor=:blue,fillalpha=0.2,label=" T fit",legendfontsize=14,ylims = (0,20000),xlims = (0,num_steps),xlabel ="Time [Hours]",alpha=0.25,title ="cell Cycle = $T pp - dd = $ppdd gamma = $γ",ylabel ="Number of cells")
			
		
			#parameters_T5 = fit_exponentialD(x,progenitor_counts_exp_mean[:]+differentiated_counts_exp_mean[:],[0.0, 0.0,1.0])
		
		#T_fitted5=parameters_T5[3] .+ parameters_T5[1] .* exp.(parameters_T5[2] .*x)
				#	plot!(x,T_fitted5,line = (:black,:dash, 3), label=" T fit",legendfontsize=14)

		#parameters_T10all = CI_exponentialD3(x,progenitor_counts_cyclo_mean[:]+differentiated_counts_cyclo_mean[:],[1.0, 1.0])
#parameters_T10=parameters_T10all[2]
	#T_fitted10 = parameters_T10all2[2][1] .* exp.(parameters_T10all2[2][2] .*x)

	#plot!(x,T_fitted10,line = (:blue,:dash, 3),label=" T fit")

	#model_exp(x, p) = p[1] * exp.(p[2] * x)
	#T_fitted10=CI(model_exp,x,progenitor_counts_cyclo_mean[:]+differentiated_counts_cyclo_mean[:],[1.0, 1.0])
	#plot!(T_fitted10.xp,T_fitted10.yp,ribbon=T_fitted10.ci,line = (:blue,:dash, 3),label=" T fit")

#T_fitted10=CI(model_exp,x,progenitor_counts_cyclo_mean[:]+differentiated_counts_cyclo_mean[:],[1.0, 1.0])
	
	#CI_T10 = CI_exponentialD2(x,progenitor_counts_cyclo_mean[:]+differentiated_counts_cyclo_mean[:],[1.0, 1.0])

	#T_fitted10_up= (CI_T10[1][2]) .* exp.((CI_T10[2][2]) .*x)
	#T_fitted10_down= (CI_T10[1][1]) .* exp.((CI_T10[2][1]) .*x)
				#plot!(x,T_fitted10,line = (:blue,:dash, 0.5),ribbon = (T_fitted10_up.-T_fitted10,T_fitted10 .- T_fitted10_down),label=" T fit")
	
	#savefig(p56,"variable2.svg")

	P_cyclo_fit=[1958.27,2080.06,2212.09,2355.73,2512.02,2681.86,2866.06,3065.36,3280.46,3512.02,3760.68,4027.02,4311.6,4614.96,4937.6,5279.99,5642.55,6025.67,6429.7,6854.96,7301.7,7770.11,8260.35,8772.54,9306.7,9862.81,10440.5,11040.5]


	
	plot!(collect(0:num_steps-1),P_cyclo_fit,line = (:red,:dash, 2),label=" P wt")
	
		
	D_cyclo_fit=[0.0,1.09548,6.05667,16.4719,33.5013,58.1105,91.139,133.335,185.385,247.928,321.568,406.859,504.33,614.48,737.827,874.81,1025.88,1191.47,1371.99,1567.88,1779.49,2007.23,2251.46,2512.55,2790.86,3086.72,3400.47,3732.46]


	plot!(collect(0:num_steps-1),D_cyclo_fit,line = (:green,:dash, 2),label=" D wt")

	
	pl56
end

# ╔═╡ 9016fdac-a042-4d21-8a59-0c547229f42a
md" # Comparision with Branching equations: 
now we plot how this dynamics compares with the predicted by the branching equations. "

# ╔═╡ 8b7f9510-39db-41cc-a16b-4871328382b6
begin
	
	
	
	t=collect(0:num_steps)
				ø=0
		
	plot!(t,t->P₀*(1-ø+γ*(ppdd))^(t./T),label=" P predicted ",line = (:red,:dash, 1))
			
	plot!(t,t->D₀+P₀*(((1-ø+γ*(ppdd))^(t./T))-1)*((γ-γ*ppdd)/(γ*ppdd-ø)),label= "D predicted",line = (:green,:dash, 1))
			
	plot!(t,t-> P₀*(1-ø+γ*(ppdd))^(t./T) + D₀ + P₀ *(((1-ø+γ*(ppdd))^(t./T))-1)*((γ-γ*ppdd)/(γ*ppdd-ø)),label= "T predicted",line = (:blue,:dash, 1))


	
			
end

# ╔═╡ 2bf33eab-04db-457c-898a-1eabd61ff958
function cell_division_model_age(P0::Int, D0::Int,T::Number, ppdd::Number, num_steps::Int, num_simulations::Int)
    """
    Simulates a cell division process by tracking the age of each individual progenitor cell.

    Args:
        P0 (Int): The initial number of progenitor cells.
        T (Number): The cell cycle time for progenitor cells.
        ppdd (Number): The probability parameter for division outcome.
            - ppdd = 1: All divisions produce two new progenitors.
            - ppdd = -1: All divisions produce two differentiated cells.
            - ppdd is between -1 and 1: A linear probability calculation is applied.
        num_steps (Int): The number of time steps to simulate.
        num_simulations (Int): The number of times to run the simulation.

    Returns:
        Tuple: A tuple containing two matrices:
               - The first matrix stores progenitor cell counts for each simulation (rows).
               - The second matrix stores differentiated cell counts for each simulation (rows).
    """

    if !(-1 <= ppdd <= 1)
        error("ppdd must be between -1 and 1.")
    end

    prob_progenitor = (1 + ppdd) / 2

    progenitor_counts_matrix = zeros(Int, num_simulations, num_steps + 1)
    differentiated_counts_matrix = zeros(Int, num_simulations, num_steps + 1)

    for sim in 1:num_simulations
        # Initialize progenitor cells with random ages
        progenitor_ages = rand(0.0 :T, P0)
        
        current_differentiated = D0
        
        # Store initial state
        progenitor_counts_matrix[sim, 1] = length(progenitor_ages)
        differentiated_counts_matrix[sim, 1] = current_differentiated

        for t in 1:num_steps
            dividing_cells_indices = []
            
            # Find cells that are ready to divide
            for i in 1:length(progenitor_ages)
                progenitor_ages[i] += 1.0 # Increment age
                if progenitor_ages[i] >= T + rand(-1:2,1)[1] # added this random to remove the sincronicity in cell cycle
                    push!(dividing_cells_indices, i)
                end
            end
            
            # Process divisions
            if !isempty(dividing_cells_indices)
                # Sort indices in reverse to safely delete from the list
                sort!(dividing_cells_indices, rev=true)
                
                for i in dividing_cells_indices
                    # Remove the dividing cell
                    deleteat!(progenitor_ages, i)
                    
                    # Decide the outcome of the division
                    if rand() < prob_progenitor
                        # Add two new progenitor cells with age 0
						# CHANGE THIS, NEWBORN CELLS SHOULD NOT HAVE ALL AGE 0
						newage=0#rand(0:1,1)[1]
                        push!(progenitor_ages, newage/2, -newage)
                    else
                        # Two differentiated cells are produced
                        current_differentiated += 2
                    end
                end
            end
            
            # Store the updated counts
            progenitor_counts_matrix[sim, t + 1] = length(progenitor_ages)
            differentiated_counts_matrix[sim, t + 1] = current_differentiated
        end
    end
    
    return progenitor_counts_matrix, differentiated_counts_matrix
end

# Example usage:
# P0 = 10 (initial progenitors)
# T = 5 (cell cycle time)
# ppdd = 0.5 (probability bias towards progenitors)
# num_steps = 20 (simulation duration)
# num_simulations = 5 (number of times to run the simulation)

# progenitor_results, differentiated_results = cell_division_model_age(10, 5, 0.5, 20, 5)

# To view the results:
# println("Progenitor cell counts matrix (age-based): \n", progenitor_results)
# println("\nDifferentiated cell counts matrix (age-based): \n", differentiated_results)

# ╔═╡ cd79abe8-0e29-4fe9-bb5e-0be9334973c3
function fit_exponentialD(x, y, p0)
    # Define the exponential function
    model(x, p) = p[3] .+ (p[1] * exp.(p[2] * x))

    # Perform the curve fitting
    fit = curve_fit(model, x, y, p0)

    # Extract the optimal parameters
    params = fit.param

    return params
end

# ╔═╡ e34c1805-970f-4677-a1ff-af2c695c1427
md"If we try the exponential fitting, we obtain."

# ╔═╡ 1eff0e6c-3cde-4600-a669-f7a87e0b15c7
md"Now we plot the average of the simulations and the fitting"

# ╔═╡ 230c85e3-82ac-4456-bf7a-32bd0eacf3ea
function fit_exponential(x, y, p0)
    # Define the exponential function
    model(x, p) = p[1] * exp.(p[2] * x)

    # Perform the curve fitting
    fit = curve_fit(model, x, y, p0)

    # Extract the optimal parameters
    params = fit.param

    return params
end

# ╔═╡ 4ce8e7ac-4c55-4ab5-be59-3a9bfe71a3f0
function fit_linear(x, y, p0)
    # Define the exponential function
    model(x, p) = p[1] .+ (p[2] .* x)

    # Perform the curve fitting
    fit = curve_fit(model, x, y, p0)

    # Extract the optimal parameters
    params = fit.param

    return params
end

# ╔═╡ 226d2944-b916-4c12-b568-547889296ed7
function CI_exponential(x, y, p0)
    # Define the exponential function
    #model(x, p) = (p[1] * exp.(p[2] * x))

    # Perform the curve fitting
     fit = curve_fit(model_exponential, x, y, p0)

    # Extract the optimal parameters
    params = fit.param
	error = confidence_interval(fit, 0.05)

    return error 
end

# ╔═╡ 363d8679-1efb-4115-be4d-709ea7eeff5e
begin
	CI_T8 = CI_exponential(x,progenitor_counts_exp_mean[:]+differentiated_counts_exp_mean[:],[1.0, 1.0])
	CI1=[CI_T8[1][2] - CI_T8[1][1],CI_T8[2][2] - CI_T8[2][1]]
end

# ╔═╡ 6a84ccab-93bd-4e4a-9ddc-fd9644d69e9e
function CI_exponential2(x, y, p0)
    # Define the exponential function
    #model(x, p) = (p[1] * exp.(p[2] * x))

    # Perform the curve fitting
     fit = curve_fit(model_exponential, x, y, p0)

    # Extract the optimal parameters
    params = fit.param
	error = confidence_interval(fit, 0.05)

    return params 
end

# ╔═╡ 99463415-4446-440b-a08c-849298173968
CI_T8_params = CI_exponential2(x,progenitor_counts_exp_mean[:]+differentiated_counts_exp_mean[:],[1.0, 1.0])

# ╔═╡ 549a7189-f1b0-4bca-a5f9-87aef04ecdb5
# ╠═╡ disabled = true
#=╠═╡
begin

		
	CI_T8 = CI_exponentialD2(x,progenitor_counts_exp_mean[:]+differentiated_counts_exp_mean[:],[1.0, 1.0])
	
	
	T_fitted8_up= (CI_T8[1][2]) .* exp.((CI_T8[2][2]) .*x)
	T_fitted8_down= (CI_T8[1][1]) .* exp.((CI_T8[2][1]) .*x)
				plot(x,T_fitted8,line = (:blue,:dash, 0.5),ribbon = (T_fitted8_up.-T_fitted8,T_fitted8 .- T_fitted8_down),label=" T fit")
	
		
		
end
  ╠═╡ =#

# ╔═╡ b6859bbe-f71f-463a-a490-68842f9d2e1f
#=╠═╡
CI_T8
  ╠═╡ =#

# ╔═╡ 06669cec-1ee8-4004-8adf-3fcef15ed3ab
#=╠═╡
T_fitted8 .- T_fitted8_up
  ╠═╡ =#

# ╔═╡ bbac0054-6f02-4ff7-b4c5-0844876c634f
#=╠═╡
CI_T8[2][2]-CI_T8[2][1]
  ╠═╡ =#

# ╔═╡ e209a77f-b878-445f-ab3a-16ffb7d5dd3c
md"params for variable T are 2007.73 and 0.077392, for constant T are 2346.84 and 0.0700706; CI for exp data 141.191 and 
0.00305794; CI for constant T 203.395 and 0.00382379 "

# ╔═╡ 086c15ae-2a39-4294-baef-37d7e3369213
begin
	p5555=plot(bar([141.191/2007.73,203.395/2346.84]),bar([0.00305794/0.077392,0.00382379/0.0700706]), legend= false)
	#savefig(p5555,"BarPlotCI_wt.svg")
end

# ╔═╡ ed8552a2-2398-4737-9d4a-8790183c2dd5
(203.395/2346.84 - 141.191/2007.73)/ (141.191/2007.73)

# ╔═╡ a670db8f-2169-49f2-a6b9-f14243e3b1ef
(0.00382379/0.0700706 -0.00305794/0.077392)/ (0.00305794/0.077392)

# ╔═╡ 84544ddd-df13-4505-9084-b819aeaf4bab
pp_dd_wt = [0.9999019715281368, 0.9994661508255139, 0.9987549056398484, 0.9978173983468944, 0.996681025339338, 0.9953650403346024, 0.9938843941666846, 0.9922513891595817, 0.9904765388113064, 0.9885690685237543, 0.9865372309939309, 0.9843885166210414, 0.9821298002286808, 0.9797674470557268, 0.9773073915751105, 0.9747551975518918, 0.972116104773195, 0.9693950660783426, 0.9665967771834083, 0.9637257010566954, 0.9607860881092545, 0.9577819931268385, 0.9547172896339264, 0.9515956822114192, 0.948420717167846, 0.9451957918735899, 0.9419241630001065, 0.9386089538560294, 0.9352531609717072, 0.9318596600552063, 0.9284312114180128, 0.9249704649507907, 0.9214799647152065, 0.9179621532049896, 0.9144193753216514, 0.910853882100858, 0.907267834221062, 0.9036633053193701, 0.900042285136511, 0.8964066825093596, 0.8927583282255834, 0.8890989777542045, 0.8854303138625467, 0.8817539491295484, 0.878071428362829, 0.8743842309273706, 0.8706937729907389, 0.8670014096912024, 0.8633084372324878, 0.8596160949090899, 0.855925567066659, 0.8522379849989011, 0.8485544287855795, 0.8448759290726005, 0.8412034687970242, 0.8375379848593347, 0.8338803697440973, 0.8302314730912804, 0.8265921032193863, 0.8229630286023359, 0.8193449793010253, 0.8157386483509662, 0.8121446931074688, 0.8085637365491947, 0.8049963685415575, 0.8014431470606238, 0.7979045993789103, 0.7943812232140278, 0.7908734878408595, 0.7873818351686624, 0.7839066807835474, 0.7804484149577999, 0.7770074036262176, 0.7735839893311237, 0.7701784921361657, 0.7667912105100487, 0.7634224221817452, 0.7600723849658444, 0.7567413375618479, 0.7534295003252807, 0.7501370760135444, 0.7468642505059534, 0.7436111934989258, 0.7403780591777941, 0.7371649868648136, 0.7339721016449857, 0.730799514969341, 0.7276473252379045, 0.7245156183612436, 0.7214044683023211, 0.7183139375989324, 0.7152440778673862, 0.7121949302880699, 0.7091665260730244, 0.7061588869169545, 0.7031720254312185, 0.7002059455623201, 0.6972606429942927, 0.6943361055366452, 0.6914323134977105, 0.6885492400435665, 0.685686851543957, 0.6828451079048822, 0.6800239628882558, 0.6772233644198592, 0.6744432548850161, 0.6716835714129876, 0.6689442461506112, 0.6662252065246402, 0.6635263754947255, 0.6608476717953897, 0.6581890101693214, 0.655550301591157, 0.6529314534819621, 0.650332369915674, 0.6477529518168805, 0.6451930971506661, 0.6426527011051448, 0.6401316562655194, 0.6376298527823602, 0.6351471785318665, 0.6326835192698756, 0.6302387587796843, 0.6278127790131961, 0.6254054602265339, 0.6230166811098322, 0.6206463189110502, 0.618294249555497, 0.6159603477589509, 0.6136444871370202, 0.6113465403088006, 0.609066378996736, 0.6068038741218762, 0.6045588958941864, 0.6023313139000818, 0.6001209971850572, 0.5979278143328681, 0.5957516335412756, 0.5935923226939165, 0.5914497494292217, 0.5893237812059321, 0.5872142853655741, 0.5851211291918235, 0.583044179967291, 0.5809833050274145, 0.578938371811507, 0.5769092479117937, 0.5748958011195183, 0.5728978994690415, 0.5709154112793393, 0.5689482051939706, 0.566996150218195, 0.5650591157548749, 0.5631369716378141, 0.5612295881637157, 0.5593368361222102, 0.5574585868243863, 0.5555947121293118, 0.553745084469396, 0.551909576874196, 0.5500880629926773, 0.5482804171142147, 0.5464865141882371, 0.5447062298425767, 0.542939440400932, 0.541186022898694, 0.5394458550980453, 0.5377188155018718, 0.5360047833666822, 0.5343036387146207, 0.532615262344396, 0.5309395358415233, 0.5292763415877029, 0.5276255627692104, 0.5259870833846922, 0.5243607882521837, 0.522746563015462, 0.5211442941495468, 0.5195538689658374, 0.5179751756163984, 0.516408103097834, 0.5148525412544571, 0.513308380781045, 0.5117755132250231, 0.5102538309882216, 0.508743227328112, 0.5072435963585459, 0.505754833050362, 0.5042768332312877, 0.5028094935855182, 0.5013527116530045, 0.49990638582853775, 0.4984704153602754, 0.49704470034796655, 0.4956291417410703, 0.4942236413364817, 0.4928281017759923, 0.49144242654364717, 0.4900665199624789, 0.4887002871915369, 0.48734363422242377, 0.4859964678755809, 0.48465869579657683, 0.483330226452048, 0.48201096912561275, 0.48070083391358914, 0.47939973172046224, 0.4781075742544637, 0.47682427402272437, 0.47554974432651903, 0.47428389925634307, 0.47302665368686725, 0.47177792327191204, 0.47053762443899133, 0.469305674384254, 0.46808199106713694, 0.46686649320469015, 0.46565910026635315, 0.4644597324681663, 0.4632683107674056, 0.4620847568567102, 0.4609089931586047, 0.4597409428195277, 0.4585805297043186, 0.4574276783903449, 0.45628231416154025, 0.45514436300288524, 0.45401375159425417, 0.4528904073047339, 0.45177425818678785, 0.4506652329702718, 0.44956326105647365, 0.4484682725127026, 0.4473801980657373, 0.44629896909654315, 0.4452245176341081, 0.44415677634959966, 0.4430956785507946, 0.4420411581759539, 0.4409931497880934, 0.4399515885693413, 0.43891641031505746, 0.4378875514280822, 0.4368649489131044, 0.43584854037090326, 0.4348382639926477, 0.43383405855436097, 0.4328358634113228, 0.43184361849229247, 0.4308572642942669, 0.4298767418766104, 0.4289019928560119, 0.42793295940061893, 0.426969584224927, 0.42601181058414034, 0.42505958226919605, 0.42411284360114393, 0.4231715394259721, 0.42223561510955576, 0.42130501653216396, 0.42037969008366166, 0.41945958265816535, 0.4185446416490797, 0.41763481494402077, 0.4167300509200205, 0.4158302984382705, 0.4149355068395764, 0.41404562593930544, 0.41316060602249416, 0.41228039783944326, 0.4114049526006083, 0.4105342219721128, 0.4096681580710818, 0.4088067134610498, 0.40794984114745464, 0.40709749457302974, 0.40624962761342975, 0.4054061945727614, 0.4045671501792296, 0.4037324495808691, 0.40290204834112264, 0.40207590243469243, 0.40125396824325743, 0.400436202551437, 0.39962256254258144, 0.3988130057946799, 0.3980074902763435, 0.39720597434289767, 0.3964084167323009, 0.39561477656137295, 0.39482501332179193, 0.39403908687636624, 0.3932569574551271, 0.3924785856518641, 0.39170393242011714, 0.390932959069558, 0.3901656272626244, 0.3894018990106003, 0.38864173667034885, 0.387885102940609, 0.38713196085864915, 0.38638227379674295, 0.38563600545898313, 0.3848931198776785, 0.38415358141018324, 0.3834173547355979, 0.3826844048515953, 0.3819546970710481, 0.38122819701912697, 0.38050487062990085, 0.37978468414343947, 0.3790676041026313, 0.37835359735041457, 0.3776426310263288, 0.37693467256404206, 0.3762296896881916, 0.3755276504115708, 0.3748285230322309, 0.37413227613071875, 0.37343887856725294, 0.37274829947907184, 0.3720605082776059, 0.3713754746459132, 0.37069316853580525, 0.37001356016557224, 0.3693366200170728, 0.3686623188335108, 0.3679906276163806, 0.367321517623682, 0.3666549603667978, 0.3659909276085552, 0.36532939136047143, 0.36467032388056997, 0.36401369767097136, 0.3633594854756413, 0.36270766027791795, 0.362058195298524, 0.36141106399308404, 0.3607662400500793, 0.3601236973885607, 0.35948341015607366, 0.35884535272650725, 0.35820949969793175, 0.35757582589065573, 0.35694430634505747, 0.3563149163196137, 0.3556876312888395, 0.35506242694147344, 0.3544392791783537, 0.353818164110576, 0.3531990580575176, 0.3525819375451212, 0.3519667793038606, 0.351353560267045, 0.35074225756886546, 0.35013284854277443, 0.34952531071964094, 0.3489196218259441, 0.3483157597822449, 0.34771370270114305, 0.34711342888608876, 0.3465149168292553, 0.3459181452102384, 0.34532309289421664, 0.34472973893048575, 0.34413806255085716, 0.343548043168137, 0.34295966037440967, 0.34237289393986303, 0.3417877238108939, 0.34120413010897915, 0.3406220931290117, 0.34004159333783135, 0.3394626113730654, 0.33888512804135695, 0.3383091243173198, 0.33773458134186324, 0.33716148042114685, 0.3365898030249591, 0.33601953078564123, 0.3354506454965707, 0.3348831291110541, 0.33431696374096465, 0.3337521316554952, 0.33318861527996085, 0.3326263971945582, 0.33206546013310856, 0.33150578698197725, 0.3309473607788006, 0.3303901647113715, 0.32983418211645815, 0.32927939647871646, 0.3287257914296358, 0.32817335074619886, 0.3276220583500113, 0.3270718983062361, 0.32652285482242194, 0.3259749122474114, 0.3254280550705065]

# ╔═╡ 7623e7dc-6c0c-476e-a44a-796542b3a5bd
begin
	model_lin(t, p) = p[1] .+ p[2] * t
	fitted_data=CI(model_lin,[1, 2, 3], [1, 2.1,3.1], [0.0, 0.0])
	plot(fitted_data.xp,fitted_data.yp,ribbon=fitted_data.ci)
end

# ╔═╡ 766e54c0-bc0b-411c-a5c4-f3af12103e2c
model_exp(x, p) = p[1] * exp.(p[2] * x)

# ╔═╡ 35f1618a-bfe0-4402-86a5-c56a616ef673
# ╠═╡ disabled = true
#=╠═╡
T_wt = [11.992323854090353, 11.97866401040593, 11.962684876146252, 11.94481263084379, 11.925284385817944, 11.904266312939306, 11.881887001748378, 11.858251860196367, 11.833450615011024, 11.807561691548784, 11.78065498038491, 11.752793688637519, 11.724035635151754, 11.694434189290002, 11.664038971392662, 11.632896388304546, 11.601050051321858, 11.568541108386519, 11.535408512234026, 11.501689239996113, 11.467418475310163, 11.432629761153368, 11.397355129403133, 11.361625211850429, 11.325469336138783, 11.288915609413133, 11.25199099189134, 11.214721361961388, 11.177131574345733, 11.13924551228387, 11.101086134743847, 11.062675519376837, 11.024034901763326, 10.985184711573629, 10.946144605921987, 10.906933500401939, 10.867569597973311, 10.828070416049929, 10.788452811952745, 10.748733006878116, 10.708926608618608, 10.669048633082827, 10.629113524783053, 10.589135176345682, 10.549126947183165, 10.50910168132706, 10.469071724576594, 10.429048940921922, 10.389044728360423, 10.349070034145637, 10.309135369436369, 10.269250823498927, 10.229426077357545, 10.189670417032096, 10.149992746335938, 10.110401599239536, 10.07090515186294, 10.031511234082124, 9.992227340786757, 9.953060642775034, 9.914017997332879, 9.875105958492068, 9.836330786973392, 9.797698459845325, 9.759214679878385, 9.720884884641865, 9.682714255321256, 9.644707725270205, 9.606869988325743, 9.569205506862179, 9.53171851962121, 9.494413049296893, 9.45729290991078, 9.420361713954387, 9.383622879330495, 9.347079636091802, 9.310735032945146, 9.274591943623063, 9.238653072995504, 9.20292096305334, 9.167397998671662, 9.132086413220001, 9.096988294004738, 9.062105587524073, 9.027440104585025, 8.992993525243563, 8.95876740361879, 8.924763172523125, 8.890982147975908, 8.857425533566731, 8.824094424682052, 8.790989812598664, 8.758112588445814, 8.725463547050646, 8.693043390648281, 8.660852732486592, 8.628892100300746, 8.597161939694326, 8.565662617395109, 8.534394424407916, 8.503357579078, 8.472552230036877, 8.441978459057477, 8.411636283826528, 8.381525660605561, 8.351646486819346, 8.32199860355412, 8.292581797962237, 8.263395805607788, 8.234440312705065, 8.205714958310672, 8.177219336420313, 8.148952997996407, 8.120915452940894, 8.09310617198237, 8.06552458851098, 8.03817010034455, 8.011042071424795, 7.984139833482481, 7.957462687605896, 7.931009905785038, 7.904780732388333, 7.878774385585008, 7.852990058725502, 7.827426921664883, 7.802084122040234, 7.776960786512418, 7.7520560219395245, 7.727368916537087, 7.702898540969992, 7.678643949425615, 7.654604180630158, 7.630778258832956, 7.607165194768594, 7.583763986558111, 7.560573620594119, 7.537593072388404, 7.514821307383468, 7.4922572817410265, 7.469899943091843, 7.447748231261304, 7.425801078967184, 7.404057412489747, 7.382516152314172, 7.361176213748334, 7.340036507520074, 7.319095940343216, 7.298353415467097, 7.277807833201216, 7.2574580914216344, 7.237303086049875, 7.217341711521559, 7.1975728612256376, 7.177995427935055, 7.1586083042125255, 7.1394103828011595, 7.1204005569955005, 7.10157772100605, 7.082940770296557, 7.064488601911633, 7.046220114790589, 7.028134210065847, 7.010229791348148, 6.992505765000683, 6.974961040393507, 6.957594530156427, 6.940405150413259, 6.923391821005414, 6.90655346570638, 6.889889012424725, 6.873397393397458, 6.857077545374101, 6.840928409788134, 6.824948932924696, 6.809138066076192, 6.793494765689075, 6.778017993503919, 6.762706716687991, 6.747559907959452, 6.732576545703987, 6.71775561408511, 6.703096103148388, 6.68859700891765, 6.674257333486716, 6.660076085102726, 6.646052278246871, 6.632184933707715, 6.618473078648551, 6.604915746669268, 6.591511977869162, 6.578260818896707, 6.565161322998448, 6.552212550064125, 6.539413566668355, 6.526763446105895, 6.514261268423639, 6.501906120450243, 6.489697095818882, 6.477633294994551, 6.465713825286851, 6.453937800866992, 6.442304342782116, 6.430812578960661, 6.41946164422412, 6.40825068028674, 6.397178835758846, 6.386245266145544, 6.3754491338431585, 6.364789608133173, 6.354265865176926, 6.343877088001708, 6.333622466494032, 6.323501197379731, 6.31351248421658, 6.3036555373703225, 6.293929573999309, 6.28433381803294, 6.274867500152722, 6.265529857765173, 6.256320134980392, 6.247237582585214, 6.238281458016878, 6.229451025334544, 6.220745555191163, 6.2121643248001, 6.203706617910912, 6.195371724767996, 6.187158942087136, 6.179067573014374, 6.1710969270965075, 6.163246320241766, 6.155515074689243, 6.147902518965674, 6.140407987854824, 6.133030822354323, 6.1257703696424555, 6.118625983035133, 6.111597021949159, 6.104682851860598, 6.09788284426906, 6.091196376651181, 6.084622832425357, 6.0781616009069195, 6.071812077270008, 6.065573662502473, 6.059445763368827, 6.053427792362403, 6.047519167668658, 6.041719313118427, 6.036027658149961, 6.030443637762108, 6.024966692474117, 6.019596268281464, 6.0143318166151625, 6.009172794295935, 6.004118663494258, 5.99916889168411, 5.9943229516053576, 5.989580321212586, 5.9849404836426165, 5.98040292716182, 5.975967145130195, 5.971632635954826, 5.967398903049789, 5.9632654547915624, 5.9592318044779535, 5.955297470284283, 5.951461975223578, 5.947724847102576, 5.944085618479755, 5.940543826623827, 5.937099013473587, 5.933750725593244, 5.930498514135263, 5.927341934793776, 5.924280547770052, 5.921313917724761, 5.918441613744859, 5.915663209295945, 5.912978282187211, 5.910386414527355, 5.907887192690172, 5.905480207269082, 5.903165053042194, 5.900941328928777, 5.8988086379563995, 5.896766587215786, 5.894814787827241, 5.89295285489858, 5.89118040749101, 5.889497068576692, 5.887902465006837, 5.886396227469543, 5.884977990454642, 5.883647392216289, 5.8824040747388775, 5.881247683697316, 5.880177868422242, 5.879194281864123, 5.8782965805598035, 5.87748442459233, 5.876757477562375, 5.876115406545657, 5.875557882066412, 5.875084578056226, 5.874695171825706, 5.8743893440244115, 5.874166778614942, 5.874027162831017, 5.873970187152781, 5.873995545267006, 5.874102934040791, 5.874292053480251, 5.8745626067116525, 5.874914299936843, 5.8753468424088835, 5.87585994639719, 5.87645332716122, 5.877126702912923, 5.877879794792794, 5.878712326833374, 5.879624025935373, 5.88061462183122, 5.8816838470626545, 5.882831436943723, 5.884057129539255, 5.8853606656273385, 5.88674178868072, 5.8882002448296635, 5.889735782837654, 5.891348154073183, 5.8930371124827055, 5.894802414559956, 5.896643819323427, 5.898561088283302, 5.900553985422463, 5.90262227716042, 5.904765732335989, 5.906984122174033, 5.909277220264783, 5.9116448025329795, 5.914086647218392, 5.916602534843772, 5.919192248196393, 5.92185557229553, 5.924592294377361, 5.927402203860784, 5.930285092330228, 5.933240753506499, 5.936268983227611, 5.9393695794210695, 5.94254234208302, 5.9457870732523155, 5.949103576991121, 5.952491659358041, 5.955951128389066, 5.959481794070549, 5.963083468322696, 5.966755964971118, 5.970499099730423, 5.97431269017891, 5.978196555737459, 5.982150517648288, 5.9861743989564085, 5.99026802448308, 5.994431220810213, 5.9986638162547266, 6.002965640854487, 6.00733652633929, 6.011776306119693, 6.016284815258545, 6.0208618904587405, 6.025507370037239, 6.0302210939092875, 6.035002903566646, 6.039852642061161, 6.044770153981676, 6.049755285439709, 6.054807884045808, 6.059927798895177, 6.065114880546036, 6.0703689810038695, 6.075689953699778, 6.081077653477021, 6.086531936567858, 6.092052660580996, 6.097639684479406, 6.103292868565964, 6.1090120744639895, 6.114797165102164, 6.12064800469515, 6.126564458727844, 6.1325463939389175, 6.138593678302923, 6.144706181014823, 6.1508837724737075, 6.1571263242630225, 6.163433709142065, 6.16980580101953]
  ╠═╡ =#

# ╔═╡ 992b9c3f-ad40-4e37-8f31-e1e78c1d9f22
# ╠═╡ disabled = true
#=╠═╡
gamma_wt= [1.0000000000000029, 0.9984358068660959, 0.9968788442842024, 0.9953291122543226, 0.9937866107764566, 0.9922513398506037, 0.9907232994767645, 0.989202489654939, 0.987688910385127, 0.9861825616673285, 0.9846834435015437, 0.9831915558877723, 0.9817068988260145, 0.9802294723162703, 0.9787592763585395, 0.9772963109528225, 0.9758405760991189, 0.974392071797429, 0.9729507980477528, 0.9715167548500896, 0.9700899422044404, 0.9686703601108047, 0.9672580085691826, 0.965852887579574, 0.964454997141979, 0.9630643372563976, 0.9616809079228297, 0.9603047091412753, 0.9589357409117345, 0.9575740032342072, 0.9562194961086938, 0.9548722195351935, 0.9535321735137071, 0.9521993580442341, 0.9508737731267746, 0.9495554187613289, 0.9482442949478965, 0.946940401686478, 0.9456437389770728, 0.9443543068196811, 0.9430721052143032, 0.9417971341609386, 0.9405293936595875, 0.9392688837102503, 0.9380156043129264, 0.9367695554676163, 0.9355307371743198, 0.9342991494330367, 0.9330747922437671, 0.9318576656065112, 0.9306477695212687, 0.9294451039880398, 0.9282496690068247, 0.927061464577623, 0.9258804907004348, 0.9247067473752603, 0.9235402346020991, 0.9223809523809516, 0.921228900711818, 0.9200840795946974, 0.9189464890295906, 0.9178161290164977, 0.9166929995554178, 0.9155771006463518, 0.9144684322892991, 0.9133669944842603, 0.9122727872312348, 0.9111858105302231, 0.9101060643812248, 0.90903354878424, 0.9079682637392686, 0.906910209246311, 0.9058593853053671, 0.9048157919164368, 0.9037794290795198, 0.9027502967946165, 0.901728395061727, 0.9007137238808506, 0.8997062832519878, 0.8987060731751386, 0.8977130936503033, 0.8967273446774813, 0.8957488262566731, 0.894777538387878, 0.8938134810710967, 0.892856654306329, 0.8919070580935751, 0.8909646924328342, 0.8900295573241073, 0.889101652767394, 0.888180978762694, 0.8872675353100076, 0.886361322409335, 0.8854623400606756, 0.88457058826403, 0.8836860670193979, 0.8828087763267793, 0.8819387161861744, 0.881075886597583, 0.8802202875610051, 0.8793719190764407, 0.8785307811438902, 0.8776968737633529, 0.8768701969348295, 0.8760507506583196, 0.8752385349338231, 0.8744335497613398, 0.8736357951408708, 0.8728452710724149, 0.8720619775559726, 0.8712859145915443, 0.8705170821791289, 0.8697554803187273, 0.8690011090103393, 0.8682539682539652, 0.867514058049604, 0.866781378397257, 0.8660559292969234, 0.8653377107486031, 0.8646267227522966, 0.8639229653080035, 0.863226438415724, 0.8625371420754582, 0.8618550762872057, 0.8611802410509669, 0.8605126363667418, 0.8598522622345302, 0.8591991186543319, 0.8585532056261473, 0.8579145231499765, 0.8572830712258191, 0.8566588498536754, 0.8560418590335452, 0.8554320987654285, 0.8548295690493252, 0.8542342698852358, 0.8536462012731597, 0.8530653632130971, 0.8524917557050485, 0.8519253787490128, 0.8513662323449912, 0.8508143164929831, 0.8502696311929883, 0.849732176445007, 0.8492019522490396, 0.8486789586050858, 0.8481631955131451, 0.8476546629732186, 0.8471533609853052, 0.8466592895494055, 0.8461724486655191, 0.8456928383336466, 0.8452204585537876, 0.8447553093259422, 0.8442973906501104, 0.843846702526292, 0.8434032449544872, 0.8429670179346959, 0.8425380214669181, 0.8421162555511542, 0.8417017201874039, 0.8412944153756668, 0.8408943411159439, 0.8405014974082335, 0.8401158842525372, 0.8397375016488545, 0.8393663495971851, 0.8390024280975298, 0.8386457371498877, 0.8382962767542594, 0.8379540469106445, 0.8376190476190427, 0.8372912788794554, 0.8369707406918813, 0.8366574330563202, 0.8363513559727732, 0.8360525094412395, 0.8357608934617197, 0.8354765080342134, 0.8351993531587207, 0.8349294288352415, 0.8346667350637759, 0.8344112718443233, 0.8341630391768847, 0.83392203706146, 0.8336882654980484, 0.8334617244866505, 0.8332424140272662, 0.8330303341198954, 0.8328254847645381, 0.8326278659611945, 0.8324374777098643, 0.832254320010548, 0.832078392863245, 0.8319096962679556, 0.8317482302246796, 0.8315939947334172, 0.8314469897941688, 0.8313072154069335, 0.8311746715717119, 0.8310493582885039, 0.8309312755573097, 0.8308204233781287, 0.8307168017509614, 0.8306204106758073, 0.8305312501526672, 0.8304493201815406, 0.8303746207624274, 0.8303071518953283, 0.8302469135802419, 0.8301939058171697, 0.8301481286061108, 0.8301095819470655, 0.8300782658400335, 0.8300541802850158, 0.8300373252820112, 0.83002770083102, 0.8300253069320429, 0.8300301435850791, 0.8300422107901282, 0.8300615085471917, 0.8300880368562684, 0.8301217957173586, 0.8301627851304628, 0.83021100509558, 0.8302664556127112, 0.8303291366818559, 0.8303990483030139, 0.8304761904761855, 0.8305605632013711, 0.8306521664785697, 0.8307510003077823, 0.8308570646890082, 0.8309703596222479, 0.8310908851075005, 0.8312186411447673, 0.831353627734048, 0.8314958448753412, 0.8316452925686487, 0.8318019708139696, 0.8319658796113041, 0.8321370189606525, 0.8323153888620138, 0.832500989315389, 0.8326938203207777, 0.8328938818781799, 0.8331011739875958, 0.8333156966490256, 0.8335374498624684, 0.8337664336279249, 0.834002647945395, 0.8342460928148785, 0.8344967682363758, 0.8347546742098868, 0.8350198107354105, 0.8352921778129487, 0.8355717754425, 0.8358586036240652, 0.8361526623576443, 0.8364539516432361, 0.8367624714808417, 0.8370782218704609, 0.8374012028120938, 0.8377314143057404, 0.8380688563514005, 0.838413528949074, 0.8387654320987612, 0.8391245658004616, 0.8394909300541757, 0.8398645248599035, 0.8402453502176452, 0.8406334061273997, 0.8410286925891686, 0.8414312096029506, 0.8418409571687462, 0.8422579352865553, 0.8426821439563783, 0.8431135831782144, 0.843552252952064, 0.8439981532779275, 0.8444512841558045, 0.8449116455856953, 0.8453792375675995, 0.8458540601015168, 0.8463361131874481, 0.8468253968253927, 0.8473219110153505, 0.8478256557573234, 0.8483366310513085, 0.8488548368973079, 0.8493802732953204, 0.8499129402453465, 0.8504528377473857, 0.8509999658014396, 0.8515543244075059, 0.8521159135655862, 0.8526847332756806, 0.8532607835377883, 0.853844064351909, 0.8544345757180434, 0.8550323176361918, 0.8556372901063536, 0.8562494931285294, 0.8568689267027181, 0.8574955908289201, 0.8581294855071366, 0.8587706107373663, 0.8594189665196095, 0.8600745528538665, 0.8607373697401364, 0.8614074171784201, 0.862084695168718, 0.8627692037110286, 0.863460942805353, 0.864159912451691, 0.8648661126500428, 0.8655795434004079, 0.8663002047027872, 0.867028096557179, 0.8677632189635849, 0.8685055719220047, 0.8692551554324379, 0.8700119694948849, 0.8707760141093446, 0.8715472892758183, 0.8723257949943055, 0.8731115312648063, 0.8739044980873207, 0.8747046954618491, 0.8755121233883902, 0.8763267818669449, 0.877148670897514, 0.8779777904800956, 0.8788141406146919, 0.8796577213013015, 0.8805085325399242, 0.8813665743305605, 0.8822318466732111, 0.8831043495678743, 0.8839840830145518, 0.8848710470132426, 0.8857652415639465, 0.8866666666666643, 0.887575322321396, 0.8884912085281407, 0.8894143252868993, 0.8903446725976716, 0.8912822504604567, 0.8922270588752559, 0.8931790978420693, 0.8941383673608951, 0.8951048674317359, 0.8960785980545889, 0.8970595592294559, 0.8980477509563369, 0.8990431732352311, 0.9000458260661384, 0.9010557094490601, 0.9020728233839943, 0.9030971678709427, 0.9041287429099054, 0.9051675485008808, 0.9062135846438693, 0.9072668513388726, 0.908327348585888, 0.9093950763849181, 0.9104700347359618, 0.9115522236390188, 0.9126416430940885, 0.9137382931011737, 0.9148421736602708, 0.9159532847713816, 0.9170716264345069, 0.9181971986496444, 0.9193300014167969, 0.920470034735962, 0.9216172986071409, 0.9227717930303336, 0.9239335180055401, 0.9251024735327589, 0.9262786596119923, 0.9274620762432393, 0.9286527234264996, 0.9298506011617735, 0.9310557094490615, 0.9322680482883621, 0.9334876176796769, 0.9347144176230053, 0.9359484481183464, 0.937189709165702, 0.9384382007650705, 0.9396939229164532, 0.940956875619849, 0.9422270588752588, 0.9435044726826813, 0.9447891170421185, 0.9460809919535682, 0.9473800974170321, 0.94868643343251, 0.9500000000000008]
  ╠═╡ =#

# ╔═╡ 085c4d64-7b42-4b45-aa09-940960e15b64
md" # Appendix: interpolate vectors

This piece of code is used to generate vectors of 28 time points from eth experimetal fitings"

# ╔═╡ cbf6839d-ed5f-4cf5-9777-ecf4cbe39048
ppdd_wt=[0.999902,0.975417,0.930209,0.877252,0.823097,0.771188,0.723133,0.679505,0.640318,0.605307,0.574082,0.546223,0.521322,0.499002,0.478921,0.460779,0.444315,0.429299,0.415532,0.402841,0.391076,0.380105,0.369813,0.3601,0.350878,0.342069,0.333606,0.325428]

# ╔═╡ 4f060e0e-466c-4522-a70c-48ff6a79329e
T_wt=[11.9923,11.641,11.1209,10.5402,9.95451,9.39451,8.87607,8.40606,7.98613,7.61504,7.28998,7.0076,6.76441,6.55701,6.38225,6.2373,6.11968,6.0272,5.95792,5.9102,5.88263,5.87398,5.88319,5.90936,5.95174,6.00964,6.08249,6.16981]

# ╔═╡ 1fa2a51c-2d8f-4554-bdb1-44a50f659d0b
P_wt=[1958.2739915997108, 1966.232487484, 1974.2208904812967, 1982.2392931499605, 1990.2877881725376, 1998.36646835448, 2006.4754266228254, 2014.614756024871, 2022.784549726839, 2030.9849010125124, 2039.2159032818715, 2047.4776500496992, 2055.77023494418, 2064.0937517054876, 2072.448294184343, 2080.8339563405702, 2089.250832241623, 2097.6990160611167, 2106.1786020773184, 2114.6896846716368, 2123.2323583270922, 2131.806717626777, 2140.412857252281, 2149.0508719821228, 2157.7208566901495, 2166.4229063439243, 2175.157116003107, 2183.923580817792, 2192.722396026864, 2201.553656956306, 2210.41745901751, 2219.313897705566, 2228.2430685975223, 2237.205067350653, 2246.1999897006776, 2255.2279314599955, 2264.2889885158716, 2273.383256828631, 2282.5108324298244, 2291.6718114203645, 2300.8662899686724, 2310.0943643087808, 2319.356130738434, 2328.651685617158, 2337.98112536433, 2347.344546457209, 2356.742045428971, 2366.1737188666993, 2375.6396634093803, 2385.139975745876, 2394.6747526128597, 2404.244090792765, 2413.84808711168, 2423.4868384372553, 2433.1604416765795, 2442.868993774027, 2452.6125917091035, 2462.3913324942637, 2472.205313172713, 2482.054630816184, 2491.9393825227025, 2501.859665414334, 2511.815576634902, 2521.807213347697, 2531.834672733159, 2541.898051986547, 2551.997448315585, 2562.1329589380866, 2572.3046810795677, 2582.5127119708313, 2592.7571488455396, 2603.0380889377584, 2613.355629479492, 2623.7098676981877, 2634.1009008142305, 2644.528826038412, 2654.9937405693695, 2665.4957415910408, 2676.0349262700465, 2686.6113917531, 2697.225235164364, 2707.8765536028077, 2718.5654441395386, 2729.292003815102, 2740.0563296367773, 2750.8585185758434, 2761.6986675648345, 2772.576873494753, 2783.4932332122876, 2794.4478435170004, 2805.44080115849, 2816.472202833537, 2827.5421451832276, 2838.6507247900654, 2849.798038175046, 2860.9841817947267, 2872.2092520382644, 2883.473345224444, 2894.7765575986723, 2906.118985329958, 2917.5007245078796, 2928.9218711395133, 2940.382521146355, 2951.882770361222, 2963.4227145251193, 2975.0024492841026, 2986.6220701861084, 2998.281672677764, 3009.9813521011893, 3021.721203690753, 3033.5013225698412, 3045.3218037475704, 3057.1827421154994, 3069.0842324443247, 3081.026369380537, 3093.0092474430703, 3105.0329610199256, 3117.097604364768, 3129.203271593525, 3141.350056680926, 3153.5380534570577, 3165.767355603878, 3178.038056651711, 3190.3502499757296, 3202.7040287924065, 3215.099486155951, 3227.5367149547287, 3240.015807907639, 3252.5368575605075, 3265.0999562824204, 3277.7051962620676, 3290.3526695040405, 3303.0424678251256, 3315.774682850584, 3328.5494060103783, 3341.366728535411, 3354.226741453729, 3367.129535586707, 3380.0752015452144, 3393.0638297257565, 3406.095510306597, 3419.1703332438647, 3432.288388267634, 3445.4497648779857, 3458.654552341048, 3471.902839685025, 3485.1947156961846, 3498.5302689148507, 3511.9095876313586, 3525.3327598819997, 3538.799873444934, 3552.3110158361, 3565.8662743050877, 3579.465735831007, 3593.109487118323, 3606.7976145926787, 3620.530204396694, 3634.307342385758, 3648.129114123782, 3661.995604878944, 3675.9068996194164, 3689.8630830090697, 3703.864239403159, 3717.9104528439907, 3732.0018070565648, 3746.1383854442133, 3760.320271084206, 3774.5475467233414, 3788.820294773521, 3803.1385973073034, 3817.5025360534446, 3831.912192392411, 3846.3676473518794, 3860.8689816022265, 3875.4162754519866, 3890.0096088432997, 3904.6490613473406, 3919.334712159734, 3934.066640095943, 3948.844923586651, 3963.669640673118, 3978.540869002527, 3993.4586858233088, 4008.4231679804507, 4023.4343919107905, 4038.492433638294, 4053.5973687693163, 4068.74927248784, 4083.9482195507103, 4099.194284282851, 4114.487540572454, 4129.828061866161, 4145.215921164235, 4160.651191015712, 4176.133943513537, 4191.66425028968, 4207.242182510252, 4222.86781087059, 4238.541205590348, 4254.262436408548, 4270.031572578636, 4285.848682863525, 4301.7138355306115, 4317.627098346794, 4333.588538573463, 4349.598222961491, 4365.656217746205, 4381.762588642343, 4397.917400839007, 4414.120718994599, 4430.372607231738, 4446.673129132182, 4463.022347731723, 4479.420325515087, 4495.8671244108, 4512.362805786067, 4528.90743044163, 4545.5010586066155, 4562.143749933373, 4578.8355634923055, 4595.576557766689, 4612.366790647484, 4629.206319428139, 4646.095200799382, 4663.0334908440045, 4680.0212450316485, 4697.05851821356, 4714.1453646173695, 4731.281837841831, 4748.467990851578, 4765.703875971867, 4782.98954488331, 4800.325048616596, 4817.710437547232, 4835.145761390241, 4852.631069194892, 4870.166409339395, 4887.751829525607, 4905.387376773738, 4923.073097417043, 4940.809037096505, 4958.595240755534, 4976.431752634648, 4994.318616266154, 5012.255874468831, 5030.24356934261, 5048.281742263239, 5066.370433876973, 5084.509684095241, 5102.699532089321, 5120.940016285012, 5139.231174357303, 5157.5730432250575, 5175.965659045682, 5194.409057209798, 5212.903272335924, 5231.4483382651515, 5250.044288055832, 5268.691153978248, 5287.388967509317, 5306.137759327262, 5324.937559306322, 5343.788396511441, 5362.69029919297, 5381.643294781376, 5400.647409881957, 5419.702670269551, 5438.809100883272, 5457.96672582123, 5477.175568335271, 5496.435650825725, 5515.746994836157, 5535.10962104812, 5554.523549275935, 5573.988798461455, 5593.505386668869, 5613.073331079479, 5632.692647986526, 5652.363352789987, 5672.085459991419, 5691.858983188791, 5711.683935071343, 5731.560327414437, 5751.488171074443, 5771.467475983625, 5791.498251145052, 5811.5805046275, 5831.714243560397, 5851.899474128764, 5872.13620156818, 5892.424430159756, 5912.764163225139, 5933.155403121508, 5953.598151236612, 5974.092407983816, 5994.638172797169, 6015.235444126474, 6035.884219432402, 6056.584495181606, 6077.336266841875, 6098.139528877278, 6118.994274743365, 6139.900496882353, 6160.858186718374, 6181.8673346527075, 6202.9279300590615, 6224.03996127886, 6245.203415616574, 6266.41827933505, 6287.684537650898, 6309.002174729866, 6330.371173682274, 6351.791516558446, 6373.263184344211, 6394.786156956366, 6416.360413238229, 6437.98593095519, 6459.662686790302, 6481.390656339882, 6503.169814109171, 6525.000133507994, 6546.881586846483, 6568.814145330798, 6590.797779058915, 6612.832457016402, 6634.9181470722815, 6657.054815974872, 6679.242429347723, 6701.48095168551, 6723.77034635004, 6746.110575566239, 6768.501600418209, 6790.94338084529, 6813.4358756381935, 6835.979042435139, 6858.572837718065, 6881.217216808836, 6903.912133865537, 6926.657541878758, 6949.453392667962, 6972.299636877861, 6995.196223974856, 7018.1431022435, 7041.140218783018, 7064.187519503859, 7087.284949124308, 7110.432451167108, 7133.629967956165, 7156.877440613272, 7180.174809054892, 7203.522011988975, 7226.918986911826, 7250.365670105029, 7273.8619966324, 7297.407900337006, 7321.003313838216, 7344.648168528809, 7368.3423945721415, 7392.085920899335, 7415.878675206553, 7439.720583952285, 7463.611572354722, 7487.551564389158, 7511.540482785459, 7535.578249025565, 7559.664783341067, 7583.800004710822, 7607.983830858638, 7632.216178250983, 7656.496962094797, 7680.826096335302, 7705.203493653926, 7729.6290654662325, 7754.1027219199395, 7778.624371892987, 7803.193922991658, 7827.811281548759, 7852.476352621867, 7877.18903999162, 7901.949246160088, 7926.756872349183, 7951.6118184991465, 7976.513983267081, 8001.463264025567, 8026.459556861309, 8051.502756573879, 8076.592756674495, 8101.729449384876, 8126.912725636156, 8152.14247506787, 8177.418586026986, 8202.740945567024, 8228.109439447222, 8253.523952131785, 8278.984366789178, 8304.4905652915, 8330.042428213927, 8355.639834834219, 8381.282663132277, 8406.970789789802]

# ╔═╡ 5c894928-69fc-4809-be74-353d5c5d694a
P_cyclo=[1958.2739915997108, 1966.2343616941898, 1974.2305363042606, 1982.2644439836583, 1990.3374314308878, 1998.4505921533282, 2006.6048680753236, 2014.8010978109576, 2023.0400440593457, 2031.3224108815598, 2039.6488553996192, 2048.0199961377425, 2056.43641920774, 2064.8986830399294, 2073.407322093398, 2081.9628498267334, 2090.565761118421, 2099.216534268412, 2107.9156326746725, 2116.663506253329, 2125.4605926535123, 2134.307318305698, 2143.204099333426, 2152.151342351803, 2161.1494451712665, 2170.1987974214157, 2179.299781106917, 2188.452771105207, 2197.6581356141132, 2206.916236556012, 2216.227429944148, 2225.592066215806, 2235.010490536292, 2244.4830430771617, 2254.010059271543, 2263.591870049101, 2273.2288020527617, 2282.921177839112, 2292.6693160640784, 2302.473531655329, 2312.334135972675, 2322.2514369575506, 2332.22573927258, 2342.257344432088, 2352.3465509243456, 2362.493654326224, 2372.698947410905, 2382.962720249169, 2393.2852603047986, 2403.666852524537, 2414.1077794229823, 2424.6083211628484, 2435.1687556308543, 2445.789358509621, 2456.470403345801, 2467.2121616147147, 2478.0149027817315, 2488.8788943605987, 2499.8044019689214, 2510.7916893809634, 2521.8410185779467, 2532.9526497959973, 2544.1268415718714, 2555.3638507866012, 2566.663932707176, 2578.027341026376, 2589.45432790085, 2600.9451439875475, 2612.5000384785903, 2624.119259134654, 2635.803052316963, 2647.5516630179427, 2659.3653348906196, 2671.2443102768193, 2683.1888302342286, 2695.1991345623724, 2707.2754618275485, 2719.418049386813, 2731.6271334109815, 2743.90294890678, 2756.2457297381106, 2768.655708646525, 2781.1331172709106, 2793.6781861664194, 2806.291144822707, 2818.972221681468, 2831.721644153336, 2844.5396386341304, 2857.426430520529, 2870.3822442251453, 2883.4073031910607, 2896.5018299058115, 2909.666045914875, 2922.900171834664, 2936.20442736503, 2949.579031301332, 2963.024201546048, 2976.5401551199766, 2990.1271081730138, 3003.785275994548, 3017.5148730234755, 3031.316112857836, 3045.189208264104, 3059.1343711861405, 3073.1518127537997, 3087.241743291227, 3101.4043723248424, 3115.6399085910216, 3129.948560043495, 3144.3305338604514, 3158.786036451389, 3173.315273463678, 3187.918449788882, 3202.595769568836, 3217.347436201467, 3232.1736523463906, 3247.074619930276, 3262.050540151992, 3277.10161348755, 3292.228039694805, 3307.4300178179938, 3322.7077461920517, 3338.061422446738, 3353.4912435105884, 3368.997405614669, 3384.5801042961643, 3400.2395344017946, 3415.9758900910433, 3431.7893648392587, 3447.680151440555, 3463.6484420105926, 3479.694427989174, 3495.818300142717, 3512.020248566582, 3528.300462687231, 3544.6591312642804, 3561.0964423924033, 3577.6125835031003, 3594.207741366348, 3610.8821020921146, 3627.635851131755, 3644.4691732792894, 3661.3822526725608, 3678.3752727942733, 3695.4484164729274, 3712.6018658836397, 3729.835802548848, 3747.150407338925, 3764.545860472678, 3782.0223415177534, 3799.58002939093, 3817.2191023583355, 3834.9397380355445, 3852.742113387606, 3870.626404728958, 3888.592787723265, 3906.641437383161, 3924.77252806992, 3942.9862334930185, 3961.2827267096304, 3979.662180124039, 3998.1247654869658, 4016.6706538948224, 4035.300015788883, 4054.0130209543768, 4072.809838519522, 4091.690636954469, 4110.6555840701785, 4129.70484701723, 4148.838592284563, 4168.05698569814, 4187.360192419559, 4206.74837694458, 4226.221703101605, 4245.780334050086, 4265.424432278869, 4285.154159604479, 4304.969677169346, 4324.871145439972, 4344.85872420503, 4364.932572573423, 4385.09284897227, 4405.339711144848, 4425.673316148466, 4446.093820352308, 4466.601379435195, 4487.196148383318, 4507.878281487906, 4528.64793234285, 4549.505253842283, 4570.450398178095, 4591.483516837412, 4612.604760600028, 4633.814279535793, 4655.11222300194, 4676.49873964039, 4697.973977374992, 4719.538083408732, 4741.191204220905, 4762.933485564223, 4784.765072461901, 4806.686109204701, 4828.696739347928, 4850.797105708396, 4872.9873503613435, 4895.267614637324, 4917.638039119053, 4940.09876363822, 4962.649927272261, 4985.291668341107, 5008.024124403878, 5030.847432255569, 5053.761727923675, 5076.767146664811, 5099.863822961273, 5123.05189051759, 5146.33148225703, 5169.702730318087, 5193.1657660509245, 5216.7207200138055, 5240.367721969484, 5264.106900881568, 5287.9383849108635, 5311.862301411681, 5335.878776928121, 5359.987937190342, 5384.18990711078, 5408.484810780376, 5432.872771464746, 5457.353911600352, 5481.928352790639, 5506.596215802157, 5531.35762056064, 5556.212686147104, 5581.161530793879, 5606.204271880655, 5631.341025930484, 5656.57190860578, 5681.897034704296, 5707.316518155083, 5732.830472014414, 5758.439008461727, 5784.1422387955145, 5809.940273429225, 5835.833221887129, 5861.821192800187, 5887.904293901883, 5914.082632024064, 5940.356313092757, 5966.725442123976, 5993.190123219507, 6019.750459562692, 6046.406553414203, 6073.1585061077985, 6100.006418046069, 6126.9503886961775, 6153.990516585591, 6181.126899297804, 6208.359633468039, 6235.688814778973, 6263.11453795641, 6290.636896764997, 6318.255984003893, 6345.971891502459, 6373.784710115924, 6401.694529721068, 6429.7014392118745, 6457.805526495207, 6486.006878486464, 6514.305581105231, 6542.701719270948, 6571.19537689856, 6599.786636894168, 6628.4755811506875, 6657.2622905435, 6686.146844926115, 6715.129323125813, 6744.209802939324, 6773.388361128464, 6802.665073415819, 6832.040014480403, 6861.51325795334, 6891.084876413521, 6920.754941383301, 6950.52352332418, 6980.390691632501, 7010.356514635142, 7040.421059585228, 7070.584392657845, 7100.846578945763, 7131.2076824551705, 7161.6677661014155, 7192.226891704752, 7222.885119986106, 7253.64251056285, 7284.49912194459, 7315.455011528956, 7346.510235597413, 7377.664849311091, 7408.918906706616, 7440.272460691963, 7471.7255630423215, 7503.278264395973, 7534.930614250202, 7566.682660957197, 7598.53445171999, 7630.4860325883965, 7662.537448454999, 7694.688743051114, 7726.939958942816, 7759.291137526948, 7791.74231902718, 7824.293542490059, 7856.944845781131, 7889.69626558101, 7922.5478373815395, 7955.499595481939, 7988.551572984996, 8021.703801793252, 8054.9563126052535, 8088.309134911788, 8121.762296992183, 8155.315825910601, 8188.969747512391, 8222.724086420427, 8256.578866031528, 8290.534108512851, 8324.589834798375, 8358.746064585339, 8393.002816330787, 8427.360107248094, 8461.817953303547, 8496.376369212936, 8531.03536843821, 8565.794963184133, 8600.655164395013, 8635.615981751405, 8670.677423666924, 8705.839497285031, 8741.102208475892, 8776.46556183325, 8811.929560671364, 8847.494207021944, 8883.15950163117, 8918.925443956703, 8954.792032164796, 8990.75926312737, 9026.82713241919, 9062.99563431506, 9099.264761787066, 9135.634506501841, 9172.1048588179, 9208.675807783002, 9245.347341131566, 9282.119445282115, 9318.992105334784, 9355.965305068858, 9393.039026940372, 9430.213252079733, 9467.487960289425, 9504.863130041715, 9542.338738476446, 9579.914761398872, 9617.591173277528, 9655.36794724214, 9693.245055081636, 9731.222467242134, 9769.300152825062, 9807.478079585244, 9845.756213929122, 9884.134520912958, 9922.612964241145, 9961.191506264537, 9999.870107978842, 10038.648729023082, 10077.527327678088, 10116.505860865065, 10155.584284144215, 10194.762551713391, 10234.040616406848, 10273.418429694018, 10312.895941678365, 10352.47310109627, 10392.14985531602, 10431.926150336807, 10471.801930787824, 10511.777139927397, 10551.851719642196, 10592.025610446493, 10632.298751481492, 10672.671080514707, 10713.142533939419, 10753.713046774184, 10794.38255266242, 10835.150983872027, 10876.0182712951, 10916.984344447696, 10958.049131469676, 10999.212559124577, 11040.474552799604]

# ╔═╡ 9c160f36-189c-4cf1-881e-2f812a09570e
# Create a linear interpolation function
interp_linear = LinearInterpolation(1:length(P_cyclo), P_cyclo, extrapolation_bc=Flat())

# ╔═╡ 0fb403b1-369c-43e3-bfec-7acfd590d16a
begin
	# Define the new points to sample
	new_indices = range(1, stop=length(P_cyclo), length=28)
	
	# Apply the interpolation to create the new vector
	new_vector = [interp_linear(idx) for idx in new_indices]
	
	# Verify the length of the new vector
	println("The length of the new vector is: ", length(new_vector))
end

# ╔═╡ f521ced9-f5ee-4c26-b3ad-e2b873a10e2e
new_vector

# ╔═╡ 96957ce7-363b-49ff-94b6-47027a4850e8
# ╠═╡ disabled = true
#=╠═╡
P_wt=[0.9998217423065016, 0.9991959295212496, 0.9983209062816835, 0.9972704351474486, 0.9960801195846702, 0.9947728474198132, 0.993365173873507, 0.9918699130875283, 0.9902974305737847, 0.9886563734901409, 0.9869541202081508, 0.9851970751290924, 0.9833908716954595, 0.9815405177554702, 0.9796505030434459, 0.9777248808151956, 0.9757673312905979, 0.9737812119431443, 0.9717695980584832, 0.9697353159466638, 0.9676809705087727, 0.9656089683952164, 0.9635215376724913, 0.9614207446881813, 0.9593085086613117, 0.9571866144059049, 0.9550567235068789, 0.9529203842017142, 0.9507790401696496, 0.9486340383923421, 0.946486636218827, 0.9443380077441245, 0.9421892495923726, 0.9400413861793806, 0.9378953745186129, 0.9357521086235371, 0.9336124235524113, 0.9314770991339323, 0.9293468634074888, 0.9272223958070251, 0.9251043301132637, 0.9229932571966075, 0.9208897275696961, 0.9187942537667547, 0.9167073125643999, 0.9146293470576511, 0.9125607686023811, 0.9105019586355065, 0.9084532703818701, 0.9064150304564416, 0.9043875403700673, 0.9023710779448811, 0.9003658986467676, 0.8983722368397489, 0.8963903069680702, 0.8944203046708528, 0.8924624078334324, 0.8905167775797768, 0.8885835592094732, 0.8866628830830001, 0.884754865458315, 0.8828596092816915, 0.8809772049357151, 0.8791077309468612, 0.8772512546550957, 0.8754078328476137, 0.8735775123588861, 0.8717603306389405, 0.8699563162914492, 0.8681654895837397, 0.8663878629297314, 0.8646234413478889, 0.862872222895022, 0.8611341990776443, 0.8594093552418443, 0.8576976709428328, 0.8559991202957878, 0.8543136723077198, 0.8526412911930591, 0.8509819366722433, 0.8493355642553316, 0.8477021255107834, 0.8460815683202195, 0.8444738371204463, 0.8428788731325381, 0.8412966145794514, 0.8397269968919718, 0.8381699529045341, 0.8366254130404446, 0.835093305487746, 0.8335735563657936, 0.8320660898833259, 0.8305708284882437, 0.8290876930093846, 0.8276166027912059, 0.826157475821077, 0.8247102288501539, 0.8232747775075359, 0.8218510364087116, 0.8204389192580801, 0.8190383389459132, 0.8176492076402884, 0.8162714368740402, 0.814904937626838, 0.8135496204030458, 0.8122053953051491, 0.8108721721032054, 0.8095498603005076, 0.8082383691954347, 0.8069376079401195, 0.8056474855953697, 0.8043679111829122, 0.8030987937344639, 0.8018400423377932, 0.800591566180379, 0.7993532745903058, 0.79812507707479, 0.7969068833565266, 0.7956986034073652, 0.7945001474805737, 0.7933114261405503, 0.7921323502908395, 0.7909628312004948, 0.7898027805284445, 0.7886521103464689, 0.7875107331606009, 0.786378561930766, 0.7852555100896828, 0.7841414915595983, 0.7830364207685714, 0.7819402126648723, 0.7808527827308107, 0.779774046995281, 0.7787039220449274, 0.7776423250350448, 0.7765891736990289, 0.7755443863570808, 0.7745078819242184, 0.7734795799173398, 0.7724594004616047, 0.7714472642961991, 0.770443092779297, 0.7694468078924277, 0.7684583322443409, 0.7674775890742014, 0.7665045022542112, 0.7655389962919409, 0.7645809963319115, 0.7636304281569598, 0.7626872181889094, 0.7617512934892221, 0.7608225817588208, 0.759901011337992, 0.7589865112055435, 0.7580790109779526, 0.7571784409080523, 0.7562847318836033, 0.7553978154252684, 0.754517623684714, 0.7536440894422779, 0.7527771461044445, 0.7519167277011531, 0.7510627688828354, 0.7502152049173328, 0.7493739716867571, 0.7485390056839085, 0.7477102440088352, 0.7468876243650934, 0.7460710850559567, 0.7452605649804586, 0.7444560036293872, 0.7436573410810786, 0.742864517997287, 0.7420774756188061, 0.7412961557611172, 0.7405205008098691, 0.7397504537164561, 0.7389859579933896, 0.7382269577096371, 0.7374733974860579, 0.7367252224905673, 0.7359823784335147, 0.7352448115627738, 0.7345124686591127, 0.7337852970311884, 0.7330632445108701, 0.732346259448229, 0.731634290706851, 0.7309272876588445, 0.7302252001799874, 0.7295279786448554, 0.7288355739219933, 0.7281479373690414, 0.7274650208277987, 0.7267867766194847, 0.7261131575397983, 0.7254441168542028, 0.724779608293085, 0.7241195860468714, 0.7234640047613985, 0.7228128195331224, 0.7221659859043715, 0.7215234598586803, 0.7208851978160714, 0.7202511566284614, 0.7196212935750504, 0.7189955663576674, 0.7183739330963158, 0.7177563523245352, 0.7171427829850153, 0.7165331844250583, 0.7159275163921794, 0.7153257390297775, 0.7147278128726423, 0.7141336988427343, 0.7135433582449274, 0.7129567527626675, 0.7123738444538243, 0.7117945957464603, 0.7112189694348132, 0.7106469286750311, 0.7100784369812787, 0.7095134582215732, 0.708951956613902, 0.7083938967222558, 0.7078392434526584, 0.7072879620494077, 0.7067400180911546, 0.7061953774871587, 0.7056540064735495, 0.7051158716096099, 0.7045809397739847, 0.704049178161371, 0.7035205542784793, 0.702995035940868, 0.7024725912691946, 0.7019531886857963, 0.7014367969113544, 0.7009233849613444, 0.7004129221426889, 0.6999053780505611, 0.6994007225649546, 0.6988989258475165, 0.6983999583382954, 0.6979037907525958, 0.697410394077777, 0.696919739570216, 0.6964317987522548, 0.6959465434090809, 0.695463945585818, 0.6949839775844688, 0.6945066119611669, 0.6940318215230918, 0.6935595793257225, 0.6930898586699731, 0.6926226330994774, 0.6921578763977538, 0.6916955625854788, 0.6912356659179626, 0.6907781608822027, 0.6903230221946046, 0.6898702247981339, 0.6894197438598663, 0.6889715547684305, 0.6885256331316356, 0.6880819547737506, 0.6876404957333508, 0.6872012322608064, 0.6867641408157554, 0.6863291980651121, 0.6858963808804049, 0.685465666335715, 0.6850370317053218, 0.6846104544615333, 0.6841859122724502, 0.6837633829998153, 0.6833428446968857, 0.6829242756062563, 0.6825076541578654, 0.682092958966899, 0.6816801688317178, 0.6812692627319051, 0.6808602198262245, 0.6804530194507529, 0.6800476411168694, 0.6796440645094005, 0.6792422694846649, 0.6788422360687469, 0.678443944455524, 0.6780473750049814, 0.6776525082413184, 0.6772593248512675, 0.6768678056822581, 0.6764779317408884, 0.6760896841910211, 0.6757030443521954, 0.6753179936980442, 0.6749345138545523, 0.6745525865985418, 0.6741721938560291, 0.6737933177006714, 0.6734159403522253, 0.6730400441750749, 0.672665611676661, 0.6722926255059826, 0.6719210684522007, 0.6715509234431905, 0.6711821735440353, 0.6708148019557038, 0.6704487920136453, 0.6700841271863741, 0.6697207910741311, 0.6693587674077062, 0.6689980400468026, 0.6686385929790144, 0.6682804103184959, 0.6679234763046061, 0.6675677753007051, 0.6672132917929807, 0.6668600103891316, 0.6665079158172817, 0.6661569929247095, 0.6658072266767643, 0.6654586021555794, 0.6651111045591532, 0.6647647191999612, 0.664419431504205, 0.6640752270102597, 0.6637320913680816, 0.6633900103377955, 0.6630489697888499, 0.6627089556988527, 0.6623699541526518, 0.6620319513413014, 0.6616949335611072, 0.6613588872124679, 0.6610237987992282, 0.6606896549274712, 0.6603564423046585, 0.6600241477387574, 0.6596927581372503, 0.6593622605063091, 0.659032641949843, 0.6587038896686508, 0.6583759909596199, 0.6580489332147405, 0.6577227039203812, 0.6573972906564319, 0.6570726810954902, 0.6567488630020285, 0.6564258242315825, 0.6561035527301017, 0.6557820365329943, 0.6554612637645114, 0.6551412226369019, 0.6548219014497226, 0.6545032885891334, 0.6541853725270594, 0.6538681418206976, 0.6535515851114947, 0.6532356911248026, 0.6529204486689947, 0.6526058466348584, 0.6522918739948498, 0.6519785198025791, 0.6516657731920723, 0.6513536233772184, 0.6510420596509665, 0.6507310713849831, 0.6504206480287844, 0.6501107791093075, 0.6498014542302735, 0.6494926630715177, 0.6491843953886023, 0.6488766410120547, 0.64856938984697, 0.6482626318723304, 0.6479563571405506, 0.6476505557769349, 0.647345217979133, 0.6470403340166097, 0.6467358942301156, 0.6464318890313233, 0.6461283089021165, 0.6458251443942556, 0.6455223861288734, 0.6452200247959303, 0.6449180511538526, 0.6446164560289562, 0.6443152303150929, 0.6440143649731304, 0.6437138510305233, 0.6434136795810278, 0.6431138417839513, 0.642814328864026, 0.6425151321109054, 0.6422162428787204, 0.6419176525856451, 0.6416193527136219]
  ╠═╡ =#

# ╔═╡ 7cbf0889-c676-45d5-b1e0-af04d65e7093
T_ciclo=[11.988812100807726, 11.964721557059308, 11.935955899239815, 11.904080994211412, 11.869824410664162, 11.833643579326035, 11.795863654898005, 11.756732595830618, 11.716448328982077, 11.675173968279855, 11.633047119533352, 11.590185947416236, 11.546693332624102, 11.5026598355473, 11.458165878789073, 11.41328339869204, 11.368077124168915, 11.322605586913902, 11.27692193324588, 11.231074586600279, 11.185107795440915, 11.139062091915147, 11.092974679864762, 11.046879766336344, 11.00080884725443, 10.954790955534005, 10.908852878188094, 10.863019347425723, 10.817313209993642, 10.771755577938674, 10.726365963554855, 10.681162400727038, 10.636161554426195, 10.591378819992466, 10.54682841336411, 10.502523453434724, 10.458476037361848, 10.414697309687757, 10.371197525896783, 10.32798611097864, 10.285071713557068, 10.242462255959394, 10.200164980648664, 10.158186493328314, 10.116532803054998, 10.075209359562967, 10.034221088113116, 9.993572421986624, 9.95326733287632, 9.913309359336589, 9.87370163338433, 9.834446905483928, 9.795547567933115, 9.757005676852081, 9.718822972832456, 9.681000900331023, 9.643540625929916, 9.606443055504146, 9.569708850399133, 9.533338442653369, 9.497332049350746, 9.461689686153218, 9.426411180054469, 9.391496181414636, 9.35694417531253, 9.32275449226473, 9.288926318342302, 9.25545870471629, 9.222350576689433, 9.18960074220479, 9.157207899907059, 9.125170646736905, 9.093487485123951, 9.06215682977197, 9.031177014077898, 9.00054629620338, 8.97026286478296, 8.940324844372258, 8.910730300538567, 8.881477244716534, 8.852563638768144, 8.82398739930326, 8.79574640176975, 8.767838484294247, 8.740261451334096, 8.713013077107675, 8.686091108854407, 8.659493269886042, 8.633217262488566, 8.60726077064998, 8.581621462640845, 8.55629699343889, 8.531285007019077, 8.506583138520533, 8.48218901627171, 8.458100263713973, 8.434314501197246, 8.410829347688034, 8.387642422358116, 8.364751346084399, 8.342153742866643, 8.319847241144654, 8.297829475039023, 8.276098085523376, 8.254650721508519, 8.233485040866853, 8.212598711388514, 8.191989411669214, 8.171654831951361, 8.151592674890123, 8.131800656288172, 8.112276505761535, 8.093017967361318, 8.074022800160634, 8.055288778784048, 8.036813693905232, 8.018595352703294, 8.000631579273913, 7.982920215030218, 7.965459119036831, 7.9482461683391925, 7.931279258254619, 7.914556302628581, 7.8980752340775755, 7.881834004195384, 7.865830583740452, 7.850062962807664, 7.834529150957831, 7.8192271773576385, 7.804155090869559, 7.789310960151134, 7.774692873716452, 7.760298939987772, 7.746127287347386, 7.732176064149217, 7.718443438734537, 7.704927599433758, 7.691626754548077, 7.678539132329743, 7.665662980946017, 7.652996568432599, 7.640538182642494, 7.628286131184037, 7.616238741347633, 7.604394360029258, 7.592751353647981, 7.581308108048401, 7.57006302840796, 7.559014539129383, 7.548161083736057, 7.537501124752001, 7.527033143589681, 7.516755640419918, 7.506667134051904, 7.4967661617980506, 7.48705127934272, 7.47752106059968, 7.468174097580943, 7.459009000247819, 7.450024396368062, 7.441218931368133, 7.432591268185959, 7.42414008711916, 7.415864085675037, 7.407761978413177, 7.399832496794788, 7.39207438902621, 7.3844864199019655, 7.3770673706472305, 7.369816038762335, 7.362731237862251, 7.35581179752104, 7.349056563109787, 7.342464395641195, 7.33603417160892, 7.329764782831297, 7.323655136289629, 7.317704153972867, 7.311910772720393, 7.306273944061312, 7.300792634062517, 7.295465823167231, 7.29029250604551, 7.285271691433427, 7.280402401984128, 7.275683674110061, 7.271114557835457, 7.266694116639988, 7.262421427309859, 7.258295579790976, 7.2543156770372335, 7.250480834862537, 7.246790181796173, 7.243242858936916, 7.239838019807788, 7.236574830215089, 7.233452468103291, 7.230470123414924, 7.2276269979548635, 7.2249223052471, 7.22235527039857, 7.219925129966068, 7.21763113181656, 7.215472534999843, 7.213448609611148, 7.211558636663472, 7.209801907955709, 7.208177725946667, 7.206685403625533, 7.205324264389364, 7.204093641913939, 7.202992880037179, 7.20202133262874, 7.201178363479171, 7.200463346172468, 7.199875663972986, 7.1994147097050245, 7.199079885642742, 7.198870603390153, 7.198786283771772, 7.198826356720148, 7.198990261166092, 7.199277444927955, 7.199687364606724, 7.20021948547424, 7.200873281376163, 7.201648234617705, 7.202543835870794, 7.203559584063135, 7.204694986285917, 7.205949557687236, 7.207322821381372, 7.208814308343302, 7.210423557322107, 7.212150114737578, 7.2139935345950565, 7.215953378386114, 7.218029215000887, 7.220220620636101, 7.222527178710995, 7.224948479770916, 7.227484121408677, 7.230133708172815, 7.232896851487648, 7.235773169564562, 7.23876228732591, 7.241863836316405, 7.245077454627924, 7.248402786815281, 7.251839483823658, 7.255387202905885, 7.259045607547612, 7.262814367390727, 7.266693158161799, 7.270681661594107, 7.274779565358275, 7.278986562986516, 7.283302353808095, 7.287726642870071, 7.292259140879039, 7.296899564120648, 7.30164763440382, 7.3065030789854095, 7.311465630509784, 7.316535026940792, 7.321711011499287, 7.326993332598789, 7.332381743784492, 7.3378760036707105, 7.343475875878952, 7.349181128979094, 7.35499153643132, 7.360906876523128, 7.3669269323170425, 7.37305149158848, 7.379280346773895, 7.385613294909915, 7.3920501375850565, 7.398590680878419, 7.405234735311841, 7.411982115790779, 7.418832641561446, 7.425786136149263, 7.4328424273148155, 7.440001346998656, 7.447262731277285, 7.454626420308363, 7.462092258287338, 7.469660093395143, 7.4773297777550995, 7.48510116738263, 7.492974122143501, 7.500948505704996, 7.509024185491491, 7.51720103264114, 7.5254789219631855, 7.53385773189286, 7.542337344448612, 7.5509176451912285, 7.559598523183316, 7.568379870944813, 7.577261584416906, 7.586243562915964, 7.595325709101682, 7.604507928931061, 7.613790131625171, 7.623172229625536, 7.6326541385640505, 7.642235777216794, 7.651917067475651, 7.661697934306108, 7.671578305717195, 7.6815581127155905, 7.6916372892871365, 7.70181577234626, 7.712093501711752, 7.722470420067322, 7.73294647293537, 7.743521608634624, 7.7541957782577065, 7.76496893562972, 7.775841037285189, 7.786812042427896, 7.797881912910144, 7.8090506131908795, 7.820318110316907, 7.831684373880528, 7.843149376004485, 7.85471309129963, 7.866375496843629, 7.878136572149496, 7.889996299141233, 7.901954662119007, 7.914011647740021, 7.926167244982019, 7.938421445128611, 7.950774241727921, 7.963225630579825, 7.975775609700518, 7.988424179303204, 8.001171341766971, 8.014017101618135, 8.026961465498067, 8.040004442147161, 8.053146042369532, 8.066386279022499, 8.079725166980335, 8.093162723119525, 8.106698966288434, 8.120333917291823, 8.134067598862341, 8.147900035640706, 8.161831254150922, 8.175861282782973, 8.189990151765302, 8.204217893148604, 8.218544540778135, 8.232970130281595, 8.247494699037315, 8.262118286164261, 8.276840932493789, 8.291662680552188, 8.306583574539324, 8.321603660314768, 8.336722985367123, 8.351941598805961, 8.367259551332065, 8.382676895230121, 8.39819368433509, 8.413809974029746, 8.429525821211396, 8.445341284283932, 8.461256423134241, 8.477271299115838, 8.493385975029632, 8.509600515110263, 8.52591498500051, 8.542329451745323, 8.55884398376259, 8.575458650834936, 8.592173524086636, 8.608988675974048, 8.625904180258317, 8.642920112001105, 8.660036547537423, 8.677253564467396, 8.694571241634032, 8.71198965911206, 8.729508898188202, 8.74712904134956, 8.764850172263193, 8.782672375764616, 8.800595737839455, 8.818620345611139, 8.83674628732362, 8.85497365232717, 8.873302531060752, 8.891733015044476, 8.910265196854725]

# ╔═╡ 08890bb4-a1cc-442a-a9c4-e454eb9597e7
begin
	aaa=round.([11.9923,11.641,11.1209,10.5402,9.95451,9.39451,8.87607,8.40606,7.98613,7.61504,7.28998,7.0076,6.76441,6.55701,6.38225,6.2373,6.11968,6.0272,5.95792,5.9102,5.88263,5.87398,5.88319,5.90936,5.95174,6.00964,6.08249,6.16981])
	aaa
end

# ╔═╡ a575139b-f0e0-4b05-a5d1-5cd88a44ea1d
# ╠═╡ disabled = true
#=╠═╡
parameters_T9 = error_exponentialD2(x,progenitor_counts_exp_mean[:]+differentiated_counts_exp_mean[:],[1.0, 1.0])
  ╠═╡ =#

# ╔═╡ 00000000-0000-0000-0000-000000000001
PLUTO_PROJECT_TOML_CONTENTS = """
[deps]
CSV = "336ed68f-0bac-5ca0-87d4-7b16caf5d00b"
DataFrames = "a93c6f00-e57d-5684-b7b6-d8193f3e46c0"
Distributions = "31c24e10-a181-5473-b8eb-7969acd0382f"
Interpolations = "a98d9a8b-a2ab-59e6-89dd-64a1c18fca59"
LsqFit = "2fda8390-95c7-5789-9bda-21331edee243"
Plots = "91a5bcdd-55d7-5caf-9e0b-520d859cae80"
PlutoUI = "7f904dfe-b85e-4ff6-b463-dae2292396a8"
Random = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"
Statistics = "10745b16-79ce-11e8-11f9-7d13ad32a3b2"
Symbolics = "0c5d862f-8b57-4792-8d23-62f2024744c7"

[compat]
CSV = "~0.10.15"
DataFrames = "~1.7.1"
Distributions = "~0.25.120"
Interpolations = "~0.16.2"
LsqFit = "~0.15.1"
Plots = "~1.40.13"
PlutoUI = "~0.7.61"
Symbolics = "~6.54.0"
"""

# ╔═╡ 00000000-0000-0000-0000-000000000002
PLUTO_MANIFEST_TOML_CONTENTS = """
# This file is machine-generated - editing it directly is not advised

julia_version = "1.11.6"
manifest_format = "2.0"
project_hash = "e85913948c82395bdd686a39dd6a7d16cd4daf79"

[[deps.ADTypes]]
git-tree-sha1 = "60665b326b75db6517939d0e1875850bc4a54368"
uuid = "47edcb42-4c32-4615-8424-f2b9edc5f35b"
version = "1.17.0"

    [deps.ADTypes.extensions]
    ADTypesChainRulesCoreExt = "ChainRulesCore"
    ADTypesConstructionBaseExt = "ConstructionBase"
    ADTypesEnzymeCoreExt = "EnzymeCore"

    [deps.ADTypes.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    ConstructionBase = "187b0558-2788-49d3-abe0-74a17ed4e7c9"
    EnzymeCore = "f151be2c-9106-41f4-ab19-57ee4f262869"

[[deps.AbstractPlutoDingetjes]]
deps = ["Pkg"]
git-tree-sha1 = "6e1d2a35f2f90a4bc7c2ed98079b2ba09c35b83a"
uuid = "6e696c72-6542-2067-7265-42206c756150"
version = "1.3.2"

[[deps.AbstractTrees]]
git-tree-sha1 = "2d9c9a55f9c93e8887ad391fbae72f8ef55e1177"
uuid = "1520ce14-60c1-5f80-bbc7-55ef81b5835c"
version = "0.4.5"

[[deps.Accessors]]
deps = ["CompositionsBase", "ConstructionBase", "Dates", "InverseFunctions", "MacroTools"]
git-tree-sha1 = "3b86719127f50670efe356bc11073d84b4ed7a5d"
uuid = "7d9f7c33-5ae7-4f3b-8dc6-eff91059b697"
version = "0.1.42"

    [deps.Accessors.extensions]
    AxisKeysExt = "AxisKeys"
    IntervalSetsExt = "IntervalSets"
    LinearAlgebraExt = "LinearAlgebra"
    StaticArraysExt = "StaticArrays"
    StructArraysExt = "StructArrays"
    TestExt = "Test"
    UnitfulExt = "Unitful"

    [deps.Accessors.weakdeps]
    AxisKeys = "94b1ba4f-4ee9-5380-92f1-94cde586c3c5"
    IntervalSets = "8197267c-284f-5f27-9208-e0e47529a953"
    LinearAlgebra = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
    StaticArrays = "90137ffa-7385-5640-81b9-e52037218182"
    StructArrays = "09ab397b-f2b6-538f-b94a-2f83cf4a842a"
    Test = "8dfed614-e22c-5e08-85e1-65c5234f0b40"
    Unitful = "1986cc42-f94f-5a68-af5c-568840ba703d"

[[deps.Adapt]]
deps = ["LinearAlgebra", "Requires"]
git-tree-sha1 = "f7817e2e585aa6d924fd714df1e2a84be7896c60"
uuid = "79e6a3ab-5dfb-504d-930d-738a2a938a0e"
version = "4.3.0"
weakdeps = ["SparseArrays", "StaticArrays"]

    [deps.Adapt.extensions]
    AdaptSparseArraysExt = "SparseArrays"
    AdaptStaticArraysExt = "StaticArrays"

[[deps.AliasTables]]
deps = ["PtrArrays", "Random"]
git-tree-sha1 = "9876e1e164b144ca45e9e3198d0b689cadfed9ff"
uuid = "66dad0bd-aa9a-41b7-9441-69ab47430ed8"
version = "1.1.3"

[[deps.ArgTools]]
uuid = "0dad84c5-d112-42e6-8d28-ef12dabb789f"
version = "1.1.2"

[[deps.ArrayInterface]]
deps = ["Adapt", "LinearAlgebra"]
git-tree-sha1 = "dbd8c3bbbdbb5c2778f85f4422c39960eac65a42"
uuid = "4fba245c-0d91-5ea0-9b3e-6abc04ee57a9"
version = "7.20.0"

    [deps.ArrayInterface.extensions]
    ArrayInterfaceBandedMatricesExt = "BandedMatrices"
    ArrayInterfaceBlockBandedMatricesExt = "BlockBandedMatrices"
    ArrayInterfaceCUDAExt = "CUDA"
    ArrayInterfaceCUDSSExt = "CUDSS"
    ArrayInterfaceChainRulesCoreExt = "ChainRulesCore"
    ArrayInterfaceChainRulesExt = "ChainRules"
    ArrayInterfaceGPUArraysCoreExt = "GPUArraysCore"
    ArrayInterfaceMetalExt = "Metal"
    ArrayInterfaceReverseDiffExt = "ReverseDiff"
    ArrayInterfaceSparseArraysExt = "SparseArrays"
    ArrayInterfaceStaticArraysCoreExt = "StaticArraysCore"
    ArrayInterfaceTrackerExt = "Tracker"

    [deps.ArrayInterface.weakdeps]
    BandedMatrices = "aae01518-5342-5314-be14-df237901396f"
    BlockBandedMatrices = "ffab5731-97b5-5995-9138-79e8c1846df0"
    CUDA = "052768ef-5323-5732-b1bb-66c8b64840ba"
    CUDSS = "45b445bb-4962-46a0-9369-b4df9d0f772e"
    ChainRules = "082447d4-558c-5d27-93f4-14fc19e9eca2"
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    GPUArraysCore = "46192b85-c4d5-4398-a991-12ede77f4527"
    Metal = "dde4c033-4e86-420c-a63e-0dd931031962"
    ReverseDiff = "37e2e3b7-166d-5795-8a7a-e32c996b4267"
    SparseArrays = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"
    StaticArraysCore = "1e83bf80-4336-4d27-bf5d-d5a4f845583c"
    Tracker = "9f7883ad-71c0-57eb-9f7f-b5c9e6d3789c"

[[deps.Artifacts]]
uuid = "56f22d72-fd6d-98f1-02f0-08ddc0907c33"
version = "1.11.0"

[[deps.AxisAlgorithms]]
deps = ["LinearAlgebra", "Random", "SparseArrays", "WoodburyMatrices"]
git-tree-sha1 = "01b8ccb13d68535d73d2b0c23e39bd23155fb712"
uuid = "13072b0f-2c55-5437-9ae7-d433b7a33950"
version = "1.1.0"

[[deps.Base64]]
uuid = "2a0f44e3-6c83-55bd-87e4-b1978d98bd5f"
version = "1.11.0"

[[deps.Bijections]]
git-tree-sha1 = "a2d308fcd4c2fb90e943cf9cd2fbfa9c32b69733"
uuid = "e2ed5e7c-b2de-5872-ae92-c73ca462fb04"
version = "0.2.2"

[[deps.BitFlags]]
git-tree-sha1 = "0691e34b3bb8be9307330f88d1a3c3f25466c24d"
uuid = "d1d4a3ce-64b1-5f1a-9ba4-7e7e69966f35"
version = "0.1.9"

[[deps.Bzip2_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "1b96ea4a01afe0ea4090c5c8039690672dd13f2e"
uuid = "6e34b625-4abd-537c-b88f-471c36dfa7a0"
version = "1.0.9+0"

[[deps.CSV]]
deps = ["CodecZlib", "Dates", "FilePathsBase", "InlineStrings", "Mmap", "Parsers", "PooledArrays", "PrecompileTools", "SentinelArrays", "Tables", "Unicode", "WeakRefStrings", "WorkerUtilities"]
git-tree-sha1 = "deddd8725e5e1cc49ee205a1964256043720a6c3"
uuid = "336ed68f-0bac-5ca0-87d4-7b16caf5d00b"
version = "0.10.15"

[[deps.Cairo_jll]]
deps = ["Artifacts", "Bzip2_jll", "CompilerSupportLibraries_jll", "Fontconfig_jll", "FreeType2_jll", "Glib_jll", "JLLWrappers", "LZO_jll", "Libdl", "Pixman_jll", "Xorg_libXext_jll", "Xorg_libXrender_jll", "Zlib_jll", "libpng_jll"]
git-tree-sha1 = "2ac646d71d0d24b44f3f8c84da8c9f4d70fb67df"
uuid = "83423d85-b0ee-5818-9007-b63ccbeb887a"
version = "1.18.4+0"

[[deps.ChainRulesCore]]
deps = ["Compat", "LinearAlgebra"]
git-tree-sha1 = "e4c6a16e77171a5f5e25e9646617ab1c276c5607"
uuid = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
version = "1.26.0"
weakdeps = ["SparseArrays"]

    [deps.ChainRulesCore.extensions]
    ChainRulesCoreSparseArraysExt = "SparseArrays"

[[deps.CodecZlib]]
deps = ["TranscodingStreams", "Zlib_jll"]
git-tree-sha1 = "962834c22b66e32aa10f7611c08c8ca4e20749a9"
uuid = "944b1d66-785c-5afd-91f1-9de20f533193"
version = "0.7.8"

[[deps.ColorSchemes]]
deps = ["ColorTypes", "ColorVectorSpace", "Colors", "FixedPointNumbers", "PrecompileTools", "Random"]
git-tree-sha1 = "403f2d8e209681fcbd9468a8514efff3ea08452e"
uuid = "35d6a980-a343-548e-a6ea-1d62b119f2f4"
version = "3.29.0"

[[deps.ColorTypes]]
deps = ["FixedPointNumbers", "Random"]
git-tree-sha1 = "b10d0b65641d57b8b4d5e234446582de5047050d"
uuid = "3da002f7-5984-5a60-b8a6-cbb66c0b333f"
version = "0.11.5"

[[deps.ColorVectorSpace]]
deps = ["ColorTypes", "FixedPointNumbers", "LinearAlgebra", "Requires", "Statistics", "TensorCore"]
git-tree-sha1 = "a1f44953f2382ebb937d60dafbe2deea4bd23249"
uuid = "c3611d14-8923-5661-9e6a-0046d554d3a4"
version = "0.10.0"
weakdeps = ["SpecialFunctions"]

    [deps.ColorVectorSpace.extensions]
    SpecialFunctionsExt = "SpecialFunctions"

[[deps.Colors]]
deps = ["ColorTypes", "FixedPointNumbers", "Reexport"]
git-tree-sha1 = "37ea44092930b1811e666c3bc38065d7d87fcc74"
uuid = "5ae59095-9a9b-59fe-a467-6f913c188581"
version = "0.13.1"

[[deps.Combinatorics]]
git-tree-sha1 = "08c8b6831dc00bfea825826be0bc8336fc369860"
uuid = "861a8166-3701-5b0c-9a16-15d98fcdc6aa"
version = "1.0.2"

[[deps.CommonSolve]]
git-tree-sha1 = "0eee5eb66b1cf62cd6ad1b460238e60e4b09400c"
uuid = "38540f10-b2f7-11e9-35d8-d573e4eb0ff2"
version = "0.2.4"

[[deps.CommonSubexpressions]]
deps = ["MacroTools"]
git-tree-sha1 = "cda2cfaebb4be89c9084adaca7dd7333369715c5"
uuid = "bbf7d656-a473-5ed7-a52c-81e309532950"
version = "0.3.1"

[[deps.CommonWorldInvalidations]]
git-tree-sha1 = "ae52d1c52048455e85a387fbee9be553ec2b68d0"
uuid = "f70d9fcc-98c5-4d4a-abd7-e4cdeebd8ca8"
version = "1.0.0"

[[deps.Compat]]
deps = ["TOML", "UUIDs"]
git-tree-sha1 = "8ae8d32e09f0dcf42a36b90d4e17f5dd2e4c4215"
uuid = "34da2185-b29b-5c13-b0c7-acf172513d20"
version = "4.16.0"
weakdeps = ["Dates", "LinearAlgebra"]

    [deps.Compat.extensions]
    CompatLinearAlgebraExt = "LinearAlgebra"

[[deps.CompilerSupportLibraries_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "e66e0078-7015-5450-92f7-15fbd957f2ae"
version = "1.1.1+0"

[[deps.CompositeTypes]]
git-tree-sha1 = "bce26c3dab336582805503bed209faab1c279768"
uuid = "b152e2b5-7a66-4b01-a709-34e65c35f657"
version = "0.1.4"

[[deps.CompositionsBase]]
git-tree-sha1 = "802bb88cd69dfd1509f6670416bd4434015693ad"
uuid = "a33af91c-f02d-484b-be07-31d278c5ca2b"
version = "0.1.2"
weakdeps = ["InverseFunctions"]

    [deps.CompositionsBase.extensions]
    CompositionsBaseInverseFunctionsExt = "InverseFunctions"

[[deps.ConcurrentUtilities]]
deps = ["Serialization", "Sockets"]
git-tree-sha1 = "d9d26935a0bcffc87d2613ce14c527c99fc543fd"
uuid = "f0e56b4a-5159-44fe-b623-3e5288b988bb"
version = "2.5.0"

[[deps.ConstructionBase]]
git-tree-sha1 = "b4b092499347b18a015186eae3042f72267106cb"
uuid = "187b0558-2788-49d3-abe0-74a17ed4e7c9"
version = "1.6.0"
weakdeps = ["IntervalSets", "LinearAlgebra", "StaticArrays"]

    [deps.ConstructionBase.extensions]
    ConstructionBaseIntervalSetsExt = "IntervalSets"
    ConstructionBaseLinearAlgebraExt = "LinearAlgebra"
    ConstructionBaseStaticArraysExt = "StaticArrays"

[[deps.Contour]]
git-tree-sha1 = "439e35b0b36e2e5881738abc8857bd92ad6ff9a8"
uuid = "d38c429a-6771-53c6-b99e-75d170b6e991"
version = "0.6.3"

[[deps.Crayons]]
git-tree-sha1 = "249fe38abf76d48563e2f4556bebd215aa317e15"
uuid = "a8cc5b0e-0ffa-5ad4-8c14-923d3ee1735f"
version = "4.1.1"

[[deps.DataAPI]]
git-tree-sha1 = "abe83f3a2f1b857aac70ef8b269080af17764bbe"
uuid = "9a962f9c-6df0-11e9-0e5d-c546b8b5ee8a"
version = "1.16.0"

[[deps.DataFrames]]
deps = ["Compat", "DataAPI", "DataStructures", "Future", "InlineStrings", "InvertedIndices", "IteratorInterfaceExtensions", "LinearAlgebra", "Markdown", "Missings", "PooledArrays", "PrecompileTools", "PrettyTables", "Printf", "Random", "Reexport", "SentinelArrays", "SortingAlgorithms", "Statistics", "TableTraits", "Tables", "Unicode"]
git-tree-sha1 = "a37ac0840a1196cd00317b57e39d6586bf0fd6f6"
uuid = "a93c6f00-e57d-5684-b7b6-d8193f3e46c0"
version = "1.7.1"

[[deps.DataStructures]]
deps = ["Compat", "InteractiveUtils", "OrderedCollections"]
git-tree-sha1 = "4e1fe97fdaed23e9dc21d4d664bea76b65fc50a0"
uuid = "864edb3b-99cc-5e75-8d2d-829cb0a9cfe8"
version = "0.18.22"

[[deps.DataValueInterfaces]]
git-tree-sha1 = "bfc1187b79289637fa0ef6d4436ebdfe6905cbd6"
uuid = "e2d170a0-9d28-54be-80f0-106bbe20a464"
version = "1.0.0"

[[deps.Dates]]
deps = ["Printf"]
uuid = "ade2ca70-3891-5945-98fb-dc099432e06a"
version = "1.11.0"

[[deps.Dbus_jll]]
deps = ["Artifacts", "Expat_jll", "JLLWrappers", "Libdl"]
git-tree-sha1 = "473e9afc9cf30814eb67ffa5f2db7df82c3ad9fd"
uuid = "ee1fde0b-3d02-5ea6-8484-8dfef6360eab"
version = "1.16.2+0"

[[deps.DelimitedFiles]]
deps = ["Mmap"]
git-tree-sha1 = "9e2f36d3c96a820c678f2f1f1782582fcf685bae"
uuid = "8bb1440f-4735-579b-a4ab-409b98df4dab"
version = "1.9.1"

[[deps.DiffResults]]
deps = ["StaticArraysCore"]
git-tree-sha1 = "782dd5f4561f5d267313f23853baaaa4c52ea621"
uuid = "163ba53b-c6d8-5494-b064-1a9d43ac40c5"
version = "1.1.0"

[[deps.DiffRules]]
deps = ["IrrationalConstants", "LogExpFunctions", "NaNMath", "Random", "SpecialFunctions"]
git-tree-sha1 = "23163d55f885173722d1e4cf0f6110cdbaf7e272"
uuid = "b552c78f-8df3-52c6-915a-8e097449b14b"
version = "1.15.1"

[[deps.DifferentiationInterface]]
deps = ["ADTypes", "LinearAlgebra"]
git-tree-sha1 = "16946a4d305607c3a4af54ff35d56f0e9444ed0e"
uuid = "a0c0ee7d-e4b9-4e03-894e-1c5f64a51d63"
version = "0.7.7"

    [deps.DifferentiationInterface.extensions]
    DifferentiationInterfaceChainRulesCoreExt = "ChainRulesCore"
    DifferentiationInterfaceDiffractorExt = "Diffractor"
    DifferentiationInterfaceEnzymeExt = ["EnzymeCore", "Enzyme"]
    DifferentiationInterfaceFastDifferentiationExt = "FastDifferentiation"
    DifferentiationInterfaceFiniteDiffExt = "FiniteDiff"
    DifferentiationInterfaceFiniteDifferencesExt = "FiniteDifferences"
    DifferentiationInterfaceForwardDiffExt = ["ForwardDiff", "DiffResults"]
    DifferentiationInterfaceGPUArraysCoreExt = "GPUArraysCore"
    DifferentiationInterfaceGTPSAExt = "GTPSA"
    DifferentiationInterfaceMooncakeExt = "Mooncake"
    DifferentiationInterfacePolyesterForwardDiffExt = ["PolyesterForwardDiff", "ForwardDiff", "DiffResults"]
    DifferentiationInterfaceReverseDiffExt = ["ReverseDiff", "DiffResults"]
    DifferentiationInterfaceSparseArraysExt = "SparseArrays"
    DifferentiationInterfaceSparseConnectivityTracerExt = "SparseConnectivityTracer"
    DifferentiationInterfaceSparseMatrixColoringsExt = "SparseMatrixColorings"
    DifferentiationInterfaceStaticArraysExt = "StaticArrays"
    DifferentiationInterfaceSymbolicsExt = "Symbolics"
    DifferentiationInterfaceTrackerExt = "Tracker"
    DifferentiationInterfaceZygoteExt = ["Zygote", "ForwardDiff"]

    [deps.DifferentiationInterface.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    DiffResults = "163ba53b-c6d8-5494-b064-1a9d43ac40c5"
    Diffractor = "9f5e2b26-1114-432f-b630-d3fe2085c51c"
    Enzyme = "7da242da-08ed-463a-9acd-ee780be4f1d9"
    EnzymeCore = "f151be2c-9106-41f4-ab19-57ee4f262869"
    FastDifferentiation = "eb9bf01b-bf85-4b60-bf87-ee5de06c00be"
    FiniteDiff = "6a86dc24-6348-571c-b903-95158fe2bd41"
    FiniteDifferences = "26cc04aa-876d-5657-8c51-4c34ba976000"
    ForwardDiff = "f6369f11-7733-5829-9624-2563aa707210"
    GPUArraysCore = "46192b85-c4d5-4398-a991-12ede77f4527"
    GTPSA = "b27dd330-f138-47c5-815b-40db9dd9b6e8"
    Mooncake = "da2b9cff-9c12-43a0-ae48-6db2b0edb7d6"
    PolyesterForwardDiff = "98d1487c-24ca-40b6-b7ab-df2af84e126b"
    ReverseDiff = "37e2e3b7-166d-5795-8a7a-e32c996b4267"
    SparseArrays = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"
    SparseConnectivityTracer = "9f842d2f-2579-4b1d-911e-f412cf18a3f5"
    SparseMatrixColorings = "0a514795-09f3-496d-8182-132a7b665d35"
    StaticArrays = "90137ffa-7385-5640-81b9-e52037218182"
    Symbolics = "0c5d862f-8b57-4792-8d23-62f2024744c7"
    Tracker = "9f7883ad-71c0-57eb-9f7f-b5c9e6d3789c"
    Zygote = "e88e6eb3-aa80-5325-afca-941959d7151f"

[[deps.Distributed]]
deps = ["Random", "Serialization", "Sockets"]
uuid = "8ba89e20-285c-5b6f-9357-94700520ee1b"
version = "1.11.0"

[[deps.Distributions]]
deps = ["AliasTables", "FillArrays", "LinearAlgebra", "PDMats", "Printf", "QuadGK", "Random", "SpecialFunctions", "Statistics", "StatsAPI", "StatsBase", "StatsFuns"]
git-tree-sha1 = "3e6d038b77f22791b8e3472b7c633acea1ecac06"
uuid = "31c24e10-a181-5473-b8eb-7969acd0382f"
version = "0.25.120"

    [deps.Distributions.extensions]
    DistributionsChainRulesCoreExt = "ChainRulesCore"
    DistributionsDensityInterfaceExt = "DensityInterface"
    DistributionsTestExt = "Test"

    [deps.Distributions.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    DensityInterface = "b429d917-457f-4dbc-8f4c-0cc954292b1d"
    Test = "8dfed614-e22c-5e08-85e1-65c5234f0b40"

[[deps.DocStringExtensions]]
git-tree-sha1 = "e7b7e6f178525d17c720ab9c081e4ef04429f860"
uuid = "ffbed154-4ef7-542d-bbb7-c09d3a79fcae"
version = "0.9.4"

[[deps.DomainSets]]
deps = ["CompositeTypes", "IntervalSets", "LinearAlgebra", "StaticArrays"]
git-tree-sha1 = "c249d86e97a7e8398ce2068dce4c078a1c3464de"
uuid = "5b8099bc-c8ec-5219-889f-1d9e522a28bf"
version = "0.7.16"

    [deps.DomainSets.extensions]
    DomainSetsMakieExt = "Makie"
    DomainSetsRandomExt = "Random"

    [deps.DomainSets.weakdeps]
    Makie = "ee78f7c6-11fb-53f2-987a-cfe4a2b5a57a"
    Random = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"

[[deps.Downloads]]
deps = ["ArgTools", "FileWatching", "LibCURL", "NetworkOptions"]
uuid = "f43a241f-c20a-4ad4-852c-f6b1247861c6"
version = "1.6.0"

[[deps.DynamicPolynomials]]
deps = ["Future", "LinearAlgebra", "MultivariatePolynomials", "MutableArithmetics", "Reexport", "Test"]
git-tree-sha1 = "ca693f8707a77a0e365d49fe4622203b72b6cf1d"
uuid = "7c1d4256-1411-5781-91ec-d7bc3513ac07"
version = "0.6.3"

[[deps.EnumX]]
git-tree-sha1 = "bddad79635af6aec424f53ed8aad5d7555dc6f00"
uuid = "4e289a0a-7415-4d19-859d-a7e5c4648b56"
version = "1.0.5"

[[deps.EpollShim_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "8a4be429317c42cfae6a7fc03c31bad1970c310d"
uuid = "2702e6a9-849d-5ed8-8c21-79e8b8f9ee43"
version = "0.0.20230411+1"

[[deps.ExceptionUnwrapping]]
deps = ["Test"]
git-tree-sha1 = "d36f682e590a83d63d1c7dbd287573764682d12a"
uuid = "460bff9d-24e4-43bc-9d9f-a8973cb893f4"
version = "0.1.11"

[[deps.Expat_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "d55dffd9ae73ff72f1c0482454dcf2ec6c6c4a63"
uuid = "2e619515-83b5-522b-bb60-26c02a35a201"
version = "2.6.5+0"

[[deps.ExprTools]]
git-tree-sha1 = "27415f162e6028e81c72b82ef756bf321213b6ec"
uuid = "e2ba6199-217a-4e67-a87a-7c52f15ade04"
version = "0.1.10"

[[deps.ExproniconLite]]
git-tree-sha1 = "c13f0b150373771b0fdc1713c97860f8df12e6c2"
uuid = "55351af7-c7e9-48d6-89ff-24e801d99491"
version = "0.10.14"

[[deps.FFMPEG]]
deps = ["FFMPEG_jll"]
git-tree-sha1 = "53ebe7511fa11d33bec688a9178fac4e49eeee00"
uuid = "c87230d0-a227-11e9-1b43-d7ebe4e7570a"
version = "0.4.2"

[[deps.FFMPEG_jll]]
deps = ["Artifacts", "Bzip2_jll", "FreeType2_jll", "FriBidi_jll", "JLLWrappers", "LAME_jll", "Libdl", "Ogg_jll", "OpenSSL_jll", "Opus_jll", "PCRE2_jll", "Zlib_jll", "libaom_jll", "libass_jll", "libfdk_aac_jll", "libvorbis_jll", "x264_jll", "x265_jll"]
git-tree-sha1 = "466d45dc38e15794ec7d5d63ec03d776a9aff36e"
uuid = "b22a6f82-2f65-5046-a5b2-351ab43fb4e5"
version = "4.4.4+1"

[[deps.FilePathsBase]]
deps = ["Compat", "Dates"]
git-tree-sha1 = "3bab2c5aa25e7840a4b065805c0cdfc01f3068d2"
uuid = "48062228-2e41-5def-b9a4-89aafe57970f"
version = "0.9.24"
weakdeps = ["Mmap", "Test"]

    [deps.FilePathsBase.extensions]
    FilePathsBaseMmapExt = "Mmap"
    FilePathsBaseTestExt = "Test"

[[deps.FileWatching]]
uuid = "7b1f6079-737a-58dc-b8bc-7a2ca5c1b5ee"
version = "1.11.0"

[[deps.FillArrays]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "6a70198746448456524cb442b8af316927ff3e1a"
uuid = "1a297f60-69ca-5386-bcde-b61e274b549b"
version = "1.13.0"
weakdeps = ["PDMats", "SparseArrays", "Statistics"]

    [deps.FillArrays.extensions]
    FillArraysPDMatsExt = "PDMats"
    FillArraysSparseArraysExt = "SparseArrays"
    FillArraysStatisticsExt = "Statistics"

[[deps.FiniteDiff]]
deps = ["ArrayInterface", "LinearAlgebra", "Setfield"]
git-tree-sha1 = "31fd32af86234b6b71add76229d53129aa1b87a9"
uuid = "6a86dc24-6348-571c-b903-95158fe2bd41"
version = "2.28.1"

    [deps.FiniteDiff.extensions]
    FiniteDiffBandedMatricesExt = "BandedMatrices"
    FiniteDiffBlockBandedMatricesExt = "BlockBandedMatrices"
    FiniteDiffSparseArraysExt = "SparseArrays"
    FiniteDiffStaticArraysExt = "StaticArrays"

    [deps.FiniteDiff.weakdeps]
    BandedMatrices = "aae01518-5342-5314-be14-df237901396f"
    BlockBandedMatrices = "ffab5731-97b5-5995-9138-79e8c1846df0"
    SparseArrays = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"
    StaticArrays = "90137ffa-7385-5640-81b9-e52037218182"

[[deps.FixedPointNumbers]]
deps = ["Statistics"]
git-tree-sha1 = "05882d6995ae5c12bb5f36dd2ed3f61c98cbb172"
uuid = "53c48c17-4a7d-5ca2-90c5-79b7896eea93"
version = "0.8.5"

[[deps.Fontconfig_jll]]
deps = ["Artifacts", "Bzip2_jll", "Expat_jll", "FreeType2_jll", "JLLWrappers", "Libdl", "Libuuid_jll", "Zlib_jll"]
git-tree-sha1 = "301b5d5d731a0654825f1f2e906990f7141a106b"
uuid = "a3f928ae-7b40-5064-980b-68af3947d34b"
version = "2.16.0+0"

[[deps.Format]]
git-tree-sha1 = "9c68794ef81b08086aeb32eeaf33531668d5f5fc"
uuid = "1fa38f19-a742-5d3f-a2b9-30dd87b9d5f8"
version = "1.3.7"

[[deps.ForwardDiff]]
deps = ["CommonSubexpressions", "DiffResults", "DiffRules", "LinearAlgebra", "LogExpFunctions", "NaNMath", "Preferences", "Printf", "Random", "SpecialFunctions"]
git-tree-sha1 = "ce15956960057e9ff7f1f535400ffa14c92429a4"
uuid = "f6369f11-7733-5829-9624-2563aa707210"
version = "1.1.0"
weakdeps = ["StaticArrays"]

    [deps.ForwardDiff.extensions]
    ForwardDiffStaticArraysExt = "StaticArrays"

[[deps.FreeType2_jll]]
deps = ["Artifacts", "Bzip2_jll", "JLLWrappers", "Libdl", "Zlib_jll"]
git-tree-sha1 = "2c5512e11c791d1baed2049c5652441b28fc6a31"
uuid = "d7e528f0-a631-5988-bf34-fe36492bcfd7"
version = "2.13.4+0"

[[deps.FriBidi_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "7a214fdac5ed5f59a22c2d9a885a16da1c74bbc7"
uuid = "559328eb-81f9-559d-9380-de523a88c83c"
version = "1.0.17+0"

[[deps.FunctionWrappers]]
git-tree-sha1 = "d62485945ce5ae9c0c48f124a84998d755bae00e"
uuid = "069b7b12-0de2-55c6-9aab-29f3d0a68a2e"
version = "1.1.3"

[[deps.FunctionWrappersWrappers]]
deps = ["FunctionWrappers"]
git-tree-sha1 = "b104d487b34566608f8b4e1c39fb0b10aa279ff8"
uuid = "77dc65aa-8811-40c2-897b-53d922fa7daf"
version = "0.1.3"

[[deps.Future]]
deps = ["Random"]
uuid = "9fa8497b-333b-5362-9e8d-4d0656e87820"
version = "1.11.0"

[[deps.GLFW_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Libglvnd_jll", "Xorg_libXcursor_jll", "Xorg_libXi_jll", "Xorg_libXinerama_jll", "Xorg_libXrandr_jll", "libdecor_jll", "xkbcommon_jll"]
git-tree-sha1 = "fcb0584ff34e25155876418979d4c8971243bb89"
uuid = "0656b61e-2033-5cc2-a64a-77c0f6c09b89"
version = "3.4.0+2"

[[deps.GPUArraysCore]]
deps = ["Adapt"]
git-tree-sha1 = "83cf05ab16a73219e5f6bd1bdfa9848fa24ac627"
uuid = "46192b85-c4d5-4398-a991-12ede77f4527"
version = "0.2.0"

[[deps.GR]]
deps = ["Artifacts", "Base64", "DelimitedFiles", "Downloads", "GR_jll", "HTTP", "JSON", "Libdl", "LinearAlgebra", "Preferences", "Printf", "Qt6Wayland_jll", "Random", "Serialization", "Sockets", "TOML", "Tar", "Test", "p7zip_jll"]
git-tree-sha1 = "4424dca1462cc3f19a0e6f07b809ad948ac1d62b"
uuid = "28b8d3ca-fb5f-59d9-8090-bfdbd6d07a71"
version = "0.73.16"

[[deps.GR_jll]]
deps = ["Artifacts", "Bzip2_jll", "Cairo_jll", "FFMPEG_jll", "Fontconfig_jll", "FreeType2_jll", "GLFW_jll", "JLLWrappers", "JpegTurbo_jll", "Libdl", "Libtiff_jll", "Pixman_jll", "Qt6Base_jll", "Zlib_jll", "libpng_jll"]
git-tree-sha1 = "d7ecfaca1ad1886de4f9053b5b8aef34f36ede7f"
uuid = "d2c73de3-f751-5644-a686-071e5b155ba9"
version = "0.73.16+0"

[[deps.Gettext_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "Libdl", "Libiconv_jll", "Pkg", "XML2_jll"]
git-tree-sha1 = "9b02998aba7bf074d14de89f9d37ca24a1a0b046"
uuid = "78b55507-aeef-58d4-861c-77aaff3498b1"
version = "0.21.0+0"

[[deps.Glib_jll]]
deps = ["Artifacts", "Gettext_jll", "JLLWrappers", "Libdl", "Libffi_jll", "Libiconv_jll", "Libmount_jll", "PCRE2_jll", "Zlib_jll"]
git-tree-sha1 = "b0036b392358c80d2d2124746c2bf3d48d457938"
uuid = "7746bdde-850d-59dc-9ae8-88ece973131d"
version = "2.82.4+0"

[[deps.Graphite2_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "8a6dbda1fd736d60cc477d99f2e7a042acfa46e8"
uuid = "3b182d85-2403-5c21-9c21-1e1f0cc25472"
version = "1.3.15+0"

[[deps.Grisu]]
git-tree-sha1 = "53bb909d1151e57e2484c3d1b53e19552b887fb2"
uuid = "42e2da0e-8278-4e71-bc24-59509adca0fe"
version = "1.0.2"

[[deps.HTTP]]
deps = ["Base64", "CodecZlib", "ConcurrentUtilities", "Dates", "ExceptionUnwrapping", "Logging", "LoggingExtras", "MbedTLS", "NetworkOptions", "OpenSSL", "PrecompileTools", "Random", "SimpleBufferStream", "Sockets", "URIs", "UUIDs"]
git-tree-sha1 = "f93655dc73d7a0b4a368e3c0bce296ae035ad76e"
uuid = "cd3eb016-35fb-5094-929b-558a96fad6f3"
version = "1.10.16"

[[deps.HarfBuzz_jll]]
deps = ["Artifacts", "Cairo_jll", "Fontconfig_jll", "FreeType2_jll", "Glib_jll", "Graphite2_jll", "JLLWrappers", "Libdl", "Libffi_jll"]
git-tree-sha1 = "55c53be97790242c29031e5cd45e8ac296dadda3"
uuid = "2e76f6c2-a576-52d4-95c1-20adfe4de566"
version = "8.5.0+0"

[[deps.HypergeometricFunctions]]
deps = ["LinearAlgebra", "OpenLibm_jll", "SpecialFunctions"]
git-tree-sha1 = "68c173f4f449de5b438ee67ed0c9c748dc31a2ec"
uuid = "34004b35-14d8-5ef3-9330-4cdb6864b03a"
version = "0.3.28"

[[deps.Hyperscript]]
deps = ["Test"]
git-tree-sha1 = "179267cfa5e712760cd43dcae385d7ea90cc25a4"
uuid = "47d2ed2b-36de-50cf-bf87-49c2cf4b8b91"
version = "0.0.5"

[[deps.HypertextLiteral]]
deps = ["Tricks"]
git-tree-sha1 = "7134810b1afce04bbc1045ca1985fbe81ce17653"
uuid = "ac1192a8-f4b3-4bfe-ba22-af5b92cd3ab2"
version = "0.9.5"

[[deps.IOCapture]]
deps = ["Logging", "Random"]
git-tree-sha1 = "b6d6bfdd7ce25b0f9b2f6b3dd56b2673a66c8770"
uuid = "b5f81e59-6552-4d32-b1f0-c071b021bf89"
version = "0.2.5"

[[deps.InlineStrings]]
git-tree-sha1 = "8f3d257792a522b4601c24a577954b0a8cd7334d"
uuid = "842dd82b-1e85-43dc-bf29-5d0ee9dffc48"
version = "1.4.5"

    [deps.InlineStrings.extensions]
    ArrowTypesExt = "ArrowTypes"
    ParsersExt = "Parsers"

    [deps.InlineStrings.weakdeps]
    ArrowTypes = "31f734f8-188a-4ce0-8406-c8a06bd891cd"
    Parsers = "69de0a69-1ddd-5017-9359-2bf0b02dc9f0"

[[deps.IntegerMathUtils]]
git-tree-sha1 = "4c1acff2dc6b6967e7e750633c50bc3b8d83e617"
uuid = "18e54dd8-cb9d-406c-a71d-865a43cbb235"
version = "0.1.3"

[[deps.InteractiveUtils]]
deps = ["Markdown"]
uuid = "b77e0a4c-d291-57a0-90e8-8db25a27a240"
version = "1.11.0"

[[deps.Interpolations]]
deps = ["Adapt", "AxisAlgorithms", "ChainRulesCore", "LinearAlgebra", "OffsetArrays", "Random", "Ratios", "SharedArrays", "SparseArrays", "StaticArrays", "WoodburyMatrices"]
git-tree-sha1 = "65d505fa4c0d7072990d659ef3fc086eb6da8208"
uuid = "a98d9a8b-a2ab-59e6-89dd-64a1c18fca59"
version = "0.16.2"
weakdeps = ["ForwardDiff", "Unitful"]

    [deps.Interpolations.extensions]
    InterpolationsForwardDiffExt = "ForwardDiff"
    InterpolationsUnitfulExt = "Unitful"

[[deps.IntervalSets]]
git-tree-sha1 = "5fbb102dcb8b1a858111ae81d56682376130517d"
uuid = "8197267c-284f-5f27-9208-e0e47529a953"
version = "0.7.11"
weakdeps = ["Random", "RecipesBase", "Statistics"]

    [deps.IntervalSets.extensions]
    IntervalSetsRandomExt = "Random"
    IntervalSetsRecipesBaseExt = "RecipesBase"
    IntervalSetsStatisticsExt = "Statistics"

[[deps.InverseFunctions]]
git-tree-sha1 = "a779299d77cd080bf77b97535acecd73e1c5e5cb"
uuid = "3587e190-3f89-42d0-90ee-14403ec27112"
version = "0.1.17"
weakdeps = ["Dates", "Test"]

    [deps.InverseFunctions.extensions]
    InverseFunctionsDatesExt = "Dates"
    InverseFunctionsTestExt = "Test"

[[deps.InvertedIndices]]
git-tree-sha1 = "6da3c4316095de0f5ee2ebd875df8721e7e0bdbe"
uuid = "41ab1584-1d38-5bbf-9106-f11c6c58b48f"
version = "1.3.1"

[[deps.IrrationalConstants]]
git-tree-sha1 = "e2222959fbc6c19554dc15174c81bf7bf3aa691c"
uuid = "92d709cd-6900-40b7-9082-c6be49f344b6"
version = "0.2.4"

[[deps.IteratorInterfaceExtensions]]
git-tree-sha1 = "a3f24677c21f5bbe9d2a714f95dcd58337fb2856"
uuid = "82899510-4779-5014-852e-03e436cf321d"
version = "1.0.0"

[[deps.JLFzf]]
deps = ["REPL", "Random", "fzf_jll"]
git-tree-sha1 = "82f7acdc599b65e0f8ccd270ffa1467c21cb647b"
uuid = "1019f520-868f-41f5-a6de-eb00f4b6a39c"
version = "0.1.11"

[[deps.JLLWrappers]]
deps = ["Artifacts", "Preferences"]
git-tree-sha1 = "a007feb38b422fbdab534406aeca1b86823cb4d6"
uuid = "692b3bcd-3c85-4b1f-b108-f13ce0eb3210"
version = "1.7.0"

[[deps.JSON]]
deps = ["Dates", "Mmap", "Parsers", "Unicode"]
git-tree-sha1 = "31e996f0a15c7b280ba9f76636b3ff9e2ae58c9a"
uuid = "682c06a0-de6a-54ab-a142-c8b1cf79cde6"
version = "0.21.4"

[[deps.Jieko]]
deps = ["ExproniconLite"]
git-tree-sha1 = "2f05ed29618da60c06a87e9c033982d4f71d0b6c"
uuid = "ae98c720-c025-4a4a-838c-29b094483192"
version = "0.2.1"

[[deps.JpegTurbo_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "eac1206917768cb54957c65a615460d87b455fc1"
uuid = "aacddb02-875f-59d6-b918-886e6ef4fbf8"
version = "3.1.1+0"

[[deps.LAME_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "170b660facf5df5de098d866564877e119141cbd"
uuid = "c1c5ebd0-6772-5130-a774-d5fcae4a789d"
version = "3.100.2+0"

[[deps.LERC_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "aaafe88dccbd957a8d82f7d05be9b69172e0cee3"
uuid = "88015f11-f218-50d7-93a8-a6af411a945d"
version = "4.0.1+0"

[[deps.LLVMOpenMP_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "eb62a3deb62fc6d8822c0c4bef73e4412419c5d8"
uuid = "1d63c593-3942-5779-bab2-d838dc0a180e"
version = "18.1.8+0"

[[deps.LZO_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "1c602b1127f4751facb671441ca72715cc95938a"
uuid = "dd4b983a-f0e5-5f8d-a1b7-129d4a5fb1ac"
version = "2.10.3+0"

[[deps.LaTeXStrings]]
git-tree-sha1 = "dda21b8cbd6a6c40d9d02a73230f9d70fed6918c"
uuid = "b964fa9f-0449-5b57-a5c2-d3ea65f4040f"
version = "1.4.0"

[[deps.Latexify]]
deps = ["Format", "InteractiveUtils", "LaTeXStrings", "MacroTools", "Markdown", "OrderedCollections", "Requires"]
git-tree-sha1 = "cd10d2cc78d34c0e2a3a36420ab607b611debfbb"
uuid = "23fbe1c1-3f47-55db-b15f-69d7ec21a316"
version = "0.16.7"

    [deps.Latexify.extensions]
    DataFramesExt = "DataFrames"
    SparseArraysExt = "SparseArrays"
    SymEngineExt = "SymEngine"

    [deps.Latexify.weakdeps]
    DataFrames = "a93c6f00-e57d-5684-b7b6-d8193f3e46c0"
    SparseArrays = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"
    SymEngine = "123dc426-2d89-5057-bbad-38513e3affd8"

[[deps.LibCURL]]
deps = ["LibCURL_jll", "MozillaCACerts_jll"]
uuid = "b27032c2-a3e7-50c8-80cd-2d36dbcbfd21"
version = "0.6.4"

[[deps.LibCURL_jll]]
deps = ["Artifacts", "LibSSH2_jll", "Libdl", "MbedTLS_jll", "Zlib_jll", "nghttp2_jll"]
uuid = "deac9b47-8bc7-5906-a0fe-35ac56dc84c0"
version = "8.6.0+0"

[[deps.LibGit2]]
deps = ["Base64", "LibGit2_jll", "NetworkOptions", "Printf", "SHA"]
uuid = "76f85450-5226-5b5a-8eaa-529ad045b433"
version = "1.11.0"

[[deps.LibGit2_jll]]
deps = ["Artifacts", "LibSSH2_jll", "Libdl", "MbedTLS_jll"]
uuid = "e37daf67-58a4-590a-8e99-b0245dd2ffc5"
version = "1.7.2+0"

[[deps.LibSSH2_jll]]
deps = ["Artifacts", "Libdl", "MbedTLS_jll"]
uuid = "29816b5a-b9ab-546f-933c-edad1886dfa8"
version = "1.11.0+1"

[[deps.Libdl]]
uuid = "8f399da3-3557-5675-b5ff-fb832c97cbdb"
version = "1.11.0"

[[deps.Libffi_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "27ecae93dd25ee0909666e6835051dd684cc035e"
uuid = "e9f186c6-92d2-5b65-8a66-fee21dc1b490"
version = "3.2.2+2"

[[deps.Libglvnd_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll", "Xorg_libXext_jll"]
git-tree-sha1 = "d36c21b9e7c172a44a10484125024495e2625ac0"
uuid = "7e76a0d4-f3c7-5321-8279-8d96eeed0f29"
version = "1.7.1+1"

[[deps.Libiconv_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "be484f5c92fad0bd8acfef35fe017900b0b73809"
uuid = "94ce4f54-9a6c-5748-9c1c-f9c7231a4531"
version = "1.18.0+0"

[[deps.Libmount_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "a31572773ac1b745e0343fe5e2c8ddda7a37e997"
uuid = "4b2f31a3-9ecc-558c-b454-b3730dcb73e9"
version = "2.41.0+0"

[[deps.Libtiff_jll]]
deps = ["Artifacts", "JLLWrappers", "JpegTurbo_jll", "LERC_jll", "Libdl", "XZ_jll", "Zlib_jll", "Zstd_jll"]
git-tree-sha1 = "4ab7581296671007fc33f07a721631b8855f4b1d"
uuid = "89763e89-9b03-5906-acba-b20f662cd828"
version = "4.7.1+0"

[[deps.Libuuid_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "321ccef73a96ba828cd51f2ab5b9f917fa73945a"
uuid = "38a345b3-de98-5d2b-a5d3-14cd9215e700"
version = "2.41.0+0"

[[deps.LinearAlgebra]]
deps = ["Libdl", "OpenBLAS_jll", "libblastrampoline_jll"]
uuid = "37e2e46d-f89d-539d-b4ee-838fcccc9c8e"
version = "1.11.0"

[[deps.LogExpFunctions]]
deps = ["DocStringExtensions", "IrrationalConstants", "LinearAlgebra"]
git-tree-sha1 = "13ca9e2586b89836fd20cccf56e57e2b9ae7f38f"
uuid = "2ab3a3ac-af41-5b50-aa03-7779005ae688"
version = "0.3.29"

    [deps.LogExpFunctions.extensions]
    LogExpFunctionsChainRulesCoreExt = "ChainRulesCore"
    LogExpFunctionsChangesOfVariablesExt = "ChangesOfVariables"
    LogExpFunctionsInverseFunctionsExt = "InverseFunctions"

    [deps.LogExpFunctions.weakdeps]
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    ChangesOfVariables = "9e997f8a-9a97-42d5-a9f1-ce6bfc15e2c0"
    InverseFunctions = "3587e190-3f89-42d0-90ee-14403ec27112"

[[deps.Logging]]
uuid = "56ddb016-857b-54e1-b83d-db4d58db5568"
version = "1.11.0"

[[deps.LoggingExtras]]
deps = ["Dates", "Logging"]
git-tree-sha1 = "f02b56007b064fbfddb4c9cd60161b6dd0f40df3"
uuid = "e6f89c97-d47a-5376-807f-9c37f3926c36"
version = "1.1.0"

[[deps.LsqFit]]
deps = ["Distributions", "ForwardDiff", "LinearAlgebra", "NLSolversBase", "Printf", "StatsAPI"]
git-tree-sha1 = "f386224fa41af0c27f45e2f9a8f323e538143b43"
uuid = "2fda8390-95c7-5789-9bda-21331edee243"
version = "0.15.1"

[[deps.MIMEs]]
git-tree-sha1 = "c64d943587f7187e751162b3b84445bbbd79f691"
uuid = "6c6e2e6c-3030-632d-7369-2d6c69616d65"
version = "1.1.0"

[[deps.MacroTools]]
git-tree-sha1 = "1e0228a030642014fe5cfe68c2c0a818f9e3f522"
uuid = "1914dd2f-81c6-5fcd-8719-6d5c9610ff09"
version = "0.5.16"

[[deps.Markdown]]
deps = ["Base64"]
uuid = "d6f4376e-aef5-505a-96c1-9c027394607a"
version = "1.11.0"

[[deps.MbedTLS]]
deps = ["Dates", "MbedTLS_jll", "MozillaCACerts_jll", "NetworkOptions", "Random", "Sockets"]
git-tree-sha1 = "c067a280ddc25f196b5e7df3877c6b226d390aaf"
uuid = "739be429-bea8-5141-9913-cc70e7f3736d"
version = "1.1.9"

[[deps.MbedTLS_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "c8ffd9c3-330d-5841-b78e-0817d7145fa1"
version = "2.28.6+0"

[[deps.Measures]]
git-tree-sha1 = "c13304c81eec1ed3af7fc20e75fb6b26092a1102"
uuid = "442fdcdd-2543-5da2-b0f3-8c86c306513e"
version = "0.3.2"

[[deps.Missings]]
deps = ["DataAPI"]
git-tree-sha1 = "ec4f7fbeab05d7747bdf98eb74d130a2a2ed298d"
uuid = "e1d29d7a-bbdc-5cf2-9ac0-f12de2c33e28"
version = "1.2.0"

[[deps.Mmap]]
uuid = "a63ad114-7e13-5084-954f-fe012c677804"
version = "1.11.0"

[[deps.Moshi]]
deps = ["ExproniconLite", "Jieko"]
git-tree-sha1 = "53f817d3e84537d84545e0ad749e483412dd6b2a"
uuid = "2e0e35c7-a2e4-4343-998d-7ef72827ed2d"
version = "0.3.7"

[[deps.MozillaCACerts_jll]]
uuid = "14a3606d-f60d-562e-9121-12d972cd8159"
version = "2023.12.12"

[[deps.MultivariatePolynomials]]
deps = ["ChainRulesCore", "DataStructures", "LinearAlgebra", "MutableArithmetics"]
git-tree-sha1 = "fade91fe9bee7b142d332fc6ab3f0deea29f637b"
uuid = "102ac46a-7ee4-5c85-9060-abc95bfdeaa3"
version = "0.5.9"

[[deps.MutableArithmetics]]
deps = ["LinearAlgebra", "SparseArrays", "Test"]
git-tree-sha1 = "491bdcdc943fcbc4c005900d7463c9f216aabf4c"
uuid = "d8a4904e-b15c-11e9-3269-09a3773c0cb0"
version = "1.6.4"

[[deps.NLSolversBase]]
deps = ["ADTypes", "DifferentiationInterface", "Distributed", "FiniteDiff", "ForwardDiff"]
git-tree-sha1 = "25a6638571a902ecfb1ae2a18fc1575f86b1d4df"
uuid = "d41bc354-129a-5804-8e4c-c37616107c6c"
version = "7.10.0"

[[deps.NaNMath]]
deps = ["OpenLibm_jll"]
git-tree-sha1 = "9b8215b1ee9e78a293f99797cd31375471b2bcae"
uuid = "77ba4419-2d1f-58cd-9bb1-8ffee604a2e3"
version = "1.1.3"

[[deps.NetworkOptions]]
uuid = "ca575930-c2e3-43a9-ace4-1e988b2c1908"
version = "1.2.0"

[[deps.OffsetArrays]]
git-tree-sha1 = "117432e406b5c023f665fa73dc26e79ec3630151"
uuid = "6fe1bfb0-de20-5000-8ca7-80f57d26f881"
version = "1.17.0"
weakdeps = ["Adapt"]

    [deps.OffsetArrays.extensions]
    OffsetArraysAdaptExt = "Adapt"

[[deps.Ogg_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "887579a3eb005446d514ab7aeac5d1d027658b8f"
uuid = "e7412a2a-1a6e-54c0-be00-318e2571c051"
version = "1.3.5+1"

[[deps.OpenBLAS_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Libdl"]
uuid = "4536629a-c528-5b80-bd46-f80d51c5b363"
version = "0.3.27+1"

[[deps.OpenLibm_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "05823500-19ac-5b8b-9628-191a04bc5112"
version = "0.8.5+0"

[[deps.OpenSSL]]
deps = ["BitFlags", "Dates", "MozillaCACerts_jll", "OpenSSL_jll", "Sockets"]
git-tree-sha1 = "f1a7e086c677df53e064e0fdd2c9d0b0833e3f6e"
uuid = "4d8831e6-92b7-49fb-bdf8-b643e874388c"
version = "1.5.0"

[[deps.OpenSSL_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "9216a80ff3682833ac4b733caa8c00390620ba5d"
uuid = "458c3c95-2e84-50aa-8efc-19380b2a3a95"
version = "3.5.0+0"

[[deps.OpenSpecFun_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "Libdl"]
git-tree-sha1 = "1346c9208249809840c91b26703912dff463d335"
uuid = "efe28fd5-8261-553b-a9e1-b2916fc3738e"
version = "0.5.6+0"

[[deps.Opus_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "6703a85cb3781bd5909d48730a67205f3f31a575"
uuid = "91d4177d-7536-5919-b921-800302f37372"
version = "1.3.3+0"

[[deps.OrderedCollections]]
git-tree-sha1 = "05868e21324cede2207c6f0f466b4bfef6d5e7ee"
uuid = "bac558e1-5e72-5ebc-8fee-abe8a469f55d"
version = "1.8.1"

[[deps.PCRE2_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "efcefdf7-47ab-520b-bdef-62a2eaa19f15"
version = "10.42.0+1"

[[deps.PDMats]]
deps = ["LinearAlgebra", "SparseArrays", "SuiteSparse"]
git-tree-sha1 = "f07c06228a1c670ae4c87d1276b92c7c597fdda0"
uuid = "90014a1f-27ba-587c-ab20-58faa44d9150"
version = "0.11.35"

[[deps.Pango_jll]]
deps = ["Artifacts", "Cairo_jll", "Fontconfig_jll", "FreeType2_jll", "FriBidi_jll", "Glib_jll", "HarfBuzz_jll", "JLLWrappers", "Libdl"]
git-tree-sha1 = "3b31172c032a1def20c98dae3f2cdc9d10e3b561"
uuid = "36c8627f-9965-5494-a995-c6b170f724f3"
version = "1.56.1+0"

[[deps.Parsers]]
deps = ["Dates", "PrecompileTools", "UUIDs"]
git-tree-sha1 = "7d2f8f21da5db6a806faf7b9b292296da42b2810"
uuid = "69de0a69-1ddd-5017-9359-2bf0b02dc9f0"
version = "2.8.3"

[[deps.Pixman_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "JLLWrappers", "LLVMOpenMP_jll", "Libdl"]
git-tree-sha1 = "db76b1ecd5e9715f3d043cec13b2ec93ce015d53"
uuid = "30392449-352a-5448-841d-b1acce4e97dc"
version = "0.44.2+0"

[[deps.Pkg]]
deps = ["Artifacts", "Dates", "Downloads", "FileWatching", "LibGit2", "Libdl", "Logging", "Markdown", "Printf", "Random", "SHA", "TOML", "Tar", "UUIDs", "p7zip_jll"]
uuid = "44cfe95a-1eb2-52ea-b672-e2afdf69b78f"
version = "1.11.0"
weakdeps = ["REPL"]

    [deps.Pkg.extensions]
    REPLExt = "REPL"

[[deps.PlotThemes]]
deps = ["PlotUtils", "Statistics"]
git-tree-sha1 = "41031ef3a1be6f5bbbf3e8073f210556daeae5ca"
uuid = "ccf2f8ad-2431-5c83-bf29-c5338b663b6a"
version = "3.3.0"

[[deps.PlotUtils]]
deps = ["ColorSchemes", "Colors", "Dates", "PrecompileTools", "Printf", "Random", "Reexport", "StableRNGs", "Statistics"]
git-tree-sha1 = "3ca9a356cd2e113c420f2c13bea19f8d3fb1cb18"
uuid = "995b91a9-d308-5afd-9ec6-746e21dbc043"
version = "1.4.3"

[[deps.Plots]]
deps = ["Base64", "Contour", "Dates", "Downloads", "FFMPEG", "FixedPointNumbers", "GR", "JLFzf", "JSON", "LaTeXStrings", "Latexify", "LinearAlgebra", "Measures", "NaNMath", "Pkg", "PlotThemes", "PlotUtils", "PrecompileTools", "Printf", "REPL", "Random", "RecipesBase", "RecipesPipeline", "Reexport", "RelocatableFolders", "Requires", "Scratch", "Showoff", "SparseArrays", "Statistics", "StatsBase", "TOML", "UUIDs", "UnicodeFun", "UnitfulLatexify", "Unzip"]
git-tree-sha1 = "809ba625a00c605f8d00cd2a9ae19ce34fc24d68"
uuid = "91a5bcdd-55d7-5caf-9e0b-520d859cae80"
version = "1.40.13"

    [deps.Plots.extensions]
    FileIOExt = "FileIO"
    GeometryBasicsExt = "GeometryBasics"
    IJuliaExt = "IJulia"
    ImageInTerminalExt = "ImageInTerminal"
    UnitfulExt = "Unitful"

    [deps.Plots.weakdeps]
    FileIO = "5789e2e9-d7fb-5bc7-8068-2c6fae9b9549"
    GeometryBasics = "5c1252a2-5f33-56bf-86c9-59e7332b4326"
    IJulia = "7073ff75-c697-5162-941a-fcdaad2a7d2a"
    ImageInTerminal = "d8c32880-2388-543b-8c61-d9f865259254"
    Unitful = "1986cc42-f94f-5a68-af5c-568840ba703d"

[[deps.PlutoUI]]
deps = ["AbstractPlutoDingetjes", "Base64", "ColorTypes", "Dates", "FixedPointNumbers", "Hyperscript", "HypertextLiteral", "IOCapture", "InteractiveUtils", "JSON", "Logging", "MIMEs", "Markdown", "Random", "Reexport", "URIs", "UUIDs"]
git-tree-sha1 = "7e71a55b87222942f0f9337be62e26b1f103d3e4"
uuid = "7f904dfe-b85e-4ff6-b463-dae2292396a8"
version = "0.7.61"

[[deps.PooledArrays]]
deps = ["DataAPI", "Future"]
git-tree-sha1 = "36d8b4b899628fb92c2749eb488d884a926614d3"
uuid = "2dfb63ee-cc39-5dd5-95bd-886bf059d720"
version = "1.4.3"

[[deps.PreallocationTools]]
deps = ["Adapt", "ArrayInterface", "PrecompileTools"]
git-tree-sha1 = "c05b4c6325262152483a1ecb6c69846d2e01727b"
uuid = "d236fae5-4411-538c-8e31-a6e3d9e00b46"
version = "0.4.34"

    [deps.PreallocationTools.extensions]
    PreallocationToolsForwardDiffExt = "ForwardDiff"
    PreallocationToolsReverseDiffExt = "ReverseDiff"
    PreallocationToolsSparseConnectivityTracerExt = "SparseConnectivityTracer"

    [deps.PreallocationTools.weakdeps]
    ForwardDiff = "f6369f11-7733-5829-9624-2563aa707210"
    ReverseDiff = "37e2e3b7-166d-5795-8a7a-e32c996b4267"
    SparseConnectivityTracer = "9f842d2f-2579-4b1d-911e-f412cf18a3f5"

[[deps.PrecompileTools]]
deps = ["Preferences"]
git-tree-sha1 = "5aa36f7049a63a1528fe8f7c3f2113413ffd4e1f"
uuid = "aea7be01-6a6a-4083-8856-8a6e6704d82a"
version = "1.2.1"

[[deps.Preferences]]
deps = ["TOML"]
git-tree-sha1 = "0f27480397253da18fe2c12a4ba4eb9eb208bf3d"
uuid = "21216c6a-2e73-6563-6e65-726566657250"
version = "1.5.0"

[[deps.PrettyTables]]
deps = ["Crayons", "LaTeXStrings", "Markdown", "PrecompileTools", "Printf", "Reexport", "StringManipulation", "Tables"]
git-tree-sha1 = "1101cd475833706e4d0e7b122218257178f48f34"
uuid = "08abe8d2-0d0c-5749-adfa-8a2ac140af0d"
version = "2.4.0"

[[deps.Primes]]
deps = ["IntegerMathUtils"]
git-tree-sha1 = "25cdd1d20cd005b52fc12cb6be3f75faaf59bb9b"
uuid = "27ebfcd6-29c5-5fa9-bf4b-fb8fc14df3ae"
version = "0.5.7"

[[deps.Printf]]
deps = ["Unicode"]
uuid = "de0858da-6303-5e67-8744-51eddeeeb8d7"
version = "1.11.0"

[[deps.PtrArrays]]
git-tree-sha1 = "1d36ef11a9aaf1e8b74dacc6a731dd1de8fd493d"
uuid = "43287f4e-b6f4-7ad1-bb20-aadabca52c3d"
version = "1.3.0"

[[deps.Qt6Base_jll]]
deps = ["Artifacts", "CompilerSupportLibraries_jll", "Fontconfig_jll", "Glib_jll", "JLLWrappers", "Libdl", "Libglvnd_jll", "OpenSSL_jll", "Vulkan_Loader_jll", "Xorg_libSM_jll", "Xorg_libXext_jll", "Xorg_libXrender_jll", "Xorg_libxcb_jll", "Xorg_xcb_util_cursor_jll", "Xorg_xcb_util_image_jll", "Xorg_xcb_util_keysyms_jll", "Xorg_xcb_util_renderutil_jll", "Xorg_xcb_util_wm_jll", "Zlib_jll", "libinput_jll", "xkbcommon_jll"]
git-tree-sha1 = "eb38d376097f47316fe089fc62cb7c6d85383a52"
uuid = "c0090381-4147-56d7-9ebc-da0b1113ec56"
version = "6.8.2+1"

[[deps.Qt6Declarative_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Qt6Base_jll", "Qt6ShaderTools_jll"]
git-tree-sha1 = "da7adf145cce0d44e892626e647f9dcbe9cb3e10"
uuid = "629bc702-f1f5-5709-abd5-49b8460ea067"
version = "6.8.2+1"

[[deps.Qt6ShaderTools_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Qt6Base_jll"]
git-tree-sha1 = "9eca9fc3fe515d619ce004c83c31ffd3f85c7ccf"
uuid = "ce943373-25bb-56aa-8eca-768745ed7b5a"
version = "6.8.2+1"

[[deps.Qt6Wayland_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Qt6Base_jll", "Qt6Declarative_jll"]
git-tree-sha1 = "2766344a35a1a5ec1147305c4b343055d7c22c90"
uuid = "e99dba38-086e-5de3-a5b1-6e4c66e897c3"
version = "6.8.2+0"

[[deps.QuadGK]]
deps = ["DataStructures", "LinearAlgebra"]
git-tree-sha1 = "9da16da70037ba9d701192e27befedefb91ec284"
uuid = "1fd47b50-473d-5c70-9696-f719f8f3bcdc"
version = "2.11.2"

    [deps.QuadGK.extensions]
    QuadGKEnzymeExt = "Enzyme"

    [deps.QuadGK.weakdeps]
    Enzyme = "7da242da-08ed-463a-9acd-ee780be4f1d9"

[[deps.REPL]]
deps = ["InteractiveUtils", "Markdown", "Sockets", "StyledStrings", "Unicode"]
uuid = "3fa0cd96-eef1-5676-8a61-b3b8758bbffb"
version = "1.11.0"

[[deps.Random]]
deps = ["SHA"]
uuid = "9a3f8284-a2c9-5f02-9a11-845980a1fd5c"
version = "1.11.0"

[[deps.Ratios]]
deps = ["Requires"]
git-tree-sha1 = "1342a47bf3260ee108163042310d26f2be5ec90b"
uuid = "c84ed2f1-dad5-54f0-aa8e-dbefe2724439"
version = "0.4.5"
weakdeps = ["FixedPointNumbers"]

    [deps.Ratios.extensions]
    RatiosFixedPointNumbersExt = "FixedPointNumbers"

[[deps.RecipesBase]]
deps = ["PrecompileTools"]
git-tree-sha1 = "5c3d09cc4f31f5fc6af001c250bf1278733100ff"
uuid = "3cdcf5f2-1ef4-517c-9805-6587b60abb01"
version = "1.3.4"

[[deps.RecipesPipeline]]
deps = ["Dates", "NaNMath", "PlotUtils", "PrecompileTools", "RecipesBase"]
git-tree-sha1 = "45cf9fd0ca5839d06ef333c8201714e888486342"
uuid = "01d81517-befc-4cb6-b9ec-a95719d0359c"
version = "0.6.12"

[[deps.RecursiveArrayTools]]
deps = ["Adapt", "ArrayInterface", "DocStringExtensions", "GPUArraysCore", "LinearAlgebra", "RecipesBase", "StaticArraysCore", "Statistics", "SymbolicIndexingInterface"]
git-tree-sha1 = "96bef5b9ac123fff1b379acf0303cf914aaabdfd"
uuid = "731186ca-8d62-57ce-b412-fbd966d074cd"
version = "3.37.1"

    [deps.RecursiveArrayTools.extensions]
    RecursiveArrayToolsFastBroadcastExt = "FastBroadcast"
    RecursiveArrayToolsForwardDiffExt = "ForwardDiff"
    RecursiveArrayToolsKernelAbstractionsExt = "KernelAbstractions"
    RecursiveArrayToolsMeasurementsExt = "Measurements"
    RecursiveArrayToolsMonteCarloMeasurementsExt = "MonteCarloMeasurements"
    RecursiveArrayToolsReverseDiffExt = ["ReverseDiff", "Zygote"]
    RecursiveArrayToolsSparseArraysExt = ["SparseArrays"]
    RecursiveArrayToolsStructArraysExt = "StructArrays"
    RecursiveArrayToolsTablesExt = ["Tables"]
    RecursiveArrayToolsTrackerExt = "Tracker"
    RecursiveArrayToolsZygoteExt = "Zygote"

    [deps.RecursiveArrayTools.weakdeps]
    FastBroadcast = "7034ab61-46d4-4ed7-9d0f-46aef9175898"
    ForwardDiff = "f6369f11-7733-5829-9624-2563aa707210"
    KernelAbstractions = "63c18a36-062a-441e-b654-da1e3ab1ce7c"
    Measurements = "eff96d63-e80a-5855-80a2-b1b0885c5ab7"
    MonteCarloMeasurements = "0987c9cc-fe09-11e8-30f0-b96dd679fdca"
    ReverseDiff = "37e2e3b7-166d-5795-8a7a-e32c996b4267"
    SparseArrays = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"
    StructArrays = "09ab397b-f2b6-538f-b94a-2f83cf4a842a"
    Tables = "bd369af6-aec1-5ad0-b16a-f7cc5008161c"
    Tracker = "9f7883ad-71c0-57eb-9f7f-b5c9e6d3789c"
    Zygote = "e88e6eb3-aa80-5325-afca-941959d7151f"

[[deps.Reexport]]
git-tree-sha1 = "45e428421666073eab6f2da5c9d310d99bb12f9b"
uuid = "189a3867-3050-52da-a836-e630ba90ab69"
version = "1.2.2"

[[deps.RelocatableFolders]]
deps = ["SHA", "Scratch"]
git-tree-sha1 = "ffdaf70d81cf6ff22c2b6e733c900c3321cab864"
uuid = "05181044-ff0b-4ac5-8273-598c1e38db00"
version = "1.0.1"

[[deps.Requires]]
deps = ["UUIDs"]
git-tree-sha1 = "62389eeff14780bfe55195b7204c0d8738436d64"
uuid = "ae029012-a4dd-5104-9daa-d747884805df"
version = "1.3.1"

[[deps.Rmath]]
deps = ["Random", "Rmath_jll"]
git-tree-sha1 = "852bd0f55565a9e973fcfee83a84413270224dc4"
uuid = "79098fc4-a85e-5d69-aa6a-4863f24498fa"
version = "0.8.0"

[[deps.Rmath_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "58cdd8fb2201a6267e1db87ff148dd6c1dbd8ad8"
uuid = "f50d1b31-88e8-58de-be2c-1cc44531875f"
version = "0.5.1+0"

[[deps.RuntimeGeneratedFunctions]]
deps = ["ExprTools", "SHA", "Serialization"]
git-tree-sha1 = "86a8a8b783481e1ea6b9c91dd949cb32191f8ab4"
uuid = "7e49a35a-f44a-4d26-94aa-eba1b4ca6b47"
version = "0.5.15"

[[deps.SHA]]
uuid = "ea8e919c-243c-51af-8825-aaa63cd721ce"
version = "0.7.0"

[[deps.SciMLBase]]
deps = ["ADTypes", "Accessors", "Adapt", "ArrayInterface", "CommonSolve", "ConstructionBase", "Distributed", "DocStringExtensions", "EnumX", "FunctionWrappersWrappers", "IteratorInterfaceExtensions", "LinearAlgebra", "Logging", "Markdown", "Moshi", "PreallocationTools", "PrecompileTools", "Preferences", "Printf", "RecipesBase", "RecursiveArrayTools", "Reexport", "RuntimeGeneratedFunctions", "SciMLOperators", "SciMLStructures", "StaticArraysCore", "Statistics", "SymbolicIndexingInterface"]
git-tree-sha1 = "3796862d75d9c5c5542bde5bf52ea932320c88f4"
uuid = "0bca4576-84f4-4d90-8ffe-ffa030f20462"
version = "2.116.3"

    [deps.SciMLBase.extensions]
    SciMLBaseChainRulesCoreExt = "ChainRulesCore"
    SciMLBaseDistributionsExt = "Distributions"
    SciMLBaseForwardDiffExt = "ForwardDiff"
    SciMLBaseMLStyleExt = "MLStyle"
    SciMLBaseMakieExt = "Makie"
    SciMLBaseMeasurementsExt = "Measurements"
    SciMLBaseMonteCarloMeasurementsExt = "MonteCarloMeasurements"
    SciMLBaseMooncakeExt = "Mooncake"
    SciMLBasePartialFunctionsExt = "PartialFunctions"
    SciMLBasePyCallExt = "PyCall"
    SciMLBasePythonCallExt = "PythonCall"
    SciMLBaseRCallExt = "RCall"
    SciMLBaseReverseDiffExt = "ReverseDiff"
    SciMLBaseTrackerExt = "Tracker"
    SciMLBaseZygoteExt = ["Zygote", "ChainRulesCore"]

    [deps.SciMLBase.weakdeps]
    ChainRules = "082447d4-558c-5d27-93f4-14fc19e9eca2"
    ChainRulesCore = "d360d2e6-b24c-11e9-a2a3-2a2ae2dbcce4"
    Distributions = "31c24e10-a181-5473-b8eb-7969acd0382f"
    ForwardDiff = "f6369f11-7733-5829-9624-2563aa707210"
    MLStyle = "d8e11817-5142-5d16-987a-aa16d5891078"
    Makie = "ee78f7c6-11fb-53f2-987a-cfe4a2b5a57a"
    Measurements = "eff96d63-e80a-5855-80a2-b1b0885c5ab7"
    MonteCarloMeasurements = "0987c9cc-fe09-11e8-30f0-b96dd679fdca"
    Mooncake = "da2b9cff-9c12-43a0-ae48-6db2b0edb7d6"
    PartialFunctions = "570af359-4316-4cb7-8c74-252c00c2016b"
    PyCall = "438e738f-606a-5dbb-bf0a-cddfbfd45ab0"
    PythonCall = "6099a3de-0909-46bc-b1f4-468b9a2dfc0d"
    RCall = "6f49c342-dc21-5d91-9882-a32aef131414"
    ReverseDiff = "37e2e3b7-166d-5795-8a7a-e32c996b4267"
    Tracker = "9f7883ad-71c0-57eb-9f7f-b5c9e6d3789c"
    Zygote = "e88e6eb3-aa80-5325-afca-941959d7151f"

[[deps.SciMLOperators]]
deps = ["Accessors", "ArrayInterface", "DocStringExtensions", "LinearAlgebra", "MacroTools"]
git-tree-sha1 = "753026a73e1bee963239016a162db8dc1935a153"
uuid = "c0aeaf25-5076-4817-a8d5-81caf7dfa961"
version = "1.7.1"
weakdeps = ["SparseArrays", "StaticArraysCore"]

    [deps.SciMLOperators.extensions]
    SciMLOperatorsSparseArraysExt = "SparseArrays"
    SciMLOperatorsStaticArraysCoreExt = "StaticArraysCore"

[[deps.SciMLPublic]]
git-tree-sha1 = "ed647f161e8b3f2973f24979ec074e8d084f1bee"
uuid = "431bcebd-1456-4ced-9d72-93c2757fff0b"
version = "1.0.0"

[[deps.SciMLStructures]]
deps = ["ArrayInterface"]
git-tree-sha1 = "566c4ed301ccb2a44cbd5a27da5f885e0ed1d5df"
uuid = "53ae85a6-f571-4167-b2af-e1d143709226"
version = "1.7.0"

[[deps.Scratch]]
deps = ["Dates"]
git-tree-sha1 = "3bac05bc7e74a75fd9cba4295cde4045d9fe2386"
uuid = "6c6a2e73-6563-6170-7368-637461726353"
version = "1.2.1"

[[deps.SentinelArrays]]
deps = ["Dates", "Random"]
git-tree-sha1 = "712fb0231ee6f9120e005ccd56297abbc053e7e0"
uuid = "91c51154-3ec4-41a3-a24f-3f23e20d615c"
version = "1.4.8"

[[deps.Serialization]]
uuid = "9e88b42a-f829-5b0c-bbe9-9e923198166b"
version = "1.11.0"

[[deps.Setfield]]
deps = ["ConstructionBase", "Future", "MacroTools", "StaticArraysCore"]
git-tree-sha1 = "c5391c6ace3bc430ca630251d02ea9687169ca68"
uuid = "efcf1570-3423-57d1-acb7-fd33fddbac46"
version = "1.1.2"

[[deps.SharedArrays]]
deps = ["Distributed", "Mmap", "Random", "Serialization"]
uuid = "1a1011a3-84de-559e-8e89-a11a2f7dc383"
version = "1.11.0"

[[deps.Showoff]]
deps = ["Dates", "Grisu"]
git-tree-sha1 = "91eddf657aca81df9ae6ceb20b959ae5653ad1de"
uuid = "992d4aef-0814-514b-bc4d-f2e9a6c4116f"
version = "1.0.3"

[[deps.SimpleBufferStream]]
git-tree-sha1 = "f305871d2f381d21527c770d4788c06c097c9bc1"
uuid = "777ac1f9-54b0-4bf8-805c-2214025038e7"
version = "1.2.0"

[[deps.Sockets]]
uuid = "6462fe0b-24de-5631-8697-dd941f90decc"
version = "1.11.0"

[[deps.SortingAlgorithms]]
deps = ["DataStructures"]
git-tree-sha1 = "66e0a8e672a0bdfca2c3f5937efb8538b9ddc085"
uuid = "a2af1166-a08f-5f64-846c-94a0d3cef48c"
version = "1.2.1"

[[deps.SparseArrays]]
deps = ["Libdl", "LinearAlgebra", "Random", "Serialization", "SuiteSparse_jll"]
uuid = "2f01184e-e22b-5df5-ae63-d93ebab69eaf"
version = "1.11.0"

[[deps.SpecialFunctions]]
deps = ["IrrationalConstants", "LogExpFunctions", "OpenLibm_jll", "OpenSpecFun_jll"]
git-tree-sha1 = "41852b8679f78c8d8961eeadc8f62cef861a52e3"
uuid = "276daf66-3868-5448-9aa4-cd146d93841b"
version = "2.5.1"
weakdeps = ["ChainRulesCore"]

    [deps.SpecialFunctions.extensions]
    SpecialFunctionsChainRulesCoreExt = "ChainRulesCore"

[[deps.StableRNGs]]
deps = ["Random"]
git-tree-sha1 = "95af145932c2ed859b63329952ce8d633719f091"
uuid = "860ef19b-820b-49d6-a774-d7a799459cd3"
version = "1.0.3"

[[deps.StaticArrays]]
deps = ["LinearAlgebra", "PrecompileTools", "Random", "StaticArraysCore"]
git-tree-sha1 = "b8693004b385c842357406e3af647701fe783f98"
uuid = "90137ffa-7385-5640-81b9-e52037218182"
version = "1.9.15"
weakdeps = ["ChainRulesCore", "Statistics"]

    [deps.StaticArrays.extensions]
    StaticArraysChainRulesCoreExt = "ChainRulesCore"
    StaticArraysStatisticsExt = "Statistics"

[[deps.StaticArraysCore]]
git-tree-sha1 = "192954ef1208c7019899fbf8049e717f92959682"
uuid = "1e83bf80-4336-4d27-bf5d-d5a4f845583c"
version = "1.4.3"

[[deps.Statistics]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "ae3bb1eb3bba077cd276bc5cfc337cc65c3075c0"
uuid = "10745b16-79ce-11e8-11f9-7d13ad32a3b2"
version = "1.11.1"
weakdeps = ["SparseArrays"]

    [deps.Statistics.extensions]
    SparseArraysExt = ["SparseArrays"]

[[deps.StatsAPI]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "1ff449ad350c9c4cbc756624d6f8a8c3ef56d3ed"
uuid = "82ae8749-77ed-4fe6-ae5f-f523153014b0"
version = "1.7.0"

[[deps.StatsBase]]
deps = ["AliasTables", "DataAPI", "DataStructures", "LinearAlgebra", "LogExpFunctions", "Missings", "Printf", "Random", "SortingAlgorithms", "SparseArrays", "Statistics", "StatsAPI"]
git-tree-sha1 = "b81c5035922cc89c2d9523afc6c54be512411466"
uuid = "2913bbd2-ae8a-5f71-8c99-4fb6c76f3a91"
version = "0.34.5"

[[deps.StatsFuns]]
deps = ["HypergeometricFunctions", "IrrationalConstants", "LogExpFunctions", "Reexport", "Rmath", "SpecialFunctions"]
git-tree-sha1 = "8e45cecc66f3b42633b8ce14d431e8e57a3e242e"
uuid = "4c63d2b9-4356-54db-8cca-17b64c39e42c"
version = "1.5.0"
weakdeps = ["ChainRulesCore", "InverseFunctions"]

    [deps.StatsFuns.extensions]
    StatsFunsChainRulesCoreExt = "ChainRulesCore"
    StatsFunsInverseFunctionsExt = "InverseFunctions"

[[deps.StringManipulation]]
deps = ["PrecompileTools"]
git-tree-sha1 = "725421ae8e530ec29bcbdddbe91ff8053421d023"
uuid = "892a3eda-7b42-436c-8928-eab12a02cf0e"
version = "0.4.1"

[[deps.StyledStrings]]
uuid = "f489334b-da3d-4c2e-b8f0-e476e12c162b"
version = "1.11.0"

[[deps.SuiteSparse]]
deps = ["Libdl", "LinearAlgebra", "Serialization", "SparseArrays"]
uuid = "4607b0f0-06f3-5cda-b6b1-a6196a1729e9"

[[deps.SuiteSparse_jll]]
deps = ["Artifacts", "Libdl", "libblastrampoline_jll"]
uuid = "bea87d4a-7f5b-5778-9afe-8cc45184846c"
version = "7.7.0+0"

[[deps.SymbolicIndexingInterface]]
deps = ["Accessors", "ArrayInterface", "RuntimeGeneratedFunctions", "StaticArraysCore"]
git-tree-sha1 = "93104ca226670c0cb92ba8bc6998852ad55a2d4c"
uuid = "2efcf032-c050-4f8e-a9bb-153293bab1f5"
version = "0.3.43"
weakdeps = ["PrettyTables"]

    [deps.SymbolicIndexingInterface.extensions]
    SymbolicIndexingInterfacePrettyTablesExt = "PrettyTables"

[[deps.SymbolicLimits]]
deps = ["SymbolicUtils"]
git-tree-sha1 = "fabf4650afe966a2ba646cabd924c3fd43577fc3"
uuid = "19f23fe9-fdab-4a78-91af-e7b7767979c3"
version = "0.2.2"

[[deps.SymbolicUtils]]
deps = ["AbstractTrees", "ArrayInterface", "Bijections", "ChainRulesCore", "Combinatorics", "ConstructionBase", "DataStructures", "DocStringExtensions", "DynamicPolynomials", "ExproniconLite", "LinearAlgebra", "MultivariatePolynomials", "NaNMath", "Setfield", "SparseArrays", "SpecialFunctions", "StaticArrays", "SymbolicIndexingInterface", "TaskLocalValues", "TermInterface", "TimerOutputs", "Unityper"]
git-tree-sha1 = "a85b4262a55dbd1af39bb6facf621d79ca6a322d"
uuid = "d1185830-fcd6-423d-90d6-eec64667417b"
version = "3.32.0"

    [deps.SymbolicUtils.extensions]
    SymbolicUtilsLabelledArraysExt = "LabelledArrays"
    SymbolicUtilsReverseDiffExt = "ReverseDiff"

    [deps.SymbolicUtils.weakdeps]
    LabelledArrays = "2ee39098-c373-598a-b85f-a56591580800"
    ReverseDiff = "37e2e3b7-166d-5795-8a7a-e32c996b4267"

[[deps.Symbolics]]
deps = ["ADTypes", "ArrayInterface", "Bijections", "CommonWorldInvalidations", "ConstructionBase", "DataStructures", "DiffRules", "Distributions", "DocStringExtensions", "DomainSets", "DynamicPolynomials", "LaTeXStrings", "Latexify", "Libdl", "LinearAlgebra", "LogExpFunctions", "MacroTools", "Markdown", "NaNMath", "OffsetArrays", "PrecompileTools", "Primes", "RecipesBase", "Reexport", "RuntimeGeneratedFunctions", "SciMLBase", "SciMLPublic", "Setfield", "SparseArrays", "SpecialFunctions", "StaticArraysCore", "SymbolicIndexingInterface", "SymbolicLimits", "SymbolicUtils", "TermInterface"]
git-tree-sha1 = "91392e4664e82b3aa026086e35736047625f2a3f"
uuid = "0c5d862f-8b57-4792-8d23-62f2024744c7"
version = "6.54.0"

    [deps.Symbolics.extensions]
    SymbolicsD3TreesExt = "D3Trees"
    SymbolicsForwardDiffExt = "ForwardDiff"
    SymbolicsGroebnerExt = "Groebner"
    SymbolicsLuxExt = "Lux"
    SymbolicsNemoExt = "Nemo"
    SymbolicsPreallocationToolsExt = ["PreallocationTools", "ForwardDiff"]
    SymbolicsSymPyExt = "SymPy"
    SymbolicsSymPyPythonCallExt = "SymPyPythonCall"

    [deps.Symbolics.weakdeps]
    D3Trees = "e3df1716-f71e-5df9-9e2d-98e193103c45"
    ForwardDiff = "f6369f11-7733-5829-9624-2563aa707210"
    Groebner = "0b43b601-686d-58a3-8a1c-6623616c7cd4"
    Lux = "b2108857-7c20-44ae-9111-449ecde12c47"
    Nemo = "2edaba10-b0f1-5616-af89-8c11ac63239a"
    PreallocationTools = "d236fae5-4411-538c-8e31-a6e3d9e00b46"
    SymPy = "24249f21-da20-56a4-8eb1-6a02cf4ae2e6"
    SymPyPythonCall = "bc8888f7-b21e-4b7c-a06a-5d9c9496438c"

[[deps.TOML]]
deps = ["Dates"]
uuid = "fa267f1f-6049-4f14-aa54-33bafae1ed76"
version = "1.0.3"

[[deps.TableTraits]]
deps = ["IteratorInterfaceExtensions"]
git-tree-sha1 = "c06b2f539df1c6efa794486abfb6ed2022561a39"
uuid = "3783bdb8-4a98-5b6b-af9a-565f29a5fe9c"
version = "1.0.1"

[[deps.Tables]]
deps = ["DataAPI", "DataValueInterfaces", "IteratorInterfaceExtensions", "OrderedCollections", "TableTraits"]
git-tree-sha1 = "f2c1efbc8f3a609aadf318094f8fc5204bdaf344"
uuid = "bd369af6-aec1-5ad0-b16a-f7cc5008161c"
version = "1.12.1"

[[deps.Tar]]
deps = ["ArgTools", "SHA"]
uuid = "a4e569a6-e804-4fa4-b0f3-eef7a1d5b13e"
version = "1.10.0"

[[deps.TaskLocalValues]]
git-tree-sha1 = "67e469338d9ce74fc578f7db1736a74d93a49eb8"
uuid = "ed4db957-447d-4319-bfb6-7fa9ae7ecf34"
version = "0.1.3"

[[deps.TensorCore]]
deps = ["LinearAlgebra"]
git-tree-sha1 = "1feb45f88d133a655e001435632f019a9a1bcdb6"
uuid = "62fd8b95-f654-4bbd-a8a5-9c27f68ccd50"
version = "0.1.1"

[[deps.TermInterface]]
git-tree-sha1 = "d673e0aca9e46a2f63720201f55cc7b3e7169b16"
uuid = "8ea1fca8-c5ef-4a55-8b96-4e9afe9c9a3c"
version = "2.0.0"

[[deps.Test]]
deps = ["InteractiveUtils", "Logging", "Random", "Serialization"]
uuid = "8dfed614-e22c-5e08-85e1-65c5234f0b40"
version = "1.11.0"

[[deps.TimerOutputs]]
deps = ["ExprTools", "Printf"]
git-tree-sha1 = "3748bd928e68c7c346b52125cf41fff0de6937d0"
uuid = "a759f4b9-e2f1-59dc-863e-4aeb61b1ea8f"
version = "0.5.29"

    [deps.TimerOutputs.extensions]
    FlameGraphsExt = "FlameGraphs"

    [deps.TimerOutputs.weakdeps]
    FlameGraphs = "08572546-2f56-4bcf-ba4e-bab62c3a3f89"

[[deps.TranscodingStreams]]
git-tree-sha1 = "0c45878dcfdcfa8480052b6ab162cdd138781742"
uuid = "3bb67fe8-82b1-5028-8e26-92a6c54297fa"
version = "0.11.3"

[[deps.Tricks]]
git-tree-sha1 = "372b90fe551c019541fafc6ff034199dc19c8436"
uuid = "410a4b4d-49e4-4fbc-ab6d-cb71b17b3775"
version = "0.1.12"

[[deps.URIs]]
git-tree-sha1 = "cbbebadbcc76c5ca1cc4b4f3b0614b3e603b5000"
uuid = "5c2747f8-b7ea-4ff2-ba2e-563bfd36b1d4"
version = "1.5.2"

[[deps.UUIDs]]
deps = ["Random", "SHA"]
uuid = "cf7118a7-6976-5b1a-9a39-7adc72f591a4"
version = "1.11.0"

[[deps.Unicode]]
uuid = "4ec0a83e-493e-50e2-b9ac-8f72acf5a8f5"
version = "1.11.0"

[[deps.UnicodeFun]]
deps = ["REPL"]
git-tree-sha1 = "53915e50200959667e78a92a418594b428dffddf"
uuid = "1cfade01-22cf-5700-b092-accc4b62d6e1"
version = "0.4.1"

[[deps.Unitful]]
deps = ["Dates", "LinearAlgebra", "Random"]
git-tree-sha1 = "d62610ec45e4efeabf7032d67de2ffdea8344bed"
uuid = "1986cc42-f94f-5a68-af5c-568840ba703d"
version = "1.22.1"
weakdeps = ["ConstructionBase", "InverseFunctions"]

    [deps.Unitful.extensions]
    ConstructionBaseUnitfulExt = "ConstructionBase"
    InverseFunctionsUnitfulExt = "InverseFunctions"

[[deps.UnitfulLatexify]]
deps = ["LaTeXStrings", "Latexify", "Unitful"]
git-tree-sha1 = "975c354fcd5f7e1ddcc1f1a23e6e091d99e99bc8"
uuid = "45397f5d-5981-4c77-b2b3-fc36d6e9b728"
version = "1.6.4"

[[deps.Unityper]]
deps = ["ConstructionBase"]
git-tree-sha1 = "25008b734a03736c41e2a7dc314ecb95bd6bbdb0"
uuid = "a7c27f48-0311-42f6-a7f8-2c11e75eb415"
version = "0.1.6"

[[deps.Unzip]]
git-tree-sha1 = "ca0969166a028236229f63514992fc073799bb78"
uuid = "41fe7b60-77ed-43a1-b4f0-825fd5a5650d"
version = "0.2.0"

[[deps.Vulkan_Loader_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Wayland_jll", "Xorg_libX11_jll", "Xorg_libXrandr_jll", "xkbcommon_jll"]
git-tree-sha1 = "2f0486047a07670caad3a81a075d2e518acc5c59"
uuid = "a44049a8-05dd-5a78-86c9-5fde0876e88c"
version = "1.3.243+0"

[[deps.Wayland_jll]]
deps = ["Artifacts", "EpollShim_jll", "Expat_jll", "JLLWrappers", "Libdl", "Libffi_jll", "Pkg", "XML2_jll"]
git-tree-sha1 = "85c7811eddec9e7f22615371c3cc81a504c508ee"
uuid = "a2964d1f-97da-50d4-b82a-358c7fce9d89"
version = "1.21.0+2"

[[deps.Wayland_protocols_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "5db3e9d307d32baba7067b13fc7b5aa6edd4a19a"
uuid = "2381bf8a-dfd0-557d-9999-79630e7b1b91"
version = "1.36.0+0"

[[deps.WeakRefStrings]]
deps = ["DataAPI", "InlineStrings", "Parsers"]
git-tree-sha1 = "b1be2855ed9ed8eac54e5caff2afcdb442d52c23"
uuid = "ea10d353-3f73-51f8-a26c-33c1cb351aa5"
version = "1.4.2"

[[deps.WoodburyMatrices]]
deps = ["LinearAlgebra", "SparseArrays"]
git-tree-sha1 = "c1a7aa6219628fcd757dede0ca95e245c5cd9511"
uuid = "efce3f68-66dc-5838-9240-27a6d6f5f9b6"
version = "1.0.0"

[[deps.WorkerUtilities]]
git-tree-sha1 = "cd1659ba0d57b71a464a29e64dbc67cfe83d54e7"
uuid = "76eceee3-57b5-4d4a-8e66-0e911cebbf60"
version = "1.6.1"

[[deps.XML2_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Libiconv_jll", "Zlib_jll"]
git-tree-sha1 = "b8b243e47228b4a3877f1dd6aee0c5d56db7fcf4"
uuid = "02c8fc9c-b97f-50b9-bbe4-9be30ff0a78a"
version = "2.13.6+1"

[[deps.XZ_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "fee71455b0aaa3440dfdd54a9a36ccef829be7d4"
uuid = "ffd25f8a-64ca-5728-b0f7-c24cf3aae800"
version = "5.8.1+0"

[[deps.Xorg_libICE_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "a3ea76ee3f4facd7a64684f9af25310825ee3668"
uuid = "f67eecfb-183a-506d-b269-f58e52b52d7c"
version = "1.1.2+0"

[[deps.Xorg_libSM_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libICE_jll"]
git-tree-sha1 = "9c7ad99c629a44f81e7799eb05ec2746abb5d588"
uuid = "c834827a-8449-5923-a945-d239c165b7dd"
version = "1.2.6+0"

[[deps.Xorg_libX11_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libxcb_jll", "Xorg_xtrans_jll"]
git-tree-sha1 = "b5899b25d17bf1889d25906fb9deed5da0c15b3b"
uuid = "4f6342f7-b3d2-589e-9d20-edeb45f2b2bc"
version = "1.8.12+0"

[[deps.Xorg_libXau_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "aa1261ebbac3ccc8d16558ae6799524c450ed16b"
uuid = "0c0b7dd1-d40b-584c-a123-a41640f87eec"
version = "1.0.13+0"

[[deps.Xorg_libXcursor_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libXfixes_jll", "Xorg_libXrender_jll"]
git-tree-sha1 = "6c74ca84bbabc18c4547014765d194ff0b4dc9da"
uuid = "935fb764-8cf2-53bf-bb30-45bb1f8bf724"
version = "1.2.4+0"

[[deps.Xorg_libXdmcp_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "52858d64353db33a56e13c341d7bf44cd0d7b309"
uuid = "a3789734-cfe1-5b06-b2d0-1dd0d9d62d05"
version = "1.1.6+0"

[[deps.Xorg_libXext_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll"]
git-tree-sha1 = "a4c0ee07ad36bf8bbce1c3bb52d21fb1e0b987fb"
uuid = "1082639a-0dae-5f34-9b06-72781eeb8cb3"
version = "1.3.7+0"

[[deps.Xorg_libXfixes_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll"]
git-tree-sha1 = "9caba99d38404b285db8801d5c45ef4f4f425a6d"
uuid = "d091e8ba-531a-589c-9de9-94069b037ed8"
version = "6.0.1+0"

[[deps.Xorg_libXi_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libXext_jll", "Xorg_libXfixes_jll"]
git-tree-sha1 = "a376af5c7ae60d29825164db40787f15c80c7c54"
uuid = "a51aa0fd-4e3c-5386-b890-e753decda492"
version = "1.8.3+0"

[[deps.Xorg_libXinerama_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libXext_jll"]
git-tree-sha1 = "a5bc75478d323358a90dc36766f3c99ba7feb024"
uuid = "d1454406-59df-5ea1-beac-c340f2130bc3"
version = "1.1.6+0"

[[deps.Xorg_libXrandr_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libXext_jll", "Xorg_libXrender_jll"]
git-tree-sha1 = "aff463c82a773cb86061bce8d53a0d976854923e"
uuid = "ec84b674-ba8e-5d96-8ba1-2a689ba10484"
version = "1.5.5+0"

[[deps.Xorg_libXrender_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll"]
git-tree-sha1 = "7ed9347888fac59a618302ee38216dd0379c480d"
uuid = "ea2f1a96-1ddc-540d-b46f-429655e07cfa"
version = "0.9.12+0"

[[deps.Xorg_libxcb_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libXau_jll", "Xorg_libXdmcp_jll"]
git-tree-sha1 = "bfcaf7ec088eaba362093393fe11aa141fa15422"
uuid = "c7cfdc94-dc32-55de-ac96-5a1b8d977c5b"
version = "1.17.1+0"

[[deps.Xorg_libxkbfile_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libX11_jll"]
git-tree-sha1 = "e3150c7400c41e207012b41659591f083f3ef795"
uuid = "cc61e674-0454-545c-8b26-ed2c68acab7a"
version = "1.1.3+0"

[[deps.Xorg_xcb_util_cursor_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_xcb_util_image_jll", "Xorg_xcb_util_jll", "Xorg_xcb_util_renderutil_jll"]
git-tree-sha1 = "04341cb870f29dcd5e39055f895c39d016e18ccd"
uuid = "e920d4aa-a673-5f3a-b3d7-f755a4d47c43"
version = "0.1.4+0"

[[deps.Xorg_xcb_util_image_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg", "Xorg_xcb_util_jll"]
git-tree-sha1 = "0fab0a40349ba1cba2c1da699243396ff8e94b97"
uuid = "12413925-8142-5f55-bb0e-6d7ca50bb09b"
version = "0.4.0+1"

[[deps.Xorg_xcb_util_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg", "Xorg_libxcb_jll"]
git-tree-sha1 = "e7fd7b2881fa2eaa72717420894d3938177862d1"
uuid = "2def613f-5ad1-5310-b15b-b15d46f528f5"
version = "0.4.0+1"

[[deps.Xorg_xcb_util_keysyms_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg", "Xorg_xcb_util_jll"]
git-tree-sha1 = "d1151e2c45a544f32441a567d1690e701ec89b00"
uuid = "975044d2-76e6-5fbe-bf08-97ce7c6574c7"
version = "0.4.0+1"

[[deps.Xorg_xcb_util_renderutil_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg", "Xorg_xcb_util_jll"]
git-tree-sha1 = "dfd7a8f38d4613b6a575253b3174dd991ca6183e"
uuid = "0d47668e-0667-5a69-a72c-f761630bfb7e"
version = "0.3.9+1"

[[deps.Xorg_xcb_util_wm_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg", "Xorg_xcb_util_jll"]
git-tree-sha1 = "e78d10aab01a4a154142c5006ed44fd9e8e31b67"
uuid = "c22f9ab0-d5fe-5066-847c-f4bb1cd4e361"
version = "0.4.1+1"

[[deps.Xorg_xkbcomp_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_libxkbfile_jll"]
git-tree-sha1 = "801a858fc9fb90c11ffddee1801bb06a738bda9b"
uuid = "35661453-b289-5fab-8a00-3d9160c6a3a4"
version = "1.4.7+0"

[[deps.Xorg_xkeyboard_config_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Xorg_xkbcomp_jll"]
git-tree-sha1 = "00af7ebdc563c9217ecc67776d1bbf037dbcebf4"
uuid = "33bec58e-1273-512f-9401-5d533626f822"
version = "2.44.0+0"

[[deps.Xorg_xtrans_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "a63799ff68005991f9d9491b6e95bd3478d783cb"
uuid = "c5fb5394-a638-5e4d-96e5-b29de1b5cf10"
version = "1.6.0+0"

[[deps.Zlib_jll]]
deps = ["Libdl"]
uuid = "83775a58-1f1d-513f-b197-d71354ab007a"
version = "1.2.13+1"

[[deps.Zstd_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "446b23e73536f84e8037f5dce465e92275f6a308"
uuid = "3161d3a3-bdf6-5164-811a-617609db77b4"
version = "1.5.7+1"

[[deps.eudev_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg", "gperf_jll"]
git-tree-sha1 = "431b678a28ebb559d224c0b6b6d01afce87c51ba"
uuid = "35ca27e7-8b34-5b7f-bca9-bdc33f59eb06"
version = "3.2.9+0"

[[deps.fzf_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "b6a34e0e0960190ac2a4363a1bd003504772d631"
uuid = "214eeab7-80f7-51ab-84ad-2988db7cef09"
version = "0.61.1+0"

[[deps.gperf_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "3cad2cf2c8d80f1d17320652b3ea7778b30f473f"
uuid = "1a1c6b14-54f6-533d-8383-74cd7377aa70"
version = "3.3.0+0"

[[deps.libaom_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "522c1df09d05a71785765d19c9524661234738e9"
uuid = "a4ae2306-e953-59d6-aa16-d00cac43593b"
version = "3.11.0+0"

[[deps.libass_jll]]
deps = ["Artifacts", "Bzip2_jll", "FreeType2_jll", "FriBidi_jll", "HarfBuzz_jll", "JLLWrappers", "Libdl", "Zlib_jll"]
git-tree-sha1 = "e17c115d55c5fbb7e52ebedb427a0dca79d4484e"
uuid = "0ac62f75-1d6f-5e53-bd7c-93b484bb37c0"
version = "0.15.2+0"

[[deps.libblastrampoline_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "8e850b90-86db-534c-a0d3-1478176c7d93"
version = "5.11.0+0"

[[deps.libdecor_jll]]
deps = ["Artifacts", "Dbus_jll", "JLLWrappers", "Libdl", "Libglvnd_jll", "Pango_jll", "Wayland_jll", "xkbcommon_jll"]
git-tree-sha1 = "9bf7903af251d2050b467f76bdbe57ce541f7f4f"
uuid = "1183f4f0-6f2a-5f1a-908b-139f9cdfea6f"
version = "0.2.2+0"

[[deps.libevdev_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "141fe65dc3efabb0b1d5ba74e91f6ad26f84cc22"
uuid = "2db6ffa8-e38f-5e21-84af-90c45d0032cc"
version = "1.11.0+0"

[[deps.libfdk_aac_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl"]
git-tree-sha1 = "8a22cf860a7d27e4f3498a0fe0811a7957badb38"
uuid = "f638f0a6-7fb0-5443-88ba-1cc74229b280"
version = "2.0.3+0"

[[deps.libinput_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg", "eudev_jll", "libevdev_jll", "mtdev_jll"]
git-tree-sha1 = "ad50e5b90f222cfe78aa3d5183a20a12de1322ce"
uuid = "36db933b-70db-51c0-b978-0f229ee0e533"
version = "1.18.0+0"

[[deps.libpng_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Zlib_jll"]
git-tree-sha1 = "002748401f7b520273e2b506f61cab95d4701ccf"
uuid = "b53b4c65-9356-5827-b1ea-8c7a1a84506f"
version = "1.6.48+0"

[[deps.libvorbis_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Ogg_jll", "Pkg"]
git-tree-sha1 = "490376214c4721cdaca654041f635213c6165cb3"
uuid = "f27f6e37-5d2b-51aa-960f-b287f2bc3b7a"
version = "1.3.7+2"

[[deps.mtdev_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "814e154bdb7be91d78b6802843f76b6ece642f11"
uuid = "009596ad-96f7-51b1-9f1b-5ce2d5e8a71e"
version = "1.1.6+0"

[[deps.nghttp2_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "8e850ede-7688-5339-a07c-302acd2aaf8d"
version = "1.59.0+0"

[[deps.p7zip_jll]]
deps = ["Artifacts", "Libdl"]
uuid = "3f19e933-33d8-53b3-aaab-bd5110c3b7a0"
version = "17.4.0+2"

[[deps.x264_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "4fea590b89e6ec504593146bf8b988b2c00922b2"
uuid = "1270edf5-f2f9-52d2-97e9-ab00b5d0237a"
version = "2021.5.5+0"

[[deps.x265_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Pkg"]
git-tree-sha1 = "ee567a171cce03570d77ad3a43e90218e38937a9"
uuid = "dfaa095f-4041-5dcd-9319-2fabd8486b76"
version = "3.5.0+0"

[[deps.xkbcommon_jll]]
deps = ["Artifacts", "JLLWrappers", "Libdl", "Wayland_jll", "Wayland_protocols_jll", "Xorg_libxcb_jll", "Xorg_xkeyboard_config_jll"]
git-tree-sha1 = "c950ae0a3577aec97bfccf3381f66666bc416729"
uuid = "d8fb68d0-12a3-5cfd-a85a-d49703b185fd"
version = "1.8.1+0"
"""

# ╔═╡ Cell order:
# ╟─4b2244bd-a753-40d7-8624-4d7c4f1b22ff
# ╟─b7c4e6d7-ce14-4e7b-9093-7311ec23a904
# ╟─25c716cd-30bd-4fcd-a960-04e43190445e
# ╟─f6ec41de-519d-4772-ba82-5883ca3300b1
# ╟─1c92dde2-3cae-4a76-b9d2-a26b926bc1f6
# ╟─99806756-3c79-4f79-a203-20327a464828
# ╟─21fbec8c-a071-4e4f-8e1c-676dea341d76
# ╟─a0e9d367-2a06-4f94-ba29-2c3aed6e77d3
# ╟─67a2a5bb-68ca-4584-a0c3-c350a7c56526
# ╟─dfd7e904-214e-40e6-9b74-e51e3baccad9
# ╟─3c965b63-a34b-4f91-8033-42c46f6e1fec
# ╠═b9eb1aa4-f5b9-40ea-80fb-c4bef6bd3ee0
# ╠═0dd0bbf8-f304-42b6-b03f-6556d59ffe91
# ╟─a30a8255-d496-45a1-9d54-fef83ace5984
# ╟─0f1e49ce-2707-4dcc-81bc-0770ef31985f
# ╠═1bb34399-7bec-4eb8-86ee-42e3057417aa
# ╠═cc20f5dd-1957-48b8-9cd5-a290fa38c31c
# ╟─b148e3f1-45fd-4ce9-97d5-230bedb0cc4d
# ╟─03c2e8b9-3a2a-4b6f-b6d5-b0c6f61676c3
# ╟─d3f3e2c9-e47b-45e4-9296-437a24ee6645
# ╟─bd66af77-2d77-4262-8ead-a9901bb0970b
# ╟─9016fdac-a042-4d21-8a59-0c547229f42a
# ╠═8b7f9510-39db-41cc-a16b-4871328382b6
# ╟─2bf33eab-04db-457c-898a-1eabd61ff958
# ╟─cd79abe8-0e29-4fe9-bb5e-0be9334973c3
# ╟─e34c1805-970f-4677-a1ff-af2c695c1427
# ╟─1eff0e6c-3cde-4600-a669-f7a87e0b15c7
# ╟─230c85e3-82ac-4456-bf7a-32bd0eacf3ea
# ╟─4ce8e7ac-4c55-4ab5-be59-3a9bfe71a3f0
# ╠═226d2944-b916-4c12-b568-547889296ed7
# ╠═363d8679-1efb-4115-be4d-709ea7eeff5e
# ╠═6a84ccab-93bd-4e4a-9ddc-fd9644d69e9e
# ╠═99463415-4446-440b-a08c-849298173968
# ╟─549a7189-f1b0-4bca-a5f9-87aef04ecdb5
# ╠═b6859bbe-f71f-463a-a490-68842f9d2e1f
# ╠═06669cec-1ee8-4004-8adf-3fcef15ed3ab
# ╠═bbac0054-6f02-4ff7-b4c5-0844876c634f
# ╟─e209a77f-b878-445f-ab3a-16ffb7d5dd3c
# ╠═086c15ae-2a39-4294-baef-37d7e3369213
# ╠═ed8552a2-2398-4737-9d4a-8790183c2dd5
# ╠═a670db8f-2169-49f2-a6b9-f14243e3b1ef
# ╟─84544ddd-df13-4505-9084-b819aeaf4bab
# ╠═577a07eb-ac49-44fb-bbc0-f950f41287b6
# ╠═7623e7dc-6c0c-476e-a44a-796542b3a5bd
# ╠═766e54c0-bc0b-411c-a5c4-f3af12103e2c
# ╟─35f1618a-bfe0-4402-86a5-c56a616ef673
# ╠═992b9c3f-ad40-4e37-8f31-e1e78c1d9f22
# ╟─085c4d64-7b42-4b45-aa09-940960e15b64
# ╟─cbf6839d-ed5f-4cf5-9777-ecf4cbe39048
# ╟─4f060e0e-466c-4522-a70c-48ff6a79329e
# ╟─1fa2a51c-2d8f-4554-bdb1-44a50f659d0b
# ╟─5c894928-69fc-4809-be74-353d5c5d694a
# ╠═9c160f36-189c-4cf1-881e-2f812a09570e
# ╠═0fb403b1-369c-43e3-bfec-7acfd590d16a
# ╠═f521ced9-f5ee-4c26-b3ad-e2b873a10e2e
# ╟─96957ce7-363b-49ff-94b6-47027a4850e8
# ╟─7cbf0889-c676-45d5-b1e0-af04d65e7093
# ╟─08890bb4-a1cc-442a-a9c4-e454eb9597e7
# ╠═a575139b-f0e0-4b05-a5d1-5cd88a44ea1d
# ╟─00000000-0000-0000-0000-000000000001
# ╟─00000000-0000-0000-0000-000000000002

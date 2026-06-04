# Project: Annealed SMC
# Purpose: Julia implementation of Annealed SMC algorithm
# Author:  Renny Doig, Liangliang Wang
# Date:    March 22, 2024


# Annealed sequential Monte Carlo algorithm
ASMC = function(K, Cov, algo_param, init, data, likelihood, prior, reference, verbose)
	# extract necessary information for initializing data structures
	dim_theta = length(rand(init))

	# check if annealing schedule has been provided
	param_names = String.(collect(keys(algo_param)))
	adapt_alpha = !any(param_names .== "alpha")
	logZ1 = 0

	# initialize storage for quantities stored over entire algorithm
	if adapt_alpha    
		alpha = Array{Float64}(undef, algo_param.array_init_size);
		logZ = Array{Float64}(undef, algo_param.array_init_size);        
		theta = Array{Float64}(undef, algo_param.array_init_size, K, dim_theta)
		W = Matrix{Float64}(undef, algo_param.array_init_size, K)

		alpha[1] = 0
	else
		alpha = algo_param.alpha
		R = length(alpha)
		logZ = Array{Float64}(undef, R);
		theta = Array{Float64}(undef, R, K, dim_theta)
		W = Matrix{Float64}(undef, R, K)
	end
	u = Array{Float64}(undef, K)
	not_last_iter = true

	# initialize particles and likelihood estimates
	if verbose
		print("Initializing particles ... ")
	end
	# Threads.@threads for k in 1:K
	for k in 1:K
		# initialize theta from the provided initializing function
		theta[1,k,:] = rand(init)

		# evaluate the penalized likelihood
		# u[k] = likelihood(data, theta[1,k,:]) + prior(theta[1,k,:]) - reference(theta[1,k,:])
	end
	if verbose
		println("Completed.")
	end


	# intitialize other variables
	
	# W = ones(K) / K    
	logw = [reference(theta[1,k,:]) - logpdf(init, theta[1,k,:]) for k in 1:K]
	r = 1;      
	logZ[1] =  logsum(logw) - log(K)

	logmax = maximum(logw)
	W[1,:] .= exp.(logw .- logmax) / sum(exp.(logw .- logmax))

	ESS = 1
	# alpha[1] = 0

	if verbose
			println("Sampling from ...")
	end
	while alpha[r] < 1
		if verbose
			println("\tIteration: ", r, "; Annealing parameter: ", alpha[r]);
		end
		r += 1;

		## check if we need to create a larger array
		if r > length(alpha) && adapt_alpha
			curr_size = length(alpha)
			temp = Vector{Float64}(undef, curr_size)
			# alpha
			temp .= alpha
			alpha = Array{Float64}(undef, curr_size + algo_param.array_init_size)
			alpha[1:curr_size] .= temp
			# logZ
			temp .= logZ
			logZ = Array{Float64}(undef, curr_size + algo_param.array_init_size)
			logZ[1:curr_size] .= temp

			# theta
			temp = Array{Float64}(undef, curr_size, K, dim_theta)
			temp .= theta
			theta = Array{Float64}(undef, curr_size + algo_param.array_init_size, K, dim_theta)
			theta[1:curr_size,:,:] .= temp

			# W
			temp = Matrix{Float64}(undef, curr_size, K)
			temp .= W
			W = Matrix{Float64}(undef, curr_size + algo_param.array_init_size, K)
			W[1:curr_size,:,:] .= temp
		end

		u = [likelihood(data, theta[r-1,k,:]) + prior(theta[r-1,k,:]) - reference(theta[r-1,k,:]) for k in 1:K]
		## ANNEALING PARAMETER UPDATE
		# find optimal alpha increment via bisection algorithm
		if adapt_alpha
			deltaAlpha = bisection(0, 1, W[r-1,:], u, algo_param.phi)
			alpha[r] = alpha[r-1] + deltaAlpha
		else
			deltaAlpha = alpha[r] - alpha[r-1]
		end

		# cap alpha at 1
		if alpha[r] > 1
			alpha[r] = 1;
			deltaAlpha = alpha[r] - alpha[r-1]     # 
			not_last_iter = false
		elseif !adapt_alpha && r==R
			not_last_iter = false
		end

		# reset acceptance storage
		accept_store = zeros(dim_theta)
		select_store = zeros(dim_theta)

		
		# update the unnormalized weights
		logw .+= u * deltaAlpha 
		
		## Update marginal likelihood estimate
		logZ[r] = logZ[r-1] + logsum(u*deltaAlpha .+ log.(W[r-1,:]))

		logmax = maximum(logw)
		W[r,:] = exp.(logw .- logmax) / sum(exp.(logw .- logmax))

		ESS = rESS(log.(W[r,:]))

		## PROPOSAL STEP
		# implement proposal kernel for each particle
		Threads.@threads for k in 1:K
			## Update theta via Metropolis-Hastings on randomly selected parameter
			# choose a parameter to update
			which_theta = rand(1:dim_theta)
			select_store[which_theta] += 1

			# propose new set of parameter values                
			Theta_star = copy(theta[r-1, k, :])
			Theta_star[which_theta] = rand(Normal(Theta_star[which_theta], Cov[which_theta]));

			# compute likelihood under the proposed value
			pY_star = likelihood(data, Theta_star) + prior(Theta_star) - reference(Theta_star)

			# compute MH ratio
			ratio = min(1, exp((pY_star - u[k])*alpha[r] + reference(Theta_star) - reference(theta[r-1,k,:])));

			# perform accept/reject step
			if rand(Uniform()) < ratio
				# u[k] = pY_star
				theta[r,k,:] .= Theta_star
				accept_store[which_theta] += 1
			else
				theta[r,k,:] .= theta[r-1,k,:]
			end
		end

		# resampling
		if ESS < algo_param.eps  && not_last_iter
			if verbose
				println("\t\tResampling with ESS=", ESS)
			end
			ancestors = systematic_resample(W[r,:])
			theta[r,:,:] .= theta[r,Int.(ancestors),:]               
			logZ1 += logsum(logw) - log(K)            
			W[r,:] .= fill(1.0 / K, K)
			logw .= zeros(K)
		end
	end
	
	if not_last_iter == false     # the last iteration
		logZ1 = logZ1 + logsum(logw) - log(K)
	end

	return (theta=theta, logZ=logZ, alpha=alpha, W=W, R=r, logZ1=logZ1)
end
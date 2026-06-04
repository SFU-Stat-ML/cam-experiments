# Project: Auxiliary-try Metropolis
# Purpose: Function for implementing Metropolis-Hastings
# Author:  Renny Doig
# Date:    January 3, 2024

function MH(runtime::Float64, data, target::Function, init::Function, seed::Integer)
	Random.seed!(seed)
	## 1. Algorithm settings
	# scaling coefficient for adaptive covariance
	adapt_scale = 2.38^2
	# learning rate
	learn_rate(n) = n^-0.6
	# number of iterations prior to adaptation
	n0 = 100

	## 2. Initialize variables
	# initialize chain from initialization function
	X0 = init()
	# dimension of the state space
	d = length(X0)

	# runtime for a single evaluation of the target distribution
	t0 = @elapsed target(data, X0)
	# set initial size of the storage array to be based on the expected number of evaluations per iteration
	init_size = curr_size = Int(ceil(runtime / t0))

	prop_var = 0.1*abs.(X0)
	prop_mean = X0

	# instantiate matrix of samples
	X = Matrix{Float64}(undef, init_size, d)
	X[1,:] = X0
	target_curr = target(data, X0)

	n = 2
	start_time = time()
	while time() - start_time < runtime
		X[n,:] = X[n-1,:]
		for i in 1:d
			y_star = X[n,:]
			y_star[i] = rand(Normal(X[n-1,i], sqrt(adapt_scale/d*prop_var[i])))
			target_star = target(data, y_star)
			ratio = min(1, exp(target_star - target_curr))
			if rand(Uniform()) < ratio
				X[n,i] = y_star[i]
				target_curr = target_star
			end
			if n > n0
				prop_var[i] += learn_rate(n) * ((X[n,i] - prop_mean[i])^2 - prop_var[i])
				if prop_var[i] <= 0
					println("Variance for coord $i is $(prop_var[i])")
				elseif isnan(prop_var[i])
					println("Coord $i is $(X[n,i]).")
				end
				# update proposal mean
				prop_mean[i] += learn_rate(n) * (X[n,i] - prop_mean[i])
			end
		end
		# check if we need to increase the size of our storage matrices
		if n == curr_size
			# println("Expanding")
			temp = Matrix{Float64}(undef, curr_size, d)
			temp .= X
			X = Matrix{Float64}(undef, curr_size + init_size, d)
			X[1:curr_size,:] .= temp

			curr_size += init_size
		end
		n += 1
	end
	X = X[1:(n-1),:]
	return (X=X, n_iters=n)
end
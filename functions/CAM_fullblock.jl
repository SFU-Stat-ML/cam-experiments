## Single-Chain Auxiliary-try Metropolis
# N: Number of iterations
# M: Number of candidates for RW and auxiliary proposals
# init: Function to generate an initial state vector
# Aux_sampler: Auxiliary sampler object
# VarZ: Vector of proposal variances for auxiliary variable
# data: Data and fixed parameters to be fed into target function
# target: Function to evaluate log-target distribution, takes arguments in the form of (data, X)
function ATM_F(runtime::Float64, M::Integer, init::Function, auxiliary_sampler, data, target::Function, seed::Integer)
	Random.seed!(seed)

	## Adaptation settings =======================================================
	# number of iterations prior to adaptation
	n0 = 100
	# scaling function for adaptation
	learn_rate(n) = n^-0.6
	# scaling coefficient for adaptive covariance
	adapt_scale = 2.38^2
	epsilon = 1e-6


	## Initialization ============================================================
	# initialize chain from initialization function
	X0 = init()
	# dimension of the state space
	d = length(X0)
	# evaluation time of target distribution
	t0 = @elapsed target(data, X0)
	# guess for required size of storage matrix
	init_size = curr_size = Int(ceil(runtime / (t0*M*2+4)))
	# intialize storage matrix
	X = Matrix{Float64}(undef, init_size, d)
	X[1,:] .= X0
	candidate = Vector{Int64}(undef, init_size)
	accept = Vector{Int64}(undef, init_size)

	# initialize values for adaptation
	adaptVar = diagm(0.1*abs.(X0))
	adaptMean = X0


	## MCMC iterations ===========================================================
	n = 1
	start_time = time()
	while time() - start_time < runtime
		## Update size of storage matrices -----------------------------------------
		if n == curr_size
			temp = copy(X)
			X = Matrix{Float64}(undef, curr_size + init_size, d)
			X[1:curr_size,:] .= temp

			temp = copy(accept)
			accept = Vector{Int64}(undef, curr_size + init_size)
			accept[1:curr_size] .= temp

			temp = copy(candidate)
			candidate = Vector{Int64}(undef, curr_size + init_size)
			candidate[1:curr_size] .= temp

			curr_size += init_size
		end

		## Perform ATM move --------------------------------------------------------
		# generate auxiliary variable
		aux = aux_sample(auxiliary_sampler)
		Z = aux.Z
		VarZ = aux.CovZ

		# Run SC-ATM step
		Y = ATM_F_move(M, X[n,:], Z, adaptVar*adapt_scale/d, VarZ, data, target)
	
		# Update storage vectors
		X[n+1,:] .= Y.Y
		candidate[n] = (Y.J .> M) .+ 1
		accept[n] = Y.accept

		## Update covariance matrix ------------------------------------------------
		if n > n0
			adaptVar, adaptMean = update_proposal!(adaptVar, adaptMean, learn_rate(n), X[n+1,:], adapt_scale, d, epsilon)
		end

		n += 1
	end

	## Complete ==================================================================
	# trim off unused cells in storage matrices
	X = X[1:n,:]
	accept = accept[1:(n-1)]
	candidate = candidate[1:(n-1)]

	return (X=X, n_iter=n, accept=accept, candidate=candidate)
end

function update_proposal!(adaptVar::Matrix, adaptMean::Vector, learn_rate::Float64, x::Vector, adapt_scale::Float64, d::Number, epsilon::Float64)
	# update adaptive variance and mean X[n+1,:]
	adaptVar += learn_rate * ((x-adaptMean) * (x-adaptMean)' - adaptVar)# + I(d)*1e-10)
	adaptMean += learn_rate * (x - adaptMean)

	# make sure the resulting matris is positive definite
	if !isposdef(adapt_scale/d*adaptVar)
		temp = nearPD(adapt_scale/d*adaptVar) + I(d)*epsilon
		temp = Hermitian(temp)
		adaptVar = temp ./ (adapt_scale/d)
		#adaptVar = nearPD(adapt_scale/d*adaptVar) ./ (adapt_scale/d) .+ epsilon
	end

	# and finally, make sure it's Hermitian
	#adaptVar = Hermitian(adaptVar)
	return adaptVar, adaptMean
end


function ATM_F_move(M::Integer, X::Vector, Z::Vector, CovX::AbstractMatrix, CovZ::AbstractMatrix, data, target::Function)
	
	## Initial definitions =======================================================
	RW_proposal = MvNormal(X, CovX)
	Aux_proposal = MvNormal(Z, CovZ)

	## Define the log-weight function
	# use a locally balanced weight function
	# logweight(a, b, c) = target(data, a) - logpdf(MvNormal(b, c), a)
	# logweight(a, b, c) = target(data, a) + alpha/2*log(sum((a .- b).^2))
	# logweight(a, b, c) = target(data, a) / 2
	logweight(proposed) = target(data, proposed) / 2


	## Forward samples ===========================================================
	## Generate M random walk candidates and M auxiliary candidates
	# use a multivariate Gaussian distribution for each; mean and covariance provided in function call
	# store as 2 vectors of vectors
	Y_star = Vector{Vector}(undef, 2*M)
	logw_forw = Vector{Float64}(undef, 2*M)
	Threads.@threads for m in 1:M
		Y_star[m] = rand(RW_proposal)
		Y_star[M+m] = rand(Aux_proposal)

		logw_forw[m] = logweight(Y_star[m])
		logw_forw[M+m] = logweight(Y_star[M+m])
	end


	## Candidate sampling ========================================================
	# normalize weights
	w_max = maximum(logw_forw)
	W = exp.(logw_forw .- w_max) / sum(exp.(logw_forw .- w_max))

	# sample candidate proposal
	J = sample(1:(2*M), pweights(W))


	## Backwards samples =========================================================
	# The first M candidates are random walk candidates, the last M candidates are auxiliary candidates
	Y = copy(Y_star[J])
	X_star = Vector{Vector}(undef, 2*M)
	logw_back = Vector{Float64}(undef, 2*M)
	RW_shadow = MvNormal(Y, CovX)
	Threads.@threads for m in 1:M
		X_star[m] = m==J ? X : rand(RW_shadow)
		X_star[M+m] = M+m==J ? X : rand(Aux_proposal)
		
		logw_back[m] = logweight(X_star[m])
		logw_back[M+m] = logweight(X_star[M+m])
	end


	## Accept/reject =============================================================
	# compute the MH ratio
	ratio = logw_back[J] - logw_forw[J] + logsum(logw_forw) - logsum(logw_back)
	ratio += target(data, Y) - target(data, X)
	ratio += J>M ? logpdf(Aux_proposal, X) - logpdf(Aux_proposal, Y) : 0
	ratio = min(1, exp(ratio))

	# accept/reject step
	if rand(Uniform()) < ratio        
		return (Y=Y, J=J, accept=(J>M)+1)
	else
		return (Y=X, J=J, accept=0)
	end
end

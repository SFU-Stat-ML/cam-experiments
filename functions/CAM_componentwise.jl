## Single-Chain Auxiliary-try Metropolis
# N: Number of iterations
# M: Number of candidates for RW and auxiliary proposals
# init: Function to generate an initial state vector
# Aux_sampler: Auxiliary sampler object
# VarZ: Vector of proposal variances for auxiliary variable
# data: Data and fixed parameters to be fed into target function
# target: Function to evaluate log-target distribution, takes arguments in the form of (data, X)
function ATM_CW(runtime::Float64, M::Integer, K::Integer, init::Function, auxiliary_sampler, data, target::Function, seed::Integer)
	Random.seed!(seed)

	## Adaptation settings =======================================================
	# lower bound on proposal variance (log2 scale)
	epsilon = -15
	# upper bound on proposal variance (log2 scale)
	L = 50
	# adaptation period
	beta = 100
	# initial adaptation probability
	P = 1
	

	## Initialization ============================================================
	# initialize chain from initialization function
	X0 = init()
	# dimension of the state space
	d = length(X0)
	# evaluation time of target distribution
	t0 = @elapsed target(data, X0)
	# guess for required size of storage matrix
	init_size = curr_size = Int(ceil(runtime / (t0*M*2*d+4)))
	# intialize storage matrix
	X = Matrix{Float64}(undef, init_size, d)
	X[1,:] .= X0

	candidate = Matrix{Int64}(undef, init_size, d)
	accept = Matrix{Int64}(undef, init_size, d)

	# initialize values for adaptation
	proposal_variance = [collect(range(-5,5, length=M)) for _ in 1:d]
	select_freq = zeros(d, M)
	adapt_period = 0


	## MCMC iterations ===========================================================
	n = 1
	start_time = time()
	while time() - start_time <= runtime
		## Expand storage matrices -------------------------------------------------
		if n == curr_size
			#temp = Matrix{Float64}(undef, curr_size, d)
			temp = copy(X)
			X = Matrix{Float64}(undef, curr_size + init_size, d)
			X[1:curr_size,:] .= temp

			temp = copy(accept)
			accept = Matrix{Int64}(undef, curr_size + init_size, d)
			accept[1:curr_size,:] .= temp

			temp = copy(candidate)
			candidate = Matrix{Int64}(undef, curr_size + init_size, d)
			candidate[1:curr_size,:] .= temp

			curr_size += init_size
		end

		## Adaptation --------------------------------------------------------------
		if mod(n, beta) == 0
			# adapt with probability P
			adapt = rand(Uniform()) <= P
			# update adaptation probability for next iteration
			a = n/beta
			P = max(0.99^(a-1), a^(-1/2))
		else
			adapt = false
		end

		if adapt
			# compute selection rates since last adaptation
			select_rate = select_freq / adapt_period
			# reset selection frequencies and adaptation period counter
			select_freq = zeros(d, M)
			adapt_period = 0

			# perform adaptation
			proposal_variance = update_proposal_variance!(proposal_variance, select_rate, M, d, epsilon, L)
		end

		## Component-wise update ---------------------------------------------------
		# generate auxiliary variable
		if K == 1
			aux = aux_sample(auxiliary_sampler)
			Z = aux.Z
			VarZ = aux.CovZ
		else
			Z = stack([aux_sample(auxiliary_sampler).Z for _ in 1:K], dims=1)
			VarZ = aux_sample(auxiliary_sampler).CovZ
		end

		# ATM update
		temp = ATM_CW_move(M, X[n,:], Z, proposal_variance, VarZ, data, target)

		# update storage vectors
		X[n+1,:] .= temp.Y
		candidate[n,:] .= (temp.candidates .> M) .+ 1
		accept[n,:] .= temp.accept

		# update selection frequency tracker for adaptation
		for i in 1:d
			if temp.candidates[i] <= M
				select_freq[i,temp.candidates[i]] += 1
			end
		end

		adapt_period += 1
		n += 1
	end

	## Complete ==================================================================
	# trim off unused cells in storage matrices
	X = X[1:n,:]
	accept = accept[1:(n-1),:]
	candidate = candidate[1:(n-1),:]

	return (X=X, n_iter=n, accept=accept, candidates=candidate)
end

function update_proposal_variance!(proposal_variance::Array, selection_rate::Matrix, M::Number, d::Number, epsilon::Number, L::Number)
	for i in 1:d
		# adjust upper proposal variance
		if selection_rate[i,M] > 2/(2*M)
			temp = min(proposal_variance[i][M] + 1, L)
			proposal_variance[i] = collect(range(proposal_variance[i][1], temp, length=M))
		elseif (selection_rate[i,M] < 1/(2*(2*M))) && (proposal_variance[i][1]<(proposal_variance[i][M]-1))
			temp = max(proposal_variance[i][M] - 1, epsilon)
			proposal_variance[i] = collect(range(proposal_variance[i][1], temp, length=M))
		end

		# adjust lower proposal variance
		if selection_rate[i,1] > 2 / (2*M)
			temp = max(proposal_variance[i][1] -1, epsilon)
			proposal_variance[i] = collect(range(temp, proposal_variance[i][M], length=M))
		elseif (selection_rate[i,1]<1/(2*(2*M))) && ((proposal_variance[i][1]+1)<proposal_variance[i][M])
			temp = min(proposal_variance[i][1] + 1, L)
			proposal_variance[i] = collect(range(temp, proposal_variance[i][M], length=M))
		end
	end

	return proposal_variance
end

# Case 1: There are M auxiliary variables, inputted as a Mxd matrix
function ATM_CW_move(M::Integer, X::Vector, Z::Matrix, VarX::Array, VarZ::Vector, data, target::Function)
	error("FUCK")
	# initialize dummy vector at current state and storage vectors 
	d = length(X)
	X_temp = copy(X)
	cand_select = Vector{Integer}(undef, d)
	accept = Vector{Integer}(undef, d)

	# define the logweight function
	logweight(asdf) = target(data, asdf) / 2

	# begin component-wise updates
	for i in 1:d
		# define RW and Aux proposal distributions
		RW_proposal = [Normal(X[i], 2^VarX[i][m]) for m in 1:M]
		Aux_proposal = [Normal(Z[m,i], VarZ[i]) for m in 1:M]

		## Forward samples ===========================================================
		## Generate M random walk candidates and M auxiliary candidates
		# use a multivariate Gaussian distribution for each; mean and covariance provided in function call
		# store as 2 vectors of vectors
		Y_star = [copy(X_temp) for _ in 1:(2*M)]
		#Y_star = Vector{Vector}(undef, 2*M)
		logw_forw = Vector{Float64}(undef, 2*M)
		Threads.@threads for m in 1:M
			Y_star[m][i] = rand(RW_proposal[m])
			Y_star[M+m][i] = rand(Aux_proposal[m])

			logw_forw[m] = logweight(Y_star[m])
			logw_forw[M+m] = logweight(Y_star[M+m])
		end


		## Candidate selection =======================================================
		# normalize weights
		w_max = maximum(logw_forw)
		W = exp.(logw_forw .- w_max) / sum(exp.(logw_forw .- w_max))

		# sample candidate proposal
		J = sample(1:(2*M), pweights(W))


		## Backward samples ==========================================================
		Y = Y_star[J]
		X_star = [copy(X_temp) for _ in 1:(2*M)]
		logw_back = Vector{Float64}(undef, 2*M)
		RW_shadow = [Normal(Y[i], 2^VarX[i][m]) for m in 1:M]
		Threads.@threads for m in 1:M
			X_star[m][i] = J<=M ? (m==J ? X[i] : rand(RW_shadow[m])) : rand(RW_shadow[m])
			X_star[M+m][i] = rand(Aux_proposal[m])

			logw_back[m] = logweight(X_star[m])
			logw_back[M+m] = logweight(X_star[M+m])
		end

		
		## Accept/reject =============================================================
		# compute the MH ratio
		ratio = logw_back[J] - logw_forw[J] + logsum(logw_forw) - logsum(logw_back)
		ratio += target(data, Y) - target(data, X)
		ratio += J>M ? logpdf(Aux_proposal[J-M], X[i]) - logpdf(Aux_proposal[J-M], Y[i]) : 0
		ratio = min(1, exp(ratio))

		# accept/reject step
		if rand(Uniform()) < ratio 
			X_temp[i] = Y[i]
			cand_select[i] = J
			accept[i] = (J>M) + 1       
		else
			cand_select[i] = J
			accept[i] = 0
		end
	end

	return (Y=X_temp, candidates=cand_select, accept=accept)
end

# Case 2: A single auxiliary variable
function ATM_CW_move(M::Integer, X::Vector, Z::Vector, VarX::Vector, VarZ::Vector, data, target::Function)
	# initialize dummy vector at current state and storage vectors 
	d = length(X)
	X_temp = copy(X)
	cand_select = Vector{Int64}(undef, d)
	accept = Vector{Int64}(undef, d)

	# define the logweight function
	logweight(asdf) = target(data, asdf) / 2

	# begin component-wise updates
	for i in 1:d
		# define RW and Aux proposal distributions
		RW_proposal = [Normal(X[i], 2^VarX[i][m]) for m in 1:M]
		Aux_proposal = Normal(Z[i], VarZ[i])

		## Forward samples ===========================================================
		## Generate M random walk candidates and M auxiliary candidates
		# use a multivariate Gaussian distribution for each; mean and covariance provided in function call
		# store as 2 vectors of vectors
		Y_star = [copy(X_temp) for _ in 1:(2*M)]
		#Y_star = Vector{Vector}(undef, 2*M)
		logw_forw = Vector{Float64}(undef, 2*M)
		Threads.@threads for m in 1:M
			Y_star[m][i] = rand(RW_proposal[m])
			Y_star[M+m][i] = rand(Aux_proposal)

			logw_forw[m] = logweight(Y_star[m])
			logw_forw[M+m] = logweight(Y_star[M+m])
		end


		## Candidate selection =======================================================
		# normalize weights
		w_max = maximum(logw_forw)
		W = exp.(logw_forw .- w_max) / sum(exp.(logw_forw .- w_max))

		# sample candidate proposal
		J = sample(1:(2*M), pweights(W))


		## Backward samples ==========================================================
		Y = Y_star[J]
		X_star = [copy(X_temp) for _ in 1:(2*M)]
		logw_back = Vector{Float64}(undef, 2*M)
		RW_shadow = [Normal(Y[i], 2^VarX[i][m]) for m in 1:M]
		Threads.@threads for m in 1:M
			X_star[m][i] = m==J ? X[i] : rand(RW_shadow[m])
			X_star[M+m][i] = M+m==J ? X[i] : rand(Aux_proposal)

			logw_back[m] = logweight(X_star[m])
			logw_back[M+m] = logweight(X_star[M+m])
		end

		
		## Accept/reject =============================================================
		# compute the MH ratio
		ratio = logw_back[J] - logw_forw[J] + logsum(logw_forw) - logsum(logw_back)
		ratio += target(data, Y) - target(data, X)
		ratio += J>M ? logpdf(Aux_proposal, X[i]) - logpdf(Aux_proposal, Y[i]) : 0
		ratio = min(1, exp(ratio))

		# accept/reject step
		if rand(Uniform()) < ratio 
			X_temp[i] = Y[i]
			cand_select[i] = J
			accept[i] = (J>M) + 1       
		else
			cand_select[i] = J
			accept[i] = 0
		end
	end

	return (Y=X_temp, candidates=cand_select, accept=accept)
end
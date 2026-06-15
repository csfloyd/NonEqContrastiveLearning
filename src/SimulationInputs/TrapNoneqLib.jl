# Library for nonequilibrium harmonic / Morse trap simulations (FP, underdamped FP, Langevin).
# Definitions follow the TrapNoneqDistributions notebook (overrides legacy NonEqTrap.jl where they differ).

module TrapNoneqLib

using Interpolations
using Statistics
using Random

export ExpandForGhostPoints,
    FirstOrderDerivative,
    SecondOrderDerivative,
    FFunction,
    jFunction,
    pDot,
    pDotMorse,
    pDotLJ,
    AvEPRate,
    TotalEP,
    GeneratepTrajectory,
    GeneratepTrajectoryMorse,
    FirstOrderDerivativeX!,
    FirstOrderDerivativeP!,
    SecondOrderDerivativeP!,
    MarginalizeOverMomentum,
    NormalizeDensity2D,
    NormalizeDensity2D!,
    pDotUnderdamped!,
    pDotUnderdamped,
    GeneratepTrajectoryUnderdamped,
    pEq,
    FirstMoment,
    Maximum,
    Variance,
    λGradAvg,
    kGradAvg,
    UpdateλTraj!,
    UpdateλTrajConvolved!,
    UpdateλTrajFromSt!,
    UpdatekTraj!,
    λGradAvgMorse,
    UpdateλTrajMorse!,
    KLDivergence,
    KLDivergenceTraj,
    InterpolateFunction,
    Interp,
    StaticConvergenceTest,
    NormalizeDensity,
    ReflectToInterval,
    SampleFromDensity,
    KDEOnGrid,
    GeneratepTrajectoryLangevin,
    GeneratepTrajectoryMorseLangevin,
    lambda_st_linear,
    lambda_st_jump_plateau,
    FVF

function ExpandForGhostPoints(field)
    n = length(field)
    newField = zeros(n + 4)
    newField[3:end-2] .= field

    newField[1] = 2 * field[1] - field[3]
    newField[2] = 2 * field[1] - field[2]
    newField[end-1] = 2 * field[end] - field[end-1]
    newField[end] = 2 * field[end] - field[end-2]

    return newField
end

mutable struct FDWorkspace2D{T}
    shL::Matrix{T}
    shR::Matrix{T}
    g::Vector{T}
    gsL::Vector{T}
    gsR::Vector{T}
end

function FDWorkspace2D(Nx::Int, Np::Int, ::Type{T}=Float64) where {T}
    nmax = max(Nx, Np) + 4
    return FDWorkspace2D(
        zeros(T, Nx, Np),
        zeros(T, Nx, Np),
        zeros(T, nmax),
        zeros(T, nmax),
        zeros(T, nmax),
    )
end

@inline function ExpandForGhostPoints!(g::AbstractVector{T}, v::AbstractVector{T}) where {T}
    n = length(v)
    @inbounds begin
        g[3:n+2] .= v
        g[1] = 2v[1] - v[3]
        g[2] = 2v[1] - v[2]
        g[n+3] = 2v[n] - v[n-1]
        g[n+4] = 2v[n] - v[n-2]
    end
    return g
end

function FirstOrderDerivative(field, dr, neu = false)
    N = length(field)
    result = similar(field)

    if neu
        expField = ExpandForGhostPoints(field)
        @inbounds for ip in 1:N
            i = ip + 2
            result[ip] = (expField[i+1] - expField[i-1]) / (2 * dr)
        end
    else
        @inbounds for i in 2:N-1
            result[i] = (field[i+1] - field[i-1]) / (2 * dr)
        end

        result[1] = (field[2] - field[N]) / (2 * dr)
        result[N] = (field[1] - field[N-1]) / (2 * dr)
    end

    return result
end

function SecondOrderDerivative(field, dr, neu = false)
    N = length(field)
    result = similar(field)

    if neu
        expField = ExpandForGhostPoints(field)
        @inbounds for ip in 1:N
            i = ip + 2
            result[ip] = (-2 * expField[i] + expField[i+1] + expField[i-1]) / (dr^2)
        end
    else
        @inbounds for i in 2:N-1
            result[i] = (-2 * field[i] + field[i+1] + field[i-1]) / (dr^2)
        end

        result[1] = (-2 * field[1] + field[2] + field[N]) / (dr^2)
        result[N] = (-2 * field[N] + field[N-1] + field[1]) / (dr^2)
    end

    return result
end

function FFunction(pField, rDomain, λ, D, k, μ, dr, neu = false)
    return -k .* (rDomain .- λ) .* pField
end

function jFunction(pField, rDomain, λ, D, k, μ, dr, neu = false)
    return μ .* FFunction(pField, rDomain, λ, D, k, μ, dr, neu) .- D .* FirstOrderDerivative(pField, dr, neu)
end

function pDot(pField, rDomain, λ, D, k, μ, dr, neu = false)
    dpdx = FirstOrderDerivative(pField, dr, neu)
    d2pdx2 = SecondOrderDerivative(pField, dr, neu)
    return μ .* k .* (rDomain .- λ) .* dpdx .+ D .* d2pdx2 .+ k .* μ .* pField
end

function pDotMorse(pField, rDomain, λ, De, k, kw, D, μ, dr, c, neu = false)
    dpdx = FirstOrderDerivative(pField, dr, neu)
    d2pdx2 = SecondOrderDerivative(pField, dr, neu)
    a = sqrt(k / (2 * De))
    expFac = clamp.(exp.(-a .* (rDomain .- λ)), -c, c)
    drift = 2 .* a .* De .* expFac .* (-1 .+ expFac) .- kw .* (rDomain .- λ)
    return -μ .* FirstOrderDerivative(drift .* pField, dr, neu) .+ (D .* d2pdx2)
end

function pDotLJ(pField, rDomain, λ, σ, ϵ, D, μ, dr, neu = false)
    dpdx = FirstOrderDerivative(pField, dr, neu)
    d2pdx2 = SecondOrderDerivative(pField, dr, neu)
    return (-4 .* μ .* ϵ .* (6 .* σ^6 ./ (rDomain .^ 7) .- 12 .* σ^12 ./ (rDomain .^ 13)) .* dpdx) .-
           (μ .* (-42 .* σ^6 ./ (rDomain .^ 7) .+ 156 .* σ^12 ./ (rDomain .^ 13)) .* pField) .+
           (D .* d2pdx2)
end

function AvEPRate(pField, rDomain, λ, D, k, μ, dr, neu = false)
    pFieldI = abs.(pField) .+ 1e-10
    return sum(jFunction(pFieldI, rDomain, λ, D, k, μ, dr) .^ 2 ./ (D .* pFieldI)) .* dr
end

function TotalEP(pTraj, rDomain, λTraj, kTraj, D, μ, dr, dt, neu = false)
    tEP = 0.0
    for t in 1:length(pTraj)
        tEP += AvEPRate(pTraj[t], rDomain, λTraj[t], D, kTraj[t], μ, dr, neu)
    end
    return tEP * dt
end

function GeneratepTrajectory(rDomain, tDomain, pInit, λTraj, kTraj, dr, dt, D, μ, neu = false)
    pField = deepcopy(pInit)
    pTraj = Vector{Vector{Float64}}()

    for t in 1:length(tDomain)
        push!(pTraj, deepcopy(pField))
        λ = λTraj[t]
        k = kTraj[t]
        rhs1 = pDot(pField, rDomain, λ, D, k, μ, dr, neu)
        pPred = pField .+ dt .* rhs1
        rhs2 = pDot(pPred, rDomain, λ, D, k, μ, dr, neu)
        pField .+= 0.5 .* dt .* (rhs1 .+ rhs2)
    end
    return pTraj
end

function GeneratepTrajectoryMorse(rDomain, tDomain, pInit, λTraj, kTraj, De, kw, dr, dt, D, μ, c = 1e4, neu = false)
    pField = deepcopy(pInit)
    pTraj = Vector{Vector{Float64}}()

    for t in 1:length(tDomain)
        if t % 10000 == 0
            GC.gc()
        end
        push!(pTraj, deepcopy(pField))
        λ = λTraj[t]
        k = kTraj[t]
        rhs1 = pDotMorse(pField, rDomain, λ, De, k, kw, D, μ, dr, c, neu)
        pPred = pField .+ dt .* rhs1
        rhs2 = pDotMorse(pPred, rDomain, λ, De, k, kw, D, μ, dr, c, neu)
        pField .+= 0.5 .* dt .* (rhs1 .+ rhs2)
    end
    return pTraj
end

function FirstOrderDerivativeX!(out, field2D, dx, neu = false, ws::Union{Nothing,FDWorkspace2D}=nothing)
    Nx, Np = size(field2D)
    wsLocal = isnothing(ws) ? FDWorkspace2D(Nx, Np, eltype(field2D)) : ws

    if !neu
        circshift!(wsLocal.shL, field2D, (1, 0))
        circshift!(wsLocal.shR, field2D, (-1, 0))
        @. out = (wsLocal.shR - wsLocal.shL) / (2 * dx)
        return out
    end

    @inbounds for j in 1:Np
        col = view(field2D, :, j)
        outcol = view(out, :, j)

        g = view(wsLocal.g, 1:Nx+4)
        gsL = view(wsLocal.gsL, 1:Nx+4)
        gsR = view(wsLocal.gsR, 1:Nx+4)

        ExpandForGhostPoints!(g, col)
        circshift!(gsL, g, 1)
        circshift!(gsR, g, -1)

        @views @. outcol = (gsR[3:Nx+2] - gsL[3:Nx+2]) / (2 * dx)
    end
    return out
end

function FirstOrderDerivativeP!(out, field2D, dp, neu = false, ws::Union{Nothing,FDWorkspace2D}=nothing)
    Nx, Np = size(field2D)
    wsLocal = isnothing(ws) ? FDWorkspace2D(Nx, Np, eltype(field2D)) : ws

    if !neu
        circshift!(wsLocal.shL, field2D, (0, 1))
        circshift!(wsLocal.shR, field2D, (0, -1))
        @. out = (wsLocal.shR - wsLocal.shL) / (2 * dp)
        return out
    end

    @inbounds for i in 1:Nx
        row = view(field2D, i, :)
        outrow = view(out, i, :)

        g = view(wsLocal.g, 1:Np+4)
        gsL = view(wsLocal.gsL, 1:Np+4)
        gsR = view(wsLocal.gsR, 1:Np+4)

        ExpandForGhostPoints!(g, row)
        circshift!(gsL, g, 1)
        circshift!(gsR, g, -1)

        @views @. outrow = (gsR[3:Np+2] - gsL[3:Np+2]) / (2 * dp)
    end
    return out
end

function SecondOrderDerivativeP!(out, field2D, dp, neu = false)
    Nx, Np = size(field2D)
    if neu
        Threads.@threads for i in 1:Nx
            row = view(field2D, i, :)
            outrow = view(out, i, :)
            expRow = ExpandForGhostPoints(row)
            @inbounds for jp in 1:Np
                j = jp + 2
                outrow[jp] = (-2 * expRow[j] + expRow[j+1] + expRow[j-1]) / (dp^2)
            end
        end
    else
        Threads.@threads for i in 1:Nx
            @inbounds begin
                out[i, 1] = (-2 * field2D[i, 1] + field2D[i, 2] + field2D[i, Np]) / (dp^2)
                for j in 2:Np-1
                    out[i, j] = (-2 * field2D[i, j] + field2D[i, j+1] + field2D[i, j-1]) / (dp^2)
                end
                out[i, Np] = (-2 * field2D[i, Np] + field2D[i, Np-1] + field2D[i, 1]) / (dp^2)
            end
        end
    end
    return out
end

FirstOrderDerivativeX(field2D, dx, neu = false) = FirstOrderDerivativeX!(similar(field2D), field2D, dx, neu)
FirstOrderDerivativeP(field2D, dp, neu = false) = FirstOrderDerivativeP!(similar(field2D), field2D, dp, neu)
SecondOrderDerivativeP(field2D, dp, neu = false) = SecondOrderDerivativeP!(similar(field2D), field2D, dp, neu)

function MarginalizeOverMomentum(pField2D, dp)
    return vec(sum(pField2D, dims = 2)) .* dp
end

function NormalizeDensity2D(pField2D, dx, dp; floor = 0.0)
    p = floor > 0 ? max.(pField2D, floor) : copy(pField2D)
    Z = sum(p) * dx * dp
    if Z <= 0
        return fill(1.0 / (length(p) * dx * dp), size(pField2D))
    end
    return p ./ Z
end

function NormalizeDensity2D!(pField2D, dx, dp; floor = 0.0)
    if floor > 0
        @. pField2D = max(pField2D, floor)
    end
    Z = sum(pField2D) * dx * dp
    if Z <= 0
        fill!(pField2D, 1.0 / (length(pField2D) * dx * dp))
    else
        @. pField2D = pField2D / Z
    end
    return pField2D
end

function pDotUnderdamped!(out, pField2D, xDomain, pDomain, λ, k, D, μ, mass, dx, dp, Jx, Jp, dJxdx, dJpdp, dρdp, neu = false, ws::Union{Nothing,FDWorkspace2D}=nothing, p_over_m::Union{Nothing,AbstractVector}=nothing, drag_term::Union{Nothing,AbstractVector}=nothing)
    Nx, Np = size(pField2D)
    wsLocal = isnothing(ws) ? FDWorkspace2D(Nx, Np, eltype(pField2D)) : ws
    pOverM = isnothing(p_over_m) ? (pDomain ./ mass) : p_over_m
    drag = isnothing(drag_term) ? (pDomain ./ (mass * μ)) : drag_term

    FirstOrderDerivativeP!(dρdp, pField2D, dp, neu, wsLocal)

    Fx = @. -k * (xDomain - λ)
    @views @. Jx = pField2D * pOverM'
    @views @. Jp = (Fx - drag') * pField2D - D * dρdp

    if neu
        @inbounds for i in 1:Nx
            Jp[i, 1] = 0.0
            Jp[i, Np] = 0.0
        end
    end

    FirstOrderDerivativeX!(dJxdx, Jx, dx, neu, wsLocal)
    FirstOrderDerivativeP!(dJpdp, Jp, dp, neu, wsLocal)

    @. out = -dJxdx - dJpdp
    return out
end

function pDotUnderdamped(pField2D, xDomain, pDomain, λ, k, D, μ, mass, dx, dp, neu = false)
    out = similar(pField2D)
    Jx = similar(pField2D)
    Jp = similar(pField2D)
    dJxdx = similar(pField2D)
    dJpdp = similar(pField2D)
    dρdp = similar(pField2D)
    return pDotUnderdamped!(out, pField2D, xDomain, pDomain, λ, k, D, μ, mass, dx, dp, Jx, Jp, dJxdx, dJpdp, dρdp, neu)
end

function GeneratepTrajectoryUnderdamped(xDomain, pDomain, tDomain, pInit2D, λTraj, kTraj, dx, dp, dt, D, μ, mass; marginalize::Bool = false, neu::Bool = false, renormalize::Bool = false, floor::Float64 = 0.0, save_every::Int = 1)
    pField = copy(pInit2D)
    Nx, Np = size(pField)

    ws = FDWorkspace2D(Nx, Np, eltype(pField))
    p_over_m = pDomain ./ mass
    drag_term = pDomain ./ (mass * μ)

    rhs1 = similar(pField)
    rhs2 = similar(pField)
    pPred = similar(pField)
    Jx = similar(pField)
    Jp = similar(pField)
    dJxdx = similar(pField)
    dJpdp = similar(pField)
    dρdp = similar(pField)

    save_every = max(save_every, 1)
    nSaves = cld(length(tDomain), save_every)

    if marginalize
        pTraj = Vector{Vector{Float64}}(undef, nSaves)
    else
        pTraj = Vector{Matrix{Float64}}(undef, nSaves)
    end

    save_idx = 0

    for t in eachindex(tDomain)
        if (t - 1) % save_every == 0
            save_idx += 1
            pTraj[save_idx] = marginalize ? MarginalizeOverMomentum(pField, dp) : copy(pField)
        end

        λ = λTraj[t]
        k = kTraj[t]

        pDotUnderdamped!(rhs1, pField, xDomain, pDomain, λ, k, D, μ, mass, dx, dp, Jx, Jp, dJxdx, dJpdp, dρdp, neu, ws, p_over_m, drag_term)
        @. pPred = pField + dt * rhs1
        pDotUnderdamped!(rhs2, pPred, xDomain, pDomain, λ, k, D, μ, mass, dx, dp, Jx, Jp, dJxdx, dJpdp, dρdp, neu, ws, p_over_m, drag_term)
        @. pField = pField + 0.5 * dt * (rhs1 + rhs2)

        if renormalize
            NormalizeDensity2D!(pField, dx, dp; floor=floor)
        end
    end

    return pTraj
end

function pEq(rDomain, λ, k, kBT)
    return [(1 / sqrt(kBT * 2 * pi / k)) * exp(-0.5 * k * (r - λ)^2 / kBT) for r in rDomain]
end

function FirstMoment(pField, rDomain, dr)
    return sum(rDomain .* pField .* dr)
end

function Maximum(pField, rDomain, dr)
    return rDomain[argmax(pField)]
end

function Variance(pField, rDomain, dr)
    return sum((rDomain .- FirstMoment(pField, rDomain, dr)) .^ 2 .* pField .* dr)
end

function λGradAvg(pField, rDomain, λ, k, dr)
    return sum(pField .* k .* (rDomain .- λ)) * dr
end

function kGradAvg(pField, rDomain, λ, k, dr)
    return sum(0.5 .* pField .* k .* (rDomain .- λ) .^ 2) * dr
end

FVF(vec) = Vector{Float64}(vec)

function UpdateλTraj!(pTraj, pStTraj, λTraj, kTraj, rDomain, dr, η; freeze_endpoints::Bool = false)
    nT = length(λTraj)
    t_lo = freeze_endpoints ? 2 : 1
    t_hi = freeze_endpoints ? nT - 1 : nT
    for t in t_lo:t_hi
        λTraj[t] += η * (λGradAvg(pStTraj[t], rDomain, λTraj[t], kTraj[t], dr) - λGradAvg(pTraj[t], rDomain, λTraj[t], kTraj[t], dr))
    end
end

function UpdateλTrajFromSt!(λTraj, λStTraj, η; freeze_endpoints::Bool=false)
    nT = length(λTraj)
    t_lo = freeze_endpoints ? 2 : 1
    t_hi = freeze_endpoints ? nT - 1 : nT
    for t in t_lo:t_hi
        λTraj[t] -= η * (λTraj[t] - λStTraj[t])
    end
end


# function UpdateλTrajConvolved!(pTraj, pStTraj, λTraj, kTraj, rDomain, dr, dt, η, kKernel; freeze_endpoints::Bool = false)
#     nT = length(λTraj)
#     gradDiff = zeros(nT)

#     for t in 1:nT
#         gradSt = λGradAvg(pStTraj[t], rDomain, λTraj[t], kTraj[t], dr)
#         gradL = λGradAvg(pTraj[t], rDomain, λTraj[t], kTraj[t], dr)
#         gradDiff[t] = gradSt - gradL
#     end

#     for t in 1:nT
#         if freeze_endpoints && (t == 1 || t == nT)
#             continue
#         end
#         tNow = t
#         convVal = 0.0
#         for s in 1:t
#             tPast = s
#             kernel = kKernel * exp(-kKernel * (tNow - tPast))
#             convVal += kernel * gradDiff[s]
#         end
#         λTraj[t] += η * convVal
#     end
# end

function UpdateλTrajConvolved!(
    pTraj, pStTraj, λTraj, kTraj, rDomain, dr, dt, η, kKernel;
    freeze_endpoints::Bool=false
)
    nT = length(λTraj)
    # Match your current reference semantics (no dt in exponent/sum):
    a = exp(-kKernel)
    b = kKernel
    convVal = zero(eltype(λTraj))
    @inbounds for t in 1:nT
        # Compute grad difference on-the-fly (no gradDiff vector)
        gradSt = λGradAvg(pStTraj[t], rDomain, λTraj[t], kTraj[t], dr)
        gradL  = λGradAvg(pTraj[t],   rDomain, λTraj[t], kTraj[t], dr)
        convVal = a * convVal + b * (gradSt - gradL)
        if !(freeze_endpoints && (t == 1 || t == nT))
            λTraj[t] += η * convVal
        end
    end
    return nothing
end

function UpdatekTraj!(pTraj, pStTraj, λTraj, kTraj, rDomain, dr, η)
    for t in 1:length(λTraj)
        kTraj[t] += η * (kGradAvg(pTraj[t], rDomain, λTraj[t], kTraj[t], dr) - kGradAvg(pStTraj[t], rDomain, λTraj[t], kTraj[t], dr))
    end
end

function λGradAvgMorse(pField, rDomain, λ, k, De, kw, dr, c)
    a = sqrt(k / (2 * De))
    expFac = clamp.(exp.(-a .* (rDomain .- λ)), -c, c)
    return sum(pField .* 2 .* a .* De .* expFac .* (1 .- expFac)) * dr .+ λGradAvg(pField, rDomain, λ, kw, dr)
end

function UpdateλTrajMorse!(pTraj, pStTraj, λTraj, kTraj, De, kw, rDomain, dr, η, c; freeze_endpoints::Bool = false)
    nT = length(λTraj)
    t_lo = freeze_endpoints ? 2 : 1
    t_hi = freeze_endpoints ? nT - 1 : nT
    for t in t_lo:t_hi
        λTraj[t] += η * (
            λGradAvgMorse(pStTraj[t], rDomain, λTraj[t], kTraj[t], De, kw, dr, c) -
            λGradAvgMorse(pTraj[t], rDomain, λTraj[t], kTraj[t], De, kw, dr, c)
        )
    end
end

function KLDivergence(p1, p2, dr)
    p1I = abs.(p1) .+ 1e-10
    p2I = abs.(p2) .+ 1e-10
    sum(p1I .* log.(p1I ./ p2I)) * dr
end

function KLDivergenceTraj(p1Traj, p2Traj, dr)
    KLTraj = Float64[]
    for t in 1:length(p1Traj)
        push!(KLTraj, KLDivergence(p1Traj[t], p2Traj[t], dr))
    end
    return KLTraj
end

function InterpolateFunction(rDomain, values, factor)
    dr = rDomain[2] - rDomain[1]
    rMaxm1 = rDomain[end]
    drNew = dr / factor
    newRDomain = collect(0:drNew:(rDomain[end]))
    itp = interpolate(values, BSpline(Cubic(Line(OnGrid()))))
    iFunc = scale(itp, 0:dr:(rMaxm1))
    return (newRDomain, iFunc.(newRDomain))
end

Interp(rDomain, values) = InterpolateFunction(rDomain, values, 5)

function StaticConvergenceTest(d)
    parameters = d["parameters"]
    l = parameters["l"]
    rMax = parameters["rMax"] / l
    lMax = parameters["lMax"] / l
    dr = parameters["dr"] / l
    rDomain = collect(0:dr:(rMax-dr))
    η = parameters["η"]
    kStTraj = d["kStTraj"]
    λStTraj = d["λStTraj"]
    pEqTraj = [pEq(rDomain, λStTraj[t], kStTraj[t], 1) for t in 1:length(λStTraj)]

    λ = rMax / 2 - lMax / 2
    kBT = 1
    k = parameters["k"]
    nSteps = Int(round(parameters["nSteps"]))

    λList = Float64[]
    KLList = Float64[]

    pSt = pEqTraj[end]
    for i = 1:nSteps
        p = pEq(rDomain, λ, k, kBT)
        λ += η * (λGradAvg(pSt, rDomain, λ, k, dr) - λGradAvg(p, rDomain, λ, k, dr))
        push!(λList, deepcopy(λ))
        push!(KLList, KLDivergence(pSt, p, dr))
    end

    return (KLList, λList)
end

function NormalizeDensity(pField, dr; floor = 1e-12)
    p = max.(pField, floor)
    Z = sum(p) * dr
    if Z <= 0
        return fill(1.0 / (length(p) * dr), length(p))
    end
    return p ./ Z
end

function ReflectToInterval(x, xmin, xmax)
    L = xmax - xmin
    if L <= 0
        return xmin
    end
    y = x
    while (y < xmin) || (y > xmax)
        if y < xmin
            y = xmin + (xmin - y)
        elseif y > xmax
            y = xmax - (y - xmax)
        end
    end
    return y
end

function SampleFromDensity(rDomain, pField, dr, N_samp)
    p = NormalizeDensity(pField, dr)
    w = p .* dr
    cw = cumsum(w)
    cw ./= cw[end]
    u = rand(N_samp)
    idx = searchsortedfirst.(Ref(cw), u)
    return rDomain[idx]
end

function KDEOnGrid(samples, rDomain, dr; bw = nothing, floor = 1e-12)
    n = length(samples)
    if n == 0
        return fill(1.0 / (length(rDomain) * dr), length(rDomain))
    end

    if bw === nothing
        σ = std(samples)
        bw_eff = max(1e-6, 1.06 * σ * n^(-1 / 5), dr)
    else
        bw_eff = max(1e-12, bw)
    end

    inv_norm = 1.0 / (sqrt(2 * pi) * bw_eff * n)
    p = zeros(Float64, length(rDomain))

    @inbounds for (i, xg) in pairs(rDomain)
        s = 0.0
        for x in samples
            z = (xg - x) / bw_eff
            s += exp(-0.5 * z * z)
        end
        p[i] = inv_norm * s
    end

    return NormalizeDensity(p, dr; floor = floor)
end

function GeneratepTrajectoryLangevin(
    rDomain, tDomain, pInit, λTraj, kTraj, dr, dt, D, μ, N_samp;
    bw = nothing, neu = false, reflecting = true, floor = 1e-12,
)
    _ = neu

    xmin, xmax = rDomain[1], rDomain[end]
    sqrt2Ddt = sqrt(2 * D * dt)

    particles = SampleFromDensity(rDomain, pInit, dr, N_samp)

    pTraj = Vector{Vector{Float64}}(undef, length(tDomain))

    for t in eachindex(tDomain)
        pTraj[t] = KDEOnGrid(particles, rDomain, dr; bw = bw, floor = floor)

        λ = λTraj[t]
        k = kTraj[t]

        @inbounds for i in eachindex(particles)
            x = particles[i]
            drift = -k * (x - λ)
            xnew = x + μ * drift * dt + sqrt2Ddt * randn()

            if reflecting
                xnew = ReflectToInterval(xnew, xmin, xmax)
            else
                xnew = clamp(xnew, xmin, xmax)
            end

            particles[i] = xnew
        end
    end

    return pTraj
end

function GeneratepTrajectoryMorseLangevin(
    rDomain, tDomain, pInit, λTraj, kTraj, De, kw, dr, dt, D, μ, N_samp;
    c = 1e4, bw = nothing, neu = false, reflecting = true, floor = 1e-12,
)
    _ = neu

    xmin, xmax = rDomain[1], rDomain[end]
    sqrt2Ddt = sqrt(2 * D * dt)

    particles = SampleFromDensity(rDomain, pInit, dr, N_samp)

    pTraj = Vector{Vector{Float64}}(undef, length(tDomain))

    for t in eachindex(tDomain)
        if t % 10000 == 0
            GC.gc()
        end

        pTraj[t] = KDEOnGrid(particles, rDomain, dr; bw = bw, floor = floor)

        λ = λTraj[t]
        k = kTraj[t]
        a = sqrt(k / (2 * De))

        @inbounds for i in eachindex(particles)
            x = particles[i]
            expFac = clamp(exp(-a * (x - λ)), -c, c)
            drift = 2 * a * De * expFac * (-1 + expFac) - kw * (x - λ)

            xnew = x + μ * drift * dt + sqrt2Ddt * randn()

            if reflecting
                xnew = ReflectToInterval(xnew, xmin, xmax)
            else
                xnew = clamp(xnew, xmin, xmax)
            end

            particles[i] = xnew
        end
    end

    return pTraj
end

"""
    lambda_st_linear(tDomain, λ_i, λ_f)

Linear interpolation in time on the sorted grid.
"""
function lambda_st_linear(tDomain::AbstractVector, λ_i::Real, λ_f::Real)
    t = sort(collect(float.(tDomain)))
    n = length(t)
    n == 1 && return [Float64(λ_i)]
    span = t[end] - t[1]
    if span ≈ 0
        return collect(range(Float64(λ_i), Float64(λ_f); length = n))
    end
    return [λ_i + (λ_f - λ_i) * (tk - t[1]) / span for tk in t]
end

"""
    lambda_st_jump_plateau(tDomain, λ_i, λ_f, tMax)

Piecewise λ(t) with inward jumps at the second and penultimate time points.
"""
function lambda_st_jump_plateau(tDomain::AbstractVector, λ_i::Real, λ_f::Real, tMax::Real)
    t = sort(collect(float.(tDomain)))
    n = length(t)
    n == 1 && return [Float64(λ_i)]
    n == 2 && return Float64[λ_i, λ_f]
    δλ = (λ_f - λ_i) / (tMax + 2)
    λ2 = λ_i + δλ
    λm1 = λ_f - δλ
    λ = Vector{Float64}(undef, n)
    λ[1] = λ_i
    λ[end] = λ_f
    λ[2] = λ2
    λ[end-1] = λm1
    if n > 4
        ta, tb = t[2], t[end-1]
        denom = tb - ta
        s = denom ≈ 0 ? 0.0 : 1.0 / denom
        @inbounds for k in 3:(n - 2)
            α = (t[k] - ta) * s
            λ[k] = λ2 + α * (λm1 - λ2)
        end
    end
    return λ
end

end # module TrapNoneqLib

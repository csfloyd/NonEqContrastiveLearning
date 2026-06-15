# Overdamped FP (harmonic or Morse) + λ/k learning. Uses TrapNoneqLib (notebook definitions).
#
# Usage: julia run_overdamped_trap.jl <input_file> <output_dir>
# Run from this directory, or: julia $(fullpath)/run_overdamped_trap.jl ...

using FileIO

const _SRC = dirname(@__DIR__)
include(joinpath(_SRC, "Misc.jl"))
using .Misc
include(joinpath(@__DIR__, "TrapNoneqLib.jl"))
using .TrapNoneqLib

args = Base.ARGS
inputFile = string(args[1])
outputDir = string(args[2])

defaultParams = Dict(
    "l" => 1.0,
    "τ" => 1.0,
    "tMax" => 2.5,
    "rMax" => 75.0,
    "lMax" => 2.5,
    "dr" => 0.2,
    "dt" => 1e-4,
    "potType" => 1.0,          # float code: 0=Morse, 1=harmonic (ParseInput has no string values)
    "k" => 1.0,
    "ϵk" => 0.0,
    "ϵλ" => 0.5,
    "η" => 5e-3,
    "nSteps" => 1000.0,        # rounded to Int (stored as float for ParseInput)
    "stepStride" => 25.0,      # rounded to Int
    "timeStride" => 100.0,     # rounded to Int
    "kInit" => 1.0,
    "lambdaProtocol" => 0.0,   # float code: 0=sine+ϵλ, 1=linear r0→r0+lMax, 2=jump_plateau
    "lambdaUpdate" => 0.0,     # float code: 0=standard λ step, 1=convolved (harmonic only), 2=relax toward λStTraj
    "kKernel" => 1.0,          # real scalar (kernel decay), not a 0/1 flag, should be same as k
    "freezeEndpoints" => 0.0, # float code: 0=false, 1=freeze λ at first/last time
    "reluK" => 0.0,            # float code: 0=off, 1=relu k after update when ϵk≠0
)

parameters = deepcopy(defaultParams)
inputParams = Misc.ParseInput(inputFile)
for p in keys(inputParams)
    parameters[p] = inputParams[p]
end

l = parameters["l"]
τ = parameters["τ"]
tMax = parameters["tMax"] / τ
rMax = parameters["rMax"] / l
lMax = parameters["lMax"] / l
dr = parameters["dr"] / l
dt = parameters["dt"] / τ
pot = Int(round(parameters["potType"])) == 1 ? "har" : "mor"

D = 1.0
kBT = 1.0
μ = D / kBT
neu = true
De = 1.0
c = 1e1
kw = 1 / 25

tDomain = collect(0:dt:tMax)
rDomain = collect(0:dr:(rMax-dr))

r0 = rMax / 2 - lMax / 2
ϵλ = parameters["ϵλ"] / l
k = parameters["k"]
ϵk = parameters["ϵk"]
kStFunc(t) = ϵk * sin(t * 2 * pi / tMax) + k
kStTraj = kStFunc.(tDomain)

λ_prot = Int(round(get(parameters, "lambdaProtocol", 0.0)))
if λ_prot == 1
    λStTraj = lambda_st_linear(tDomain, r0, r0 + lMax)
elseif λ_prot == 2
    λStTraj = lambda_st_jump_plateau(tDomain, r0, r0 + lMax, tMax)
else
    λStFunc(t) = lMax * t / tMax + ϵλ * sin(t * 2 * pi / tMax) + r0
    λStTraj = λStFunc.(tDomain)
end

η = parameters["η"] / l^2
nSteps = Int(round(parameters["nSteps"]))
stepStride = Int(round(parameters["stepStride"]))
timeStride = Int(round(parameters["timeStride"]))
λInit = deepcopy(r0)
kInit = deepcopy(k)

λ_update_mode = Int(round(get(parameters, "lambdaUpdate", 0.0)))
use_conv = λ_update_mode == 1
use_from_st = λ_update_mode == 2
kKernel = Float64(parameters["kKernel"])
freeze_endpoints = get(parameters, "freezeEndpoints", 0.0) != 0.0

use_relu_k = get(parameters, "reluK", 0.0) != 0.0

relu_scalar(x) = x <= 0 ? 0.0 : x

if pot == "har"
    pInit = pEq(rDomain, λStTraj[1], kStTraj[1], kBT)
else
    pInit = pEq(rDomain, λStTraj[1], kw, kBT)
    tDomainEq = collect(0:dt:(10 * tMax)) .* τ ./ 0.1
    pEqTraj = GeneratepTrajectoryMorse(
        rDomain,
        tDomainEq,
        pInit,
        [λStTraj[1] for _ in 1:length(tDomainEq)],
        [kStTraj[1] for _ in 1:length(tDomainEq)],
        De,
        kw,
        dr,
        dt * τ / 0.1,
        D,
        μ,
        c,
        neu,
    )
    pInit = deepcopy(pEqTraj[end])
end

println("=== Overdamped FP (pot=$pot): teacher trajectory ===")
if pot == "har"
    @time pStTraj = GeneratepTrajectory(rDomain, tDomain, pInit, λStTraj, kStTraj, dr, dt, D, μ, neu)
else
    @time pStTraj = GeneratepTrajectoryMorse(rDomain, tDomain, pInit, λStTraj, kStTraj, De, kw, dr, dt, D, μ, c, neu)
end

λTrajList = []
kTrajList = []
pTrajList = []

λTraj = [λInit for _ in 1:length(pStTraj)]
#λTraj = lambda_st_linear(tDomain, r0, r0 + lMax)
kTraj = [kInit for _ in 1:length(pStTraj)]
pInitL = deepcopy(pInit)

@time for i in 1:nSteps
    if i % 100 == 0
        GC.gc()
    end

    if pot == "har"
        pTraj = GeneratepTrajectory(rDomain, tDomain, pInitL, λTraj, kTraj, dr, dt, D, μ, neu)
        if use_from_st
            UpdateλTrajFromSt!(λTraj, λStTraj, η; freeze_endpoints = freeze_endpoints)
        elseif use_conv
            UpdateλTrajConvolved!(pTraj, pStTraj, λTraj, kTraj, rDomain, dr, dt, η, kKernel; freeze_endpoints = freeze_endpoints)
        else
            UpdateλTraj!(pTraj, pStTraj, λTraj, kTraj, rDomain, dr, η; freeze_endpoints = freeze_endpoints)
        end
        if ϵk != 0
            UpdatekTraj!(pTraj, pStTraj, λTraj, kTraj, rDomain, dr, η)
            if use_relu_k
                for t in eachindex(kTraj)
                    kTraj[t] = relu_scalar(kTraj[t])
                end
            end
        end
    else
        pTraj = GeneratepTrajectoryMorse(rDomain, tDomain, pInitL, λTraj, kTraj, De, kw, dr, dt, D, μ, c, neu)
        if use_from_st
            UpdateλTrajFromSt!(λTraj, λStTraj, η; freeze_endpoints = freeze_endpoints)
        elseif use_conv
            @warn "lambdaUpdate=convolved is only implemented for harmonic λ gradient; using standard Morse λ update."
            UpdateλTrajMorse!(pTraj, pStTraj, λTraj, kTraj, De, kw, rDomain, dr, η, c; freeze_endpoints = freeze_endpoints)
        else
            UpdateλTrajMorse!(pTraj, pStTraj, λTraj, kTraj, De, kw, rDomain, dr, η, c; freeze_endpoints = freeze_endpoints)
        end
    end

    if (i == 1) || (i % stepStride == 0)
        GC.gc()
        push!(λTrajList, deepcopy(λTraj[1:timeStride:end]))
        push!(kTrajList, deepcopy(kTraj[1:timeStride:end]))
        push!(pTrajList, deepcopy(pTraj[1:timeStride:end]))
    end
end

objName = "SavedData"
pathName = outputDir * objName * ".jld2"

@time save(
    pathName,
    "parameters",
    parameters,
    "pStTraj",
    pStTraj[1:timeStride:end],
    "λStTraj",
    λStTraj[1:timeStride:end],
    "kStTraj",
    kStTraj[1:timeStride:end],
    "pTrajList",
    pTrajList,
    "λTrajList",
    λTrajList,
    "kTrajList",
    kTrajList,
    "dynamics",
    "overdamped",
)

println("Done saving results to ", pathName)

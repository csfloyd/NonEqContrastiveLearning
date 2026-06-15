include( "SharedStructs.jl")
using .SharedStructs
include("MathFunctions.jl")
using .MathFunctions
include("Misc.jl")
include("Analysis.jl")
#using JLD
using FileIO
using Statistics

qVec = collect(0:(pi/10):(pi))

dir = "Dirs"
subDir = "Dirs_q_trans_longer"
objName = "q_trans_pos"
case = "sV"
v1 = "q"
v1Vec = qVec
v2 = ""
v2Vec = vcat([0], (10).^(range(-5,stop=-3,length=3)))
func = x -> Analysis.GetTrainingPositionResults(x)


if case == "sV"
    ## single variable loop
    pathBase = "/project/svaikunt/csfloyd/TrainingNematic/" * dir * "/" * subDir
    bigV1Dict = Dict([])
    for v1i in v1Vec
        try
            pathName = pathBase * "/" * v1 * "_" * string(v1i) * "/"
            d = load(pathName * "SavedData.jld2")
            ret = func(d)
            bigV1Dict[v1i] = ret
	    println("Read " * string(v1i))
        catch
            println("Error reading " * string(v1i))
        end
    end
    global retDict = bigV1Dict
end

if case == "dV"
    ## double variable loop
    pathBase = "/project/svaikunt/csfloyd/TrainingNematic/" * dir * "/" * subDir
    bigV1Dict = Dict([])
    for v1i in v1Vec
        bigV2Dict = Dict([])
        for v2i in v2Vec
            try
                pathName = pathBase * "/" * v1 * "_" * string(v1i) * "/" * v2 * "_" * string(v2i) * "/"
                d = load(pathName * "SavedData.jld2")
                ret = func(d)
                bigV2Dict[v2i] = ret
            catch
                println("Error reading " * string(v1i) * "_" * string(v2i))
            end                
        end
        bigV1Dict[v1i] = bigV2Dict
    end
    global retDict = bigV1Dict
end


# save results
outputDir = "/project/svaikunt/csfloyd/TrainingNematic/" * dir * "/AnalyzedData/"
pathName = outputDir * objName * ".jld2"
save(pathName, "retDict", retDict)

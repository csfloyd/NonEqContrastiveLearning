ηVec = [1e-5, 1e-3, 1e-2, 1e-1]
tFacVec = [0.1, 0.5, 1.0, 2.5, 5.0, 7.5, 10, 12.5, 15, 20]
kInitVec = [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0]

τVec = collect(0.1:0.1:2.0)
τVec = collect(0.05:0.05:1.25)
τVec = collect(0.1:0.1:1.2)

#τVec = collect(0.025:0.05:0.3)
lVec = collect(0.8:0.1:1.6)

#ϵkVec = collect(0.0:0.1:1.0)
ϵkVec = [0.0, 0.4, 0.8]
lMaxVec	= collect(0:0.25:2.5)
kVec = [0.2, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4]

trialParamDict = Dict(
#"η" => ηVec,
#"τ" => τVec
"k" => kVec
#"lMax" => lMaxVec
#"l" => lVec
#"ϵk" => ϵkVec
#"kInit" => kInitVec
)

global baseDir = "/project/svaikunt/csfloyd/TrainingNematic/"
global Dirs = baseDir * "Dirs/Dirs_Trap/Dirs_k_Morse/"

function ReplaceBatchRunDelete(batchFile, inputFile, outputDir)
    f = open(batchFile)
    (tmppath, tmpio) = mktemp()
    try
        lines = readlines(f)
        for l in lines
            sl = split(l)
            if (length(sl) > 0) && (sl[1] == "julia")
                ns = replace(l, "inputFile" => inputFile)
                ns = replace(ns, "outputDir" => outputDir)
                write(tmpio, ns)
                write(tmpio, "\n")

            else
                write(tmpio, l)
                write(tmpio, "\n")

            end
        end
    finally
        close(f)
        close(tmpio)
    end
    newBatch = outputDir * "stneq.sh"
    mv(tmppath, newBatch, force = true)
    oldDir = pwd()
    cd(outputDir)
    try
        run(`sbatch stneq.sh`)
    catch
        println("Failed to submit the batch job.")
    end
    cd(oldDir)
    rm(newBatch, force = true)
end

function AddLineToFile!(inputFile, newLine)
    f = open(inputFile, "a")
    write(f, newLine)
    write(f, "\n")
    close(f)
end


function MakeDirectoriesAndRun(currParamDict, currDir, currInputFile)

    global baseDir

    currParam = collect(keys(currParamDict))[1]

    if length(collect(keys(currParamDict))) == 1 # reached the bottom
        for val in currParamDict[currParam]
            # create the new directory
            newDir = currDir * "$currParam"*"_"*"$val/"
            mkdir(newDir)
            # update the input file
            newInputFile = newDir * "inputFile.txt"
            newLine = string(currParam) * "     " * string(val)
            cp(currInputFile, newInputFile)
            AddLineToFile!(newInputFile, newLine)
            cp(baseDir * "tneq.sh", newDir * "tneq.sh", force = true)
            ReplaceBatchRunDelete(newDir * "tneq.sh", newInputFile, newDir)
            rm(newDir * "tneq.sh")
        end
        return
    end

    newParamDict = deepcopy(currParamDict)
    delete!(newParamDict, currParam)

    for val in currParamDict[currParam]
        # create the new directory
        newDir = currDir * "$currParam"*"_"*"$val/"
        mkdir(newDir)
        # update the input file
        newInputFile = newDir * "tempInputFile.txt"
        newLine = string(currParam) * "     " * string(val)
        cp(currInputFile, newInputFile)
        AddLineToFile!(newInputFile, newLine)
        # do the recursive call
        MakeDirectoriesAndRun(newParamDict, newDir, newInputFile)
        # delete the temporary input file
        rm(newDir * "tempInputFile.txt")
    end
end


# make sure the directory is empty
try
    rm(Dirs, recursive = true)
catch
end
mkdir(Dirs)

# do it all
MakeDirectoriesAndRun(trialParamDict, Dirs, baseDir * "/baseInput.txt")

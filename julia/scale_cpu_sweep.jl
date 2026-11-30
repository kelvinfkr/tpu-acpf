# Repeat independent PowerModels solves on all selected Julia workers.
include("scale_reference.jl")

function run_parallel(folder, destination, repeats)
    base = loadcase(folder)
    profiles = JSON.parsefile(joinpath(folder, "profiles.json"))
    count = min(32, length(profiles))
    workers = min(Threads.nthreads(), count)
    copies = [deepcopy(base) for _ in 1:workers]
    passed = fill(false, count)
    function sweep!()
        Threads.@threads :static for worker in 1:workers
            for i in worker:workers:count
                passed[i] = solve_one(copies[worker], base, profiles[i])["termination_status"]
            end
        end
    end
    sweep!()
    times = [@elapsed(sweep!()) for _ in 1:repeats]
    output = Dict(
        "grid" => basename(folder), "workers" => workers, "blas_threads" => BLAS.get_num_threads(),
        "batch" => count, "repeats" => repeats, "valid" => sum(passed), "seconds" => times,
        "valid_per_s" => sum(passed)/median(times), "process_peak_rss_bytes" => Sys.maxrss(),
        "julia" => string(VERSION), "powermodels" => string(pkgversion(PowerModels)),
        "profiles_sha256" => bytes2hex(open(sha256, joinpath(folder, "profiles.json"))),
        "network_sha256" => bytes2hex(open(sha256, joinpath(folder, "network.json"))),
    )
    mkpath(dirname(destination))
    open(io -> JSON.print(io, output), destination, "w")
    println(basename(folder), " ", workers, " Julia workers, ", sum(passed), "/", count,
            " converged, ", round(output["valid_per_s"], digits=2), " solves/s")
end

run_parallel(ARGS[1], ARGS[2], length(ARGS)>2 ? parse(Int, ARGS[3]) : 3)

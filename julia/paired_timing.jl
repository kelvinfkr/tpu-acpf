# Time the same pair of AC solutions and maximum bus-voltage change returned by the TPU.
include("scale_reference.jl")

function main(work, destination)
    folders = [joinpath(work, k) for k in ("texas2000", "texas_branch1893_open")]
    input_hash = [bytes2hex(open(sha256, joinpath(f, "profiles.json"))) for f in folders]
    input_hash[1] == input_hash[2] || error("Paired injections differ")
    base = loadcase.(folders)
    profiles = JSON.parsefile(joinpath(folders[1], "profiles.json"))
    bus = string.(sort(parse.(Int, collect(keys(base[1]["bus"])))))
    count = length(profiles)
    nth = min(Threads.nthreads(), count)
    copies = [[deepcopy(b) for b in base] for _ in 1:nth]
    delta = zeros(count)
    valid = fill(false, count)
    function sweep!(number)
        Threads.@threads :static for k in 1:nth
            for i in k:nth:number
                a = solve_one(copies[k][1], base[1], profiles[i])
                b = solve_one(copies[k][2], base[2], profiles[i])
                valid[i] = a["termination_status"] && b["termination_status"]
                if valid[i]
                    va, vb = a["solution"]["bus"], b["solution"]["bus"]
                    delta[i] = maximum(abs(va[j]["vm"] - vb[j]["vm"]) for j in bus)
                end
            end
        end
    end
    sweep!(min(count,nth))
    times = [@elapsed(sweep!(count)) for _ in 1:3]
    info = Dict("threads"=>nth, "blas_threads"=>BLAS.get_num_threads(),
        "profiles"=>count,"solves"=>2*count,"valid_pairs"=>sum(valid),"warm_pair_s"=>times,
        "median_pair_s"=>median(times),"profiles_sha256"=>input_hash[1],
        "network_sha256"=>[bytes2hex(open(sha256,joinpath(f,"network.json"))) for f in folders],
        "delta_vm_quantiles_pu"=>quantile(delta[valid],[0.,.5,.95,1.]),"process_peak_rss_bytes"=>Sys.maxrss())
    mkpath(dirname(destination))
    open(io->JSON.print(io,info),destination,"w")
    println("Julia ",nth," threads, ",sum(valid)," pairs, ",median(times)," s");flush(stdout)
end

main(ARGS[1],ARGS[2])
